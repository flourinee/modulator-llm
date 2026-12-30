"""ModulatorLM and parameter-matched LlamaMatFormerLM implementations.

Features:
- Haar-Band aligned Modulator architecture with prefix elastic truncation
- Built-in parameter-matched Llama+MatFormer baseline sharing the exact same interface
- Optional PyTorch FlexAttention for dispersive multi-band attention (with SDPA fallback)
- Full autoregressive decoding cache: KV cache + 2-row CausalWavefrontConv2d state cache
- Unified generation loop and band/slope diagnostics
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .config import ModelConfig
from .ops import causal_wavefront_conv2d, gated_band_rmsnorm, haar_wavelet_glu

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    _HAS_FLEX_ATTN = True
except ImportError:
    create_block_mask = None
    flex_attention = None
    _HAS_FLEX_ATTN = False

_COMPILED_FLEX_ATTN = None


def _get_compiled_flex_attention():
    global _COMPILED_FLEX_ATTN
    if _COMPILED_FLEX_ATTN is None and _HAS_FLEX_ATTN:
        _COMPILED_FLEX_ATTN = torch.compile(flex_attention)
    return _COMPILED_FLEX_ATTN


def inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(y, 1e-6)))


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
    pos_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(pos_offset, pos_offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = torch.cos(freqs).to(dtype).view(1, 1, seq_len, half)
    sin = torch.sin(freqs).to(dtype).view(1, 1, seq_len, half)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


@dataclass
class LayerCache:
    """Per-layer inference cache holding Attention KV and optional 2-row Conv2d state."""

    k: torch.Tensor
    v: torch.Tensor
    conv_state: Optional[torch.Tensor] = None


# ==============================================================================
# Modulator Components
# ==============================================================================


class GatedBandRMSNorm(nn.Module):
    """Per-band isolated RMSNorm with learnable band energy gains."""

    def __init__(self, n_bands: int, band_dim: int, eps: float = 1e-6, use_triton: bool = True) -> None:
        super().__init__()
        self.n_bands = n_bands
        self.band_dim = band_dim
        self.eps = eps
        self.use_triton = use_triton
        self.weight = nn.Parameter(torch.ones(n_bands, band_dim))
        self.band_gain = nn.Parameter(torch.ones(n_bands))

    def forward(self, z: torch.Tensor, d_cut: int) -> torch.Tensor:
        h_cut = d_cut // self.band_dim
        return gated_band_rmsnorm(
            z,
            self.weight[:h_cut],
            self.band_gain[:h_cut],
            eps=self.eps,
            use_triton=self.use_triton,
        )

    def active_params(self, d_cut: int) -> int:
        h_cut = d_cut // self.band_dim
        return d_cut + h_cut


class CausalWavefrontConv2d(nn.Module):
    """Doubly causal 3x3 2D convolution over (t, k) with streaming 2-row cache."""

    def __init__(self, hidden_channels: int = 16, use_triton: bool = True) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.use_triton = use_triton
        self.w1 = nn.Parameter(torch.empty(hidden_channels, 3, 3))
        self.b1 = nn.Parameter(torch.zeros(hidden_channels))
        self.w2 = nn.Parameter(torch.zeros(hidden_channels))
        self.b2 = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.w1, std=0.02)

    def forward(
        self,
        z: torch.Tensor,
        conv_state: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ):
        return causal_wavefront_conv2d(
            z,
            self.w1,
            self.b1,
            self.w2,
            self.b2,
            conv_state=conv_state,
            return_state=return_state,
            use_triton=self.use_triton,
        )

    def active_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class DispersiveBandAttention(nn.Module):
    """Multi-band RoPE attention with learnable per-band physical dispersion slopes."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_bands = cfg.n_bands
        self.band_dim = cfg.band_dim
        self.use_flex_attention = cfg.use_flex_attention
        d_full = cfg.d_full

        self.q_proj = nn.Linear(d_full, d_full, bias=False)
        self.k_proj = nn.Linear(d_full, d_full, bias=False)
        self.v_proj = nn.Linear(d_full, d_full, bias=False)
        self.out_proj = nn.Linear(d_full, d_full, bias=False)

        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2.0 * cfg.n_layers))

        init_vals = torch.logspace(
            math.log10(cfg.dispersion_min), math.log10(cfg.dispersion_max), cfg.n_bands
        ).tolist()
        self.raw_slopes = nn.Parameter(torch.tensor([inv_softplus(v) for v in init_vals], dtype=torch.float32))
        self._block_mask_cache: Dict[Tuple[int, str], object] = {}

    def _get_causal_block_mask(self, seq_len: int, device: torch.device):
        key = (seq_len, str(device))
        if key not in self._block_mask_cache:

            def causal_mask(b, h, q_idx, kv_idx):
                return q_idx >= kv_idx

            self._block_mask_cache[key] = create_block_mask(
                causal_mask, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device
            )
        return self._block_mask_cache[key]

    def _sdpa_dispersive(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        slopes: torch.Tensor,
        pos_offset: int,
    ) -> torch.Tensor:
        n_q = q.shape[2]
        n_k = k.shape[2]
        q_pos = torch.arange(pos_offset, pos_offset + n_q, device=q.device, dtype=torch.float32).unsqueeze(1)
        k_pos = torch.arange(0, n_k, device=q.device, dtype=torch.float32).unsqueeze(0)
        raw_delta = q_pos - k_pos
        delta = raw_delta.clamp(min=0.0).view(1, 1, n_q, n_k)
        causal_mask = (raw_delta < 0).view(1, 1, n_q, n_k)
        attn_bias = (-slopes.view(1, -1, 1, 1) * delta).masked_fill(causal_mask, float("-inf")).to(q.dtype)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)

    def forward(
        self,
        z: torch.Tensor,
        d_cut: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_offset: int = 0,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, N, _ = z.shape
        h_cut = d_cut // self.band_dim
        b = self.band_dim

        q = F.linear(z, self.q_proj.weight[:d_cut, :d_cut]).view(B, N, h_cut, b).transpose(1, 2)
        k = F.linear(z, self.k_proj.weight[:d_cut, :d_cut]).view(B, N, h_cut, b).transpose(1, 2)
        v = F.linear(z, self.v_proj.weight[:d_cut, :d_cut]).view(B, N, h_cut, b).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        present_kv = (k.detach(), v.detach()) if use_cache else None
        slopes = F.softplus(self.raw_slopes[:h_cut].float())

        can_flex = (
            self.use_flex_attention
            and _HAS_FLEX_ATTN
            and q.is_cuda
            and past_kv is None
            and pos_offset == 0
            and N >= 128
            and (N % 128 == 0)
        )

        if can_flex:
            try:
                block_mask = self._get_causal_block_mask(N, q.device)

                def score_mod(score, b_idx, h_idx, q_idx, kv_idx):
                    return score - slopes[h_idx] * (q_idx - kv_idx)

                compiled_flex = _get_compiled_flex_attention()
                out = compiled_flex(q, k, v, score_mod=score_mod, block_mask=block_mask)
            except torch.OutOfMemoryError:
                raise
            except Exception as exc:
                warnings.warn(
                    f"FlexAttention failed ({type(exc).__name__}: {exc}). Falling back to SDPA.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                out = self._sdpa_dispersive(q, k, v, slopes, pos_offset)
        else:
            out = self._sdpa_dispersive(q, k, v, slopes, pos_offset)

        out = out.transpose(1, 2).contiguous().view(B, N, d_cut)
        out = F.linear(out, self.out_proj.weight[:d_cut, :d_cut])
        return out, present_kv

    def active_params(self, d_cut: int) -> int:
        h_cut = d_cut // self.band_dim
        return 4 * d_cut * d_cut + h_cut


class WaveletOperatorFFN(nn.Module):
    """Multi-resolution Haar Wavelet Neural Operator SwiGLU (IDWT -> SiLU*Up -> DWT)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.d_full = cfg.d_full
        self.n_waves = cfg.n_waves
        self.use_triton = cfg.use_triton_ops

        self.w_in = nn.Parameter(torch.empty(2 * cfg.n_waves, cfg.d_full, cfg.d_full))
        self.b_in = nn.Parameter(torch.zeros(2 * cfg.n_waves, cfg.d_full))
        self.w_out = nn.Parameter(torch.empty(cfg.d_full, cfg.n_waves, cfg.d_full))
        self.b_out = nn.Parameter(torch.zeros(cfg.d_full))

        nn.init.kaiming_uniform_(self.w_in.view(2 * cfg.n_waves * cfg.d_full, cfg.d_full), a=math.sqrt(5))
        nn.init.normal_(self.w_out, std=0.02 / math.sqrt(2.0 * cfg.n_layers))

    def forward(self, z: torch.Tensor, d_cut: int) -> torch.Tensor:
        B, N, _ = z.shape
        w_i = self.w_in[:, :d_cut, :d_cut].reshape(2 * self.n_waves * d_cut, d_cut)
        b_i = self.b_in[:, :d_cut].reshape(2 * self.n_waves * d_cut)
        gu = F.linear(z, w_i, b_i).view(B, N, 2 * self.n_waves, d_cut)

        g_hat = gu[:, :, : self.n_waves, :]
        u_hat = gu[:, :, self.n_waves :, :]

        m_hat = haar_wavelet_glu(g_hat, u_hat, self.d_full, use_triton=self.use_triton).reshape(
            B, N, self.n_waves * d_cut
        )
        w_o = self.w_out[:d_cut, :, :d_cut].reshape(d_cut, self.n_waves * d_cut)
        return F.linear(m_hat, w_o, self.b_out[:d_cut])

    def active_params(self, d_cut: int) -> int:
        return 3 * self.n_waves * d_cut * d_cut + (2 * self.n_waves + 1) * d_cut


class ModulatorBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.wave_conv2d = CausalWavefrontConv2d(
            hidden_channels=cfg.conv_hidden_channels, use_triton=cfg.use_triton_ops
        )
        self.norm1 = GatedBandRMSNorm(cfg.n_bands, cfg.band_dim, eps=cfg.rms_eps, use_triton=cfg.use_triton_ops)
        self.attn = DispersiveBandAttention(cfg)
        self.norm2 = GatedBandRMSNorm(cfg.n_bands, cfg.band_dim, eps=cfg.rms_eps, use_triton=cfg.use_triton_ops)
        self.ffn = WaveletOperatorFFN(cfg)

    def forward(
        self,
        z: torch.Tensor,
        d_cut: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_offset: int = 0,
        past_cache: Optional[LayerCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[LayerCache]]:
        past_conv = past_cache.conv_state if past_cache is not None else None
        past_kv = (past_cache.k, past_cache.v) if past_cache is not None else None

        if use_cache:
            z, new_conv_state = self.wave_conv2d(z, conv_state=past_conv, return_state=True)
        else:
            z = self.wave_conv2d(z, conv_state=past_conv, return_state=False)
            new_conv_state = None

        attn_out, present_kv = self.attn(
            self.norm1(z, d_cut),
            d_cut,
            cos,
            sin,
            pos_offset=pos_offset,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        z = z + attn_out
        z = z + self.ffn(self.norm2(z, d_cut), d_cut)

        new_cache = LayerCache(k=present_kv[0], v=present_kv[1], conv_state=new_conv_state) if use_cache else None
        return z, new_cache

    def active_params(self, d_cut: int) -> int:
        return (
            self.wave_conv2d.active_params()
            + self.norm1.active_params(d_cut)
            + self.attn.active_params(d_cut)
            + self.norm2.active_params(d_cut)
            + self.ffn.active_params(d_cut)
        )


# ==============================================================================
# Parameter-Matched Llama + MatFormer Baseline Components
# ==============================================================================


class GlobalRMSNorm(nn.Module):
    """Standard global RMSNorm with prefix slicing for MatFormer baseline."""

    def __init__(self, d_full: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_full))

    def forward(self, x: torch.Tensor, d_cut: int) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight[:d_cut].float()).to(x.dtype)

    def active_params(self, d_cut: int) -> int:
        return d_cut


class LlamaMatFormerAttention(nn.Module):
    """Standard RoPE Multi-Head Attention with prefix slicing & KV cache."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_bands = cfg.n_bands
        self.band_dim = cfg.band_dim
        d_full = cfg.d_full

        self.q_proj = nn.Linear(d_full, d_full, bias=False)
        self.k_proj = nn.Linear(d_full, d_full, bias=False)
        self.v_proj = nn.Linear(d_full, d_full, bias=False)
        self.out_proj = nn.Linear(d_full, d_full, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2.0 * cfg.n_layers))

    def forward(
        self,
        z: torch.Tensor,
        d_cut: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_offset: int = 0,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, N, _ = z.shape
        h_cut = d_cut // self.band_dim
        b = self.band_dim

        q = F.linear(z, self.q_proj.weight[:d_cut, :d_cut]).view(B, N, h_cut, b).transpose(1, 2)
        k = F.linear(z, self.k_proj.weight[:d_cut, :d_cut]).view(B, N, h_cut, b).transpose(1, 2)
        v = F.linear(z, self.v_proj.weight[:d_cut, :d_cut]).view(B, N, h_cut, b).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
            n_q, n_k = q.shape[2], k.shape[2]
            if n_q == 1:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            else:
                q_pos = torch.arange(pos_offset, pos_offset + n_q, device=q.device).unsqueeze(1)
                k_pos = torch.arange(0, n_k, device=q.device).unsqueeze(0)
                attn_mask = q_pos >= k_pos
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        present_kv = (k.detach(), v.detach()) if use_cache else None
        out = out.transpose(1, 2).contiguous().view(B, N, d_cut)
        return F.linear(out, self.out_proj.weight[:d_cut, :d_cut]), present_kv

    def active_params(self, d_cut: int) -> int:
        return 4 * d_cut * d_cut


class LlamaMatFormerFFN(nn.Module):
    """Parameter-matched SwiGLU FFN with nested MatFormer prefix slicing (d_ff = n_waves * d_full)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_waves = cfg.n_waves
        d_full = cfg.d_full
        d_ff = cfg.d_ff

        self.gate_proj = nn.Linear(d_full, d_ff, bias=False)
        self.up_proj = nn.Linear(d_full, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_full, bias=False)
        nn.init.normal_(self.down_proj.weight, std=0.02 / math.sqrt(2.0 * cfg.n_layers))

    def forward(self, z: torch.Tensor, d_cut: int) -> torch.Tensor:
        d_ff_cut = self.n_waves * d_cut
        gate = F.linear(z, self.gate_proj.weight[:d_ff_cut, :d_cut])
        up = F.linear(z, self.up_proj.weight[:d_ff_cut, :d_cut])
        return F.linear(F.silu(gate) * up, self.down_proj.weight[:d_cut, :d_ff_cut])

    def active_params(self, d_cut: int) -> int:
        d_ff_cut = self.n_waves * d_cut
        return 3 * d_cut * d_ff_cut


class LlamaMatFormerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = GlobalRMSNorm(cfg.d_full, eps=cfg.rms_eps)
        self.attn = LlamaMatFormerAttention(cfg)
        self.norm2 = GlobalRMSNorm(cfg.d_full, eps=cfg.rms_eps)
        self.ffn = LlamaMatFormerFFN(cfg)

    def forward(
        self,
        z: torch.Tensor,
        d_cut: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_offset: int = 0,
        past_cache: Optional[LayerCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[LayerCache]]:
        past_kv = (past_cache.k, past_cache.v) if past_cache is not None else None
        attn_out, present_kv = self.attn(
            self.norm1(z, d_cut),
            d_cut,
            cos,
            sin,
            pos_offset=pos_offset,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        z = z + attn_out
        z = z + self.ffn(self.norm2(z, d_cut), d_cut)
        new_cache = LayerCache(k=present_kv[0], v=present_kv[1], conv_state=None) if use_cache else None
        return z, new_cache

    def active_params(self, d_cut: int) -> int:
        return (
            self.norm1.active_params(d_cut)
            + self.attn.active_params(d_cut)
            + self.norm2.active_params(d_cut)
            + self.ffn.active_params(d_cut)
        )


# ==============================================================================
# Shared Base LM + Concrete ModulatorLM & LlamaMatFormerLM
# ==============================================================================


class _BaseElasticLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_full)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

        k = torch.linspace(0.0, 1.0, cfg.d_full, dtype=torch.float32)
        self.register_buffer("sobolev_w", k.pow(2), persistent=False)

    def resolve_d_cut(self, keep_ratio: float) -> int:
        return self.cfg.resolve_d_cut(keep_ratio)

    def active_params(self, keep_ratio: float = 1.0) -> int:
        d_cut = self.resolve_d_cut(keep_ratio)
        return (
            self.cfg.vocab_size * d_cut
            + sum(blk.active_params(d_cut) for blk in self.blocks)
            + self.final_norm.active_params(d_cut)
        )

    def forward(
        self,
        x: torch.Tensor,
        keep_ratio: float = 1.0,
        return_sobolev: bool = False,
        past_key_values: Optional[List[LayerCache]] = None,
        use_cache: bool = False,
    ):
        B, N = x.shape
        d_cut = self.resolve_d_cut(keep_ratio)
        e_sub = self.embed.weight[:, :d_cut]
        z = F.embedding(x, e_sub)

        pos_offset = 0 if past_key_values is None else past_key_values[0].k.shape[2]
        cos, sin = build_rope_cache(
            N, self.cfg.band_dim, z.device, z.dtype, base=self.cfg.rope_base, pos_offset=pos_offset
        )

        new_caches: Optional[List[LayerCache]] = [] if use_cache else None
        for idx, blk in enumerate(self.blocks):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            if self.cfg.gradient_checkpointing and self.training and not use_cache:
                # Bind the layer now, since backward recomputes it after the loop.
                z, _ = grad_checkpoint(
                    blk, z, d_cut, cos, sin, pos_offset, layer_past,
                    use_reentrant=False,
                )
            else:
                z, layer_cache = blk(
                    z,
                    d_cut,
                    cos,
                    sin,
                    pos_offset=pos_offset,
                    past_cache=layer_past,
                    use_cache=use_cache,
                )
                if use_cache:
                    new_caches.append(layer_cache)

        z = self.final_norm(z, d_cut)
        logits = F.linear(z, e_sub)

        if return_sobolev:
            sob = (z.float().pow(2) * self.sobolev_w[:d_cut].view(1, 1, d_cut)).mean()
            if use_cache:
                return logits, sob, new_caches
            return logits, sob
        if use_cache:
            return logits, new_caches
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        keep_ratio: float = 1.0,
        temperature: float = 0.8,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
        eos_token_id: Optional[int] = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        self.eval()
        generated = input_ids.clone()
        past_caches = None

        for step in range(max_new_tokens):
            if use_cache:
                step_in = generated if past_caches is None else generated[:, -1:]
                logits, past_caches = self(step_in, keep_ratio=keep_ratio, past_key_values=past_caches, use_cache=True)
            else:
                logits = self(generated, keep_ratio=keep_ratio, use_cache=False)

            next_logits = logits[:, -1, :].float()

            if repetition_penalty != 1.0:
                for b in range(generated.shape[0]):
                    seen = generated[b].unique()
                    vals = next_logits[b, seen]
                    next_logits[b, seen] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)

            if temperature <= 0.0:
                next_tok = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k > 0 and top_k < next_logits.shape[-1]:
                    v, _ = torch.topk(next_logits, top_k)
                    next_logits[next_logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(next_logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_tok], dim=1)
            if eos_token_id is not None and (next_tok == eos_token_id).all():
                break

        return generated


class ModulatorLM(_BaseElasticLM):
    """2D Multi-Resolution Haar Wavelet-Wavefield Autoregressive Language Model."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.blocks = nn.ModuleList([ModulatorBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = GatedBandRMSNorm(
            cfg.n_bands, cfg.band_dim, eps=cfg.rms_eps, use_triton=cfg.use_triton_ops
        )

    @torch.no_grad()
    def collect_diagnostics(self, sample_ids: torch.Tensor) -> Dict[str, object]:
        """Collect per-layer learned dispersion slopes, band gains, and band RMS energies."""
        self.eval()
        d_full = self.cfg.d_full
        h_all, b_dim = self.cfg.n_bands, self.cfg.band_dim

        slopes = [F.softplus(blk.attn.raw_slopes.float()).cpu().tolist() for blk in self.blocks]
        band_gains = [blk.norm1.band_gain.float().cpu().tolist() for blk in self.blocks]

        # Run a quick forward pass to capture final-norm input band RMS energy
        B, N = sample_ids.shape
        z = F.embedding(sample_ids, self.embed.weight)
        cos, sin = build_rope_cache(N, b_dim, z.device, z.dtype, base=self.cfg.rope_base)
        layer_band_rms: List[List[float]] = []
        for blk in self.blocks:
            z, _ = blk(z, d_full, cos, sin, pos_offset=0, past_cache=None, use_cache=False)
            zb = z.float().view(B, N, h_all, b_dim)
            rms = zb.pow(2).mean(dim=(0, 1, 3)).sqrt().cpu().tolist()
            layer_band_rms.append(rms)

        return {
            "dispersion_slopes": slopes,
            "band_gains_norm1": band_gains,
            "layer_band_rms": layer_band_rms,
        }


class LlamaMatFormerLM(_BaseElasticLM):
    """Parameter-matched Standard Llama + MatFormer Baseline."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.blocks = nn.ModuleList([LlamaMatFormerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = GlobalRMSNorm(cfg.d_full, eps=cfg.rms_eps)


def build_model(cfg: ModelConfig) -> _BaseElasticLM:
    if cfg.arch == "modulator":
        return ModulatorLM(cfg)
    if cfg.arch == "llama_matformer":
        return LlamaMatFormerLM(cfg)
    raise ValueError(f"Unknown arch: {cfg.arch!r}")
