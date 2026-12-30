"""Core Modulator operators: Triton fused kernels with bit-exact PyTorch fallbacks.

Operators implemented:
1. haar_wavelet_glu         : Adaptive 2/3/4-level Haar IDWT -> SwiGLU -> DWT
2. gated_band_rmsnorm       : Per-band isolated RMSNorm with learnable band energy gain
3. causal_wavefront_conv2d  : Doubly causal 3x3 2D convolution with optional 2-row decode state
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def has_triton_ops() -> bool:
    return _HAS_TRITON and torch.cuda.is_available()


# ==============================================================================
# 1. Pure-PyTorch Bit-Exact Reference Implementations
# ==============================================================================


def haar_idwt_levels(z: torch.Tensor, g_groups: int, levels: int) -> torch.Tensor:
    """Inverse orthogonal Haar DWT from coarse-to-fine prefix layout [a0, d1, ..., d_L]."""
    cur = z[..., :g_groups]
    off = g_groups
    for lvl in range(levels):
        seg = g_groups << lvl
        det = z[..., off : off + seg]
        off += seg
        even = (cur + det) * _INV_SQRT2
        odd = (cur - det) * _INV_SQRT2
        cur = torch.stack((even, odd), dim=-1).reshape(*z.shape[:-1], seg * 2)
    return cur


def haar_dwt_levels(x: torch.Tensor, levels: int) -> torch.Tensor:
    """Forward orthogonal Haar DWT into coarse-to-fine prefix layout [a0, d1, ..., d_L]."""
    cur = x
    dets = []
    for _ in range(levels):
        even = cur[..., 0::2]
        odd = cur[..., 1::2]
        dets.append((even - odd) * _INV_SQRT2)
        cur = (even + odd) * _INV_SQRT2
    return torch.cat([cur] + dets[::-1], dim=-1)


def _pt_haar_wavelet_glu_full4(g_hat: torch.Tensor, u_hat: torch.Tensor, d_full: int) -> torch.Tensor:
    """Unoptimized full 4-level Haar SwiGLU reference (used for invariant verification)."""
    d_cut = g_hat.shape[-1]
    if d_cut < d_full:
        g_full = F.pad(g_hat, (0, d_full - d_cut))
        u_full = F.pad(u_hat, (0, d_full - d_cut))
    else:
        g_full, u_full = g_hat, u_hat
    g_groups = d_full // 16
    orig_dtype = g_hat.dtype
    y_full = haar_dwt_levels(
        F.silu(haar_idwt_levels(g_full.float(), g_groups, 4))
        * haar_idwt_levels(u_full.float(), g_groups, 4),
        4,
    )
    return y_full[..., :d_cut].to(orig_dtype)


def _resolve_haar_level(d_cut: int, d_full: int) -> Tuple[int, int, float]:
    """Select exact minimal Haar depth (2, 3, or 4) exploiting dyadic nesting."""
    g_groups = d_full // 16
    if d_cut <= 4 * g_groups:
        return 2, 4 * g_groups, 0.5
    if d_cut <= 8 * g_groups:
        return 3, 8 * g_groups, _INV_SQRT2
    return 4, d_full, 1.0


def _pt_haar_wavelet_glu(g_hat: torch.Tensor, u_hat: torch.Tensor, d_full: int) -> torch.Tensor:
    """Exact adaptive-depth Haar SwiGLU: algebraically identical to full 4-level zero-padded Haar."""
    d_cut = g_hat.shape[-1]
    levels, active_full, scale_in = _resolve_haar_level(d_cut, d_full)
    g_groups = d_full // 16

    if d_cut < active_full:
        g_pad = F.pad(g_hat, (0, active_full - d_cut))
        u_pad = F.pad(u_hat, (0, active_full - d_cut))
    else:
        g_pad, u_pad = g_hat, u_hat

    orig_dtype = g_hat.dtype
    g_sp = haar_idwt_levels(g_pad.float(), g_groups, levels)
    u_sp = haar_idwt_levels(u_pad.float(), g_groups, levels)
    # Note: scale_out * scale_in == 1.0, so scale_out * silu(scale_in * g) * (scale_in * u) == silu(scale_in * g) * u
    y_sp = F.silu(g_sp * scale_in) * u_sp
    y_hat = haar_dwt_levels(y_sp, levels)
    return y_hat[..., :d_cut].to(orig_dtype)


def _pt_gated_band_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, band_gain: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    h_cut, band_dim = weight.shape
    orig_shape = x.shape
    xb = x.float().reshape(*orig_shape[:-1], h_cut, band_dim)
    inv_rms = torch.rsqrt(xb.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xb * inv_rms * weight.float() * band_gain.float().unsqueeze(-1)
    return y.reshape(*orig_shape).to(x.dtype)


def _pt_causal_wavefront_conv2d(
    z: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    conv_state: Optional[torch.Tensor] = None,
    return_state: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Doubly causal 3x3 conv over (t, k) with optional 2-row time cache for O(1) decode."""
    orig_dtype = z.dtype
    c_hid = w1.shape[0]
    zf = z.float()

    if conv_state is not None:
        z_time = torch.cat([conv_state.float(), zf], dim=1)
    else:
        z_time = F.pad(zf, (0, 0, 2, 0))

    z_pad = F.pad(z_time.unsqueeze(1), (2, 0, 0, 0))
    h = F.silu(F.conv2d(z_pad, w1.float().unsqueeze(1), b1.float()))
    out = (zf + F.conv2d(h, w2.float().view(1, c_hid, 1, 1), b2.float()).squeeze(1)).to(orig_dtype)

    if return_state:
        new_state = z_time[:, -2:, :].to(orig_dtype).detach()
        return out, new_state
    return out


# ==============================================================================
# 2. Triton Fused Kernels (Auto-enabled on CUDA when triton is installed)
# ==============================================================================

if _HAS_TRITON:

    @triton.jit
    def _conv_load_shifted(base_ptr, t_offs, d_offs, dt, dk, N, D, stride_n, base_mask):
        ts = t_offs + dt
        ds = d_offs + dk
        m = base_mask & (ts >= 0) & (ts < N) & (ds >= 0) & (ds < D)
        return tl.load(base_ptr + ts * stride_n + ds, mask=m, other=0.0).to(tl.float32)

    @triton.jit
    def _haar_ld(ptr, base, off, mg, d_cut):
        return tl.load(ptr + base + off, mask=mg & (off < d_cut), other=0.0).to(tl.float32)

    @triton.jit
    def _haar_st(ptr, base, off, val, mg, d_cut):
        tl.store(ptr + base + off, val.to(ptr.dtype.element_ty), mask=mg & (off < d_cut))

    @triton.jit
    def _triton_gated_band_rmsnorm_fwd_kernel(
        x_ptr,
        w_ptr,
        g_ptr,
        y_ptr,
        inv_rms_ptr,
        h_cut: tl.constexpr,
        band_dim: tl.constexpr,
        eps,
        BLOCK_B: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row = pid // h_cut
        band = pid % h_cut

        offs = tl.arange(0, BLOCK_B)
        mask = offs < band_dim

        x_off = pid * band_dim + offs
        w_off = band * band_dim + offs

        x = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
        gain = tl.load(g_ptr + band).to(tl.float32)

        mean_sq = tl.sum(x * x, axis=0) / band_dim
        inv_rms = tl.rsqrt(mean_sq + eps)
        y = x * inv_rms * w * gain

        tl.store(y_ptr + x_off, y.to(y_ptr.dtype.element_ty), mask=mask)
        tl.store(inv_rms_ptr + pid, inv_rms)

    @triton.jit
    def _triton_gated_band_rmsnorm_bwd_kernel(
        x_ptr,
        dy_ptr,
        w_ptr,
        g_ptr,
        inv_rms_ptr,
        dx_ptr,
        dw_ptr,
        dg_ptr,
        num_rows,
        h_cut: tl.constexpr,
        band_dim: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        band = tl.program_id(1)

        offs = tl.arange(0, BLOCK_B)
        mask = offs < band_dim
        w_off = band * band_dim + offs

        w = tl.load(w_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
        gain = tl.load(g_ptr + band).to(tl.float32)

        dw_acc = tl.zeros([BLOCK_B], dtype=tl.float32)
        dg_acc = 0.0

        row_start = pid_r * ROWS_PER_PROG
        for r_i in range(ROWS_PER_PROG):
            row = row_start + r_i
            if row < num_rows:
                pair_id = row * h_cut + band
                base = pair_id * band_dim + offs
                x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + base, mask=mask, other=0.0).to(tl.float32)
                inv_rms = tl.load(inv_rms_ptr + pair_id).to(tl.float32)

                x_hat = x * inv_rms
                u = dy * w * gain
                dot_ux = tl.sum(u * x_hat, axis=0) / band_dim
                dx = inv_rms * (u - x_hat * dot_ux)
                tl.store(dx_ptr + base, dx.to(dx_ptr.dtype.element_ty), mask=mask)

                dw_acc += dy * x_hat * gain
                dg_acc += tl.sum(dy * x_hat * w, axis=0)

        tl.atomic_add(dw_ptr + w_off, dw_acc, mask=mask)
        tl.atomic_add(dg_ptr + band, dg_acc)

    class _TritonGatedBandRMSNorm(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx, x: torch.Tensor, weight: torch.Tensor, band_gain: torch.Tensor, eps: float
        ) -> torch.Tensor:
            orig_shape = x.shape
            h_cut, band_dim = weight.shape
            x_c = x.contiguous().view(-1, h_cut, band_dim)
            num_rows = x_c.shape[0]
            w_c = weight.contiguous()
            g_c = band_gain.contiguous()

            y = torch.empty_like(x_c)
            inv_rms = torch.empty((num_rows, h_cut), device=x.device, dtype=torch.float32)
            block_b = triton.next_power_of_2(band_dim)

            _triton_gated_band_rmsnorm_fwd_kernel[(num_rows * h_cut,)](
                x_c,
                w_c,
                g_c,
                y,
                inv_rms,
                h_cut=h_cut,
                band_dim=band_dim,
                eps=eps,
                BLOCK_B=block_b,
            )
            ctx.save_for_backward(x_c, w_c, g_c, inv_rms)
            ctx.orig_shape = orig_shape
            ctx.h_cut = h_cut
            ctx.band_dim = band_dim
            return y.view(*orig_shape)

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            x_c, w_c, g_c, inv_rms = ctx.saved_tensors
            h_cut, band_dim = ctx.h_cut, ctx.band_dim
            num_rows = x_c.shape[0]
            dy_c = dy.contiguous().view(num_rows, h_cut, band_dim)

            dx = torch.empty_like(x_c)
            dw = torch.zeros((h_cut, band_dim), device=x_c.device, dtype=torch.float32)
            dg = torch.zeros((h_cut,), device=x_c.device, dtype=torch.float32)

            rows_per_prog = 16
            block_b = triton.next_power_of_2(band_dim)
            grid = (triton.cdiv(num_rows, rows_per_prog), h_cut)

            _triton_gated_band_rmsnorm_bwd_kernel[grid](
                x_c,
                dy_c,
                w_c,
                g_c,
                inv_rms,
                dx,
                dw,
                dg,
                num_rows=num_rows,
                h_cut=h_cut,
                band_dim=band_dim,
                ROWS_PER_PROG=rows_per_prog,
                BLOCK_B=block_b,
            )
            return dx.view(*ctx.orig_shape), dw.to(w_c.dtype), dg.to(g_c.dtype), None

    @triton.jit
    def _triton_causal_conv2d_fwd_kernel(
        z_ptr,
        w1_ptr,
        b1_ptr,
        w2_ptr,
        b2_ptr,
        out_ptr,
        B,
        N,
        D,
        stride_b,
        stride_n,
        C_HID: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_d = tl.program_id(2)

        t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)[:, None]
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)[None, :]
        valid_out = (t_offs < N) & (d_offs < D)

        base = z_ptr + pid_b * stride_b

        # Load the 9 shifted tiles once in registers; reuse across all C_HID channels
        all_true = (t_offs == t_offs) & (d_offs == d_offs)
        z00 = _conv_load_shifted(base, t_offs, d_offs, -2, -2, N, D, stride_n, all_true)
        z01 = _conv_load_shifted(base, t_offs, d_offs, -2, -1, N, D, stride_n, all_true)
        z02 = _conv_load_shifted(base, t_offs, d_offs, -2, 0, N, D, stride_n, all_true)
        z10 = _conv_load_shifted(base, t_offs, d_offs, -1, -2, N, D, stride_n, all_true)
        z11 = _conv_load_shifted(base, t_offs, d_offs, -1, -1, N, D, stride_n, all_true)
        z12 = _conv_load_shifted(base, t_offs, d_offs, -1, 0, N, D, stride_n, all_true)
        z20 = _conv_load_shifted(base, t_offs, d_offs, 0, -2, N, D, stride_n, all_true)
        z21 = _conv_load_shifted(base, t_offs, d_offs, 0, -1, N, D, stride_n, all_true)
        z22 = _conv_load_shifted(base, t_offs, d_offs, 0, 0, N, D, stride_n, all_true)

        acc = z22 + tl.load(b2_ptr).to(tl.float32)
        for c in tl.static_range(0, C_HID):
            w_base = w1_ptr + c * 9
            pre = tl.load(b1_ptr + c).to(tl.float32)
            pre += tl.load(w_base + 0).to(tl.float32) * z00
            pre += tl.load(w_base + 1).to(tl.float32) * z01
            pre += tl.load(w_base + 2).to(tl.float32) * z02
            pre += tl.load(w_base + 3).to(tl.float32) * z10
            pre += tl.load(w_base + 4).to(tl.float32) * z11
            pre += tl.load(w_base + 5).to(tl.float32) * z12
            pre += tl.load(w_base + 6).to(tl.float32) * z20
            pre += tl.load(w_base + 7).to(tl.float32) * z21
            pre += tl.load(w_base + 8).to(tl.float32) * z22
            sig = tl.sigmoid(pre)
            h = pre * sig
            acc += tl.load(w2_ptr + c).to(tl.float32) * h

        out_base = out_ptr + pid_b * stride_b
        tl.store(out_base + t_offs * stride_n + d_offs, acc.to(out_ptr.dtype.element_ty), mask=valid_out)

    @triton.jit
    def _conv_write_grad(ptr, value, ATOMIC: tl.constexpr):
        # Only the benchmark uses the atomic control. Training compiles out this branch.
        if ATOMIC:
            tl.atomic_add(ptr, value)
        else:
            tl.store(ptr, value)

    @triton.jit
    def _triton_causal_conv2d_bwd_params_kernel(
        z_ptr,
        dy_ptr,
        w1_ptr,
        b1_ptr,
        w2_ptr,
        partials_ptr,
        B,
        N,
        D,
        stride_b,
        stride_n,
        C_HID: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ATOMIC: tl.constexpr = False,
    ):
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_d = tl.program_id(2)

        t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)[:, None]
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)[None, :]
        valid_out = (t_offs < N) & (d_offs < D)

        base = z_ptr + pid_b * stride_b
        dy = tl.load(dy_ptr + pid_b * stride_b + t_offs * stride_n + d_offs, mask=valid_out, other=0.0).to(
            tl.float32
        )

        # One private FP32 row per tile, packed as [dw1, db1, dw2, db2].
        row = partials_ptr
        if not ATOMIC:
            tile = pid_b + tl.num_programs(0) * (pid_t + tl.num_programs(1) * pid_d)
            row = partials_ptr + tile * (11 * C_HID + 1)
        _conv_write_grad(row + 11 * C_HID, tl.sum(dy), ATOMIC)

        all_true = (t_offs == t_offs) & (d_offs == d_offs)
        z00 = _conv_load_shifted(base, t_offs, d_offs, -2, -2, N, D, stride_n, all_true)
        z01 = _conv_load_shifted(base, t_offs, d_offs, -2, -1, N, D, stride_n, all_true)
        z02 = _conv_load_shifted(base, t_offs, d_offs, -2, 0, N, D, stride_n, all_true)
        z10 = _conv_load_shifted(base, t_offs, d_offs, -1, -2, N, D, stride_n, all_true)
        z11 = _conv_load_shifted(base, t_offs, d_offs, -1, -1, N, D, stride_n, all_true)
        z12 = _conv_load_shifted(base, t_offs, d_offs, -1, 0, N, D, stride_n, all_true)
        z20 = _conv_load_shifted(base, t_offs, d_offs, 0, -2, N, D, stride_n, all_true)
        z21 = _conv_load_shifted(base, t_offs, d_offs, 0, -1, N, D, stride_n, all_true)
        z22 = _conv_load_shifted(base, t_offs, d_offs, 0, 0, N, D, stride_n, all_true)

        for c in tl.static_range(0, C_HID):
            w_base = w1_ptr + c * 9
            pre = tl.load(b1_ptr + c).to(tl.float32)
            pre += tl.load(w_base + 0).to(tl.float32) * z00
            pre += tl.load(w_base + 1).to(tl.float32) * z01
            pre += tl.load(w_base + 2).to(tl.float32) * z02
            pre += tl.load(w_base + 3).to(tl.float32) * z10
            pre += tl.load(w_base + 4).to(tl.float32) * z11
            pre += tl.load(w_base + 5).to(tl.float32) * z12
            pre += tl.load(w_base + 6).to(tl.float32) * z20
            pre += tl.load(w_base + 7).to(tl.float32) * z21
            pre += tl.load(w_base + 8).to(tl.float32) * z22

            sig = tl.sigmoid(pre)
            h = pre * sig
            dsilu = sig * (1.0 + pre * (1.0 - sig))
            w2c = tl.load(w2_ptr + c).to(tl.float32)
            dpre = dy * w2c * dsilu

            _conv_write_grad(row + 10 * C_HID + c, tl.sum(dy * h), ATOMIC)
            _conv_write_grad(row + 9 * C_HID + c, tl.sum(dpre), ATOMIC)

            dw_base = row + c * 9
            _conv_write_grad(dw_base + 0, tl.sum(dpre * z00), ATOMIC)
            _conv_write_grad(dw_base + 1, tl.sum(dpre * z01), ATOMIC)
            _conv_write_grad(dw_base + 2, tl.sum(dpre * z02), ATOMIC)
            _conv_write_grad(dw_base + 3, tl.sum(dpre * z10), ATOMIC)
            _conv_write_grad(dw_base + 4, tl.sum(dpre * z11), ATOMIC)
            _conv_write_grad(dw_base + 5, tl.sum(dpre * z12), ATOMIC)
            _conv_write_grad(dw_base + 6, tl.sum(dpre * z20), ATOMIC)
            _conv_write_grad(dw_base + 7, tl.sum(dpre * z21), ATOMIC)
            _conv_write_grad(dw_base + 8, tl.sum(dpre * z22), ATOMIC)

    @triton.jit
    def _triton_causal_conv2d_bwd_dz_kernel(
        z_ptr,
        dy_ptr,
        w1_ptr,
        b1_ptr,
        w2_ptr,
        dz_ptr,
        B,
        N,
        D,
        stride_b,
        stride_n,
        C_HID: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_d = tl.program_id(2)

        t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)[:, None]
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)[None, :]
        valid_out = (t_offs < N) & (d_offs < D)

        z_base = z_ptr + pid_b * stride_b
        dy_base = dy_ptr + pid_b * stride_b

        dz = tl.load(dy_base + t_offs * stride_n + d_offs, mask=valid_out, other=0.0).to(tl.float32)

        # Output position (t + u, d + v) reads z[t, d] with kernel index r = 2 - u, s = 2 - v
        for u in tl.static_range(0, 3):
            for v in tl.static_range(0, 3):
                tu = t_offs + u
                dv = d_offs + v
                m_uv = (tu < N) & (dv < D)
                dy_uv = tl.load(dy_base + tu * stride_n + dv, mask=m_uv, other=0.0).to(tl.float32)

                z00 = _conv_load_shifted(z_base, tu, dv, -2, -2, N, D, stride_n, m_uv)
                z01 = _conv_load_shifted(z_base, tu, dv, -2, -1, N, D, stride_n, m_uv)
                z02 = _conv_load_shifted(z_base, tu, dv, -2, 0, N, D, stride_n, m_uv)
                z10 = _conv_load_shifted(z_base, tu, dv, -1, -2, N, D, stride_n, m_uv)
                z11 = _conv_load_shifted(z_base, tu, dv, -1, -1, N, D, stride_n, m_uv)
                z12 = _conv_load_shifted(z_base, tu, dv, -1, 0, N, D, stride_n, m_uv)
                z20 = _conv_load_shifted(z_base, tu, dv, 0, -2, N, D, stride_n, m_uv)
                z21 = _conv_load_shifted(z_base, tu, dv, 0, -1, N, D, stride_n, m_uv)
                z22 = _conv_load_shifted(z_base, tu, dv, 0, 0, N, D, stride_n, m_uv)

                k_idx = (2 - u) * 3 + (2 - v)
                for c in tl.static_range(0, C_HID):
                    w_base = w1_ptr + c * 9
                    pre = tl.load(b1_ptr + c).to(tl.float32)
                    pre += tl.load(w_base + 0).to(tl.float32) * z00
                    pre += tl.load(w_base + 1).to(tl.float32) * z01
                    pre += tl.load(w_base + 2).to(tl.float32) * z02
                    pre += tl.load(w_base + 3).to(tl.float32) * z10
                    pre += tl.load(w_base + 4).to(tl.float32) * z11
                    pre += tl.load(w_base + 5).to(tl.float32) * z12
                    pre += tl.load(w_base + 6).to(tl.float32) * z20
                    pre += tl.load(w_base + 7).to(tl.float32) * z21
                    pre += tl.load(w_base + 8).to(tl.float32) * z22
                    sig = tl.sigmoid(pre)
                    dsilu = sig * (1.0 + pre * (1.0 - sig))
                    w2c = tl.load(w2_ptr + c).to(tl.float32)
                    w_match = tl.load(w_base + k_idx).to(tl.float32)
                    dz += dy_uv * w2c * dsilu * w_match

        tl.store(dz_ptr + pid_b * stride_b + t_offs * stride_n + d_offs, dz.to(dz_ptr.dtype.element_ty), mask=valid_out)

    class _TritonCausalWavefrontConv2d(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx, z: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor
        ) -> torch.Tensor:
            z_c = z.contiguous()
            w1_c = w1.contiguous()
            b1_c = b1.contiguous()
            w2_c = w2.contiguous()
            b2_c = b2.contiguous()

            B, N, D = z_c.shape
            c_hid = w1_c.shape[0]
            out = torch.empty_like(z_c)
            block_t, block_d = 16, 32
            grid = (B, triton.cdiv(N, block_t), triton.cdiv(D, block_d))

            _triton_causal_conv2d_fwd_kernel[grid](
                z_c,
                w1_c,
                b1_c,
                w2_c,
                b2_c,
                out,
                B=B,
                N=N,
                D=D,
                stride_b=z_c.stride(0),
                stride_n=z_c.stride(1),
                C_HID=c_hid,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
            )
            ctx.save_for_backward(z_c, w1_c, b1_c, w2_c)
            ctx.b2_dtype = b2_c.dtype
            return out

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            z_c, w1_c, b1_c, w2_c = ctx.saved_tensors
            dz, dw1, db1, dw2, db2 = _triton_causal_conv2d_backward(z_c, dy.contiguous(), w1_c, b1_c, w2_c)
            return (
                dz,
                dw1.to(w1_c.dtype),
                db1.to(b1_c.dtype),
                dw2.to(w2_c.dtype),
                db2.to(ctx.b2_dtype),
            )

    def _triton_causal_conv2d_backward(z, dy, w1, b1, w2, *, atomic: bool = False, dz_t: int = 4):
        """Launch on contiguous tensors. The keyword overrides isolate the two optimizations in benchmarks."""
        B, N, D = z.shape
        c_hid = w1.shape[0]
        param_t, block_d = 16, 32
        d_tiles = triton.cdiv(D, block_d)
        param_grid = (B, triton.cdiv(N, param_t), d_tiles)
        sizes = (9 * c_hid, c_hid, c_hid, 1)
        if atomic:
            partials = torch.zeros((1, sum(sizes)), device=z.device, dtype=torch.float32)
        else:
            partials = torch.empty((math.prod(param_grid), sum(sizes)), device=z.device, dtype=torch.float32)

        _triton_causal_conv2d_bwd_params_kernel[param_grid](
            z, dy, w1, b1, w2, partials,
            B=B, N=N, D=D, stride_b=z.stride(0), stride_n=z.stride(1),
            C_HID=c_hid, BLOCK_T=param_t, BLOCK_D=block_d, ATOMIC=atomic,
        )
        # Reduce all parameters together. Release scratch before allocating dz.
        totals = partials[0] if atomic else partials.sum(dim=0)
        del partials
        dw1, db1, dw2, db2 = totals.split(sizes)

        # The unrolled 3x3 input gradient needs a smaller tile to limit register pressure.
        dz = torch.empty_like(z)
        dz_grid = (B, triton.cdiv(N, dz_t), d_tiles)
        _triton_causal_conv2d_bwd_dz_kernel[dz_grid](
            z, dy, w1, b1, w2, dz,
            B=B, N=N, D=D, stride_b=z.stride(0), stride_n=z.stride(1),
            C_HID=c_hid, BLOCK_T=dz_t, BLOCK_D=block_d,
        )
        return dz, dw1.view_as(w1), db1, dw2, db2

    @triton.jit
    def _triton_haar4_glu_fwd_kernel(
        g_ptr,
        u_ptr,
        y_ptr,
        d_cut,
        g_groups,
        BLOCK_G: tl.constexpr,
    ):
        """Fused 2-level (4-pt) Haar SwiGLU for d_cut <= 4*G (scale_in = 0.5)."""
        row = tl.program_id(0)
        pid_g = tl.program_id(1)
        g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
        mg = g < g_groups
        base = row * d_cut
        inv_s2 = 0.7071067811865475


        o0 = g
        o1 = g_groups + g
        o2 = 2 * g_groups + 2 * g
        o3 = o2 + 1

        # IDWT2(g)
        ga0, gd1, gd20, gd21 = _haar_ld(g_ptr, base, o0, mg, d_cut), _haar_ld(g_ptr, base, o1, mg, d_cut), _haar_ld(g_ptr, base, o2, mg, d_cut), _haar_ld(g_ptr, base, o3, mg, d_cut)
        gs0 = (ga0 + gd1) * inv_s2
        gs1 = (ga0 - gd1) * inv_s2
        gx0, gx1 = (gs0 + gd20) * inv_s2, (gs0 - gd20) * inv_s2
        gx2, gx3 = (gs1 + gd21) * inv_s2, (gs1 - gd21) * inv_s2

        # IDWT2(u)
        ua0, ud1, ud20, ud21 = _haar_ld(u_ptr, base, o0, mg, d_cut), _haar_ld(u_ptr, base, o1, mg, d_cut), _haar_ld(u_ptr, base, o2, mg, d_cut), _haar_ld(u_ptr, base, o3, mg, d_cut)
        us0 = (ua0 + ud1) * inv_s2
        us1 = (ua0 - ud1) * inv_s2
        ux0, ux1 = (us0 + ud20) * inv_s2, (us0 - ud20) * inv_s2
        ux2, ux3 = (us1 + ud21) * inv_s2, (us1 - ud21) * inv_s2

        # Spatial SwiGLU with scale_in = 0.5
        s0, s1, s2, s3 = gx0 * 0.5, gx1 * 0.5, gx2 * 0.5, gx3 * 0.5
        y0 = (s0 * tl.sigmoid(s0)) * ux0
        y1 = (s1 * tl.sigmoid(s1)) * ux1
        y2 = (s2 * tl.sigmoid(s2)) * ux2
        y3 = (s3 * tl.sigmoid(s3)) * ux3

        # DWT2(y)
        t0, yd20 = (y0 + y1) * inv_s2, (y0 - y1) * inv_s2
        t1, yd21 = (y2 + y3) * inv_s2, (y2 - y3) * inv_s2
        ya0, yd1 = (t0 + t1) * inv_s2, (t0 - t1) * inv_s2

        _haar_st(y_ptr, base, o0, ya0, mg, d_cut)
        _haar_st(y_ptr, base, o1, yd1, mg, d_cut)
        _haar_st(y_ptr, base, o2, yd20, mg, d_cut)
        _haar_st(y_ptr, base, o3, yd21, mg, d_cut)

    @triton.jit
    def _triton_haar4_glu_bwd_kernel(
        g_ptr,
        u_ptr,
        dy_ptr,
        dg_ptr,
        du_ptr,
        d_cut,
        g_groups,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid_g = tl.program_id(1)
        g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
        mg = g < g_groups
        base = row * d_cut
        inv_s2 = 0.7071067811865475


        o0 = g
        o1 = g_groups + g
        o2 = 2 * g_groups + 2 * g
        o3 = o2 + 1

        ga0, gd1, gd20, gd21 = _haar_ld(g_ptr, base, o0, mg, d_cut), _haar_ld(g_ptr, base, o1, mg, d_cut), _haar_ld(g_ptr, base, o2, mg, d_cut), _haar_ld(g_ptr, base, o3, mg, d_cut)
        gs0, gs1 = (ga0 + gd1) * inv_s2, (ga0 - gd1) * inv_s2
        gx0, gx1 = (gs0 + gd20) * inv_s2, (gs0 - gd20) * inv_s2
        gx2, gx3 = (gs1 + gd21) * inv_s2, (gs1 - gd21) * inv_s2

        ua0, ud1, ud20, ud21 = _haar_ld(u_ptr, base, o0, mg, d_cut), _haar_ld(u_ptr, base, o1, mg, d_cut), _haar_ld(u_ptr, base, o2, mg, d_cut), _haar_ld(u_ptr, base, o3, mg, d_cut)
        us0, us1 = (ua0 + ud1) * inv_s2, (ua0 - ud1) * inv_s2
        ux0, ux1 = (us0 + ud20) * inv_s2, (us0 - ud20) * inv_s2
        ux2, ux3 = (us1 + ud21) * inv_s2, (us1 - ud21) * inv_s2

        ya0, yd1, yd20, yd21 = _haar_ld(dy_ptr, base, o0, mg, d_cut), _haar_ld(dy_ptr, base, o1, mg, d_cut), _haar_ld(dy_ptr, base, o2, mg, d_cut), _haar_ld(dy_ptr, base, o3, mg, d_cut)
        ys0, ys1 = (ya0 + yd1) * inv_s2, (ya0 - yd1) * inv_s2
        dy0, dy1 = (ys0 + yd20) * inv_s2, (ys0 - yd20) * inv_s2
        dy2, dy3 = (ys1 + yd21) * inv_s2, (ys1 - yd21) * inv_s2

        s0, s1, s2, s3 = gx0 * 0.5, gx1 * 0.5, gx2 * 0.5, gx3 * 0.5
        sig0, sig1, sig2, sig3 = tl.sigmoid(s0), tl.sigmoid(s1), tl.sigmoid(s2), tl.sigmoid(s3)

        du0, du1 = dy0 * s0 * sig0, dy1 * s1 * sig1
        du2, du3 = dy2 * s2 * sig2, dy3 * s3 * sig3
        dg0 = dy0 * (sig0 * (1.0 + s0 * (1.0 - sig0))) * 0.5 * ux0
        dg1 = dy1 * (sig1 * (1.0 + s1 * (1.0 - sig1))) * 0.5 * ux1
        dg2 = dy2 * (sig2 * (1.0 + s2 * (1.0 - sig2))) * 0.5 * ux2
        dg3 = dy3 * (sig3 * (1.0 + s3 * (1.0 - sig3))) * 0.5 * ux3

        # DWT2(dg)
        gt0, dgd20 = (dg0 + dg1) * inv_s2, (dg0 - dg1) * inv_s2
        gt1, dgd21 = (dg2 + dg3) * inv_s2, (dg2 - dg3) * inv_s2
        dga0, dgd1 = (gt0 + gt1) * inv_s2, (gt0 - gt1) * inv_s2
        _haar_st(dg_ptr, base, o0, dga0, mg, d_cut)
        _haar_st(dg_ptr, base, o1, dgd1, mg, d_cut)
        _haar_st(dg_ptr, base, o2, dgd20, mg, d_cut)
        _haar_st(dg_ptr, base, o3, dgd21, mg, d_cut)

        # DWT2(du)
        ut0, dud20 = (du0 + du1) * inv_s2, (du0 - du1) * inv_s2
        ut1, dud21 = (du2 + du3) * inv_s2, (du2 - du3) * inv_s2
        dua0, dud1 = (ut0 + ut1) * inv_s2, (ut0 - ut1) * inv_s2
        _haar_st(du_ptr, base, o0, dua0, mg, d_cut)
        _haar_st(du_ptr, base, o1, dud1, mg, d_cut)
        _haar_st(du_ptr, base, o2, dud20, mg, d_cut)
        _haar_st(du_ptr, base, o3, dud21, mg, d_cut)

    @triton.jit
    def _triton_haar8_glu_fwd_kernel(
        g_ptr,
        u_ptr,
        y_ptr,
        d_cut,
        g_groups,
        BLOCK_G: tl.constexpr,
    ):
        """Fused 3-level (8-pt) Haar SwiGLU for 4*G < d_cut <= 8*G (scale_in = 1/sqrt(2))."""
        row = tl.program_id(0)
        pid_g = tl.program_id(1)
        g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
        mg = g < g_groups
        base = row * d_cut
        inv_s2 = 0.7071067811865475


        o0 = g
        o1 = g_groups + g
        o20 = 2 * g_groups + 2 * g
        o21 = o20 + 1
        o30 = 4 * g_groups + 4 * g
        o31, o32, o33 = o30 + 1, o30 + 2, o30 + 3

        # IDWT3(g)
        ga0, gd1 = _haar_ld(g_ptr, base, o0, mg, d_cut), _haar_ld(g_ptr, base, o1, mg, d_cut)
        gd20, gd21 = _haar_ld(g_ptr, base, o20, mg, d_cut), _haar_ld(g_ptr, base, o21, mg, d_cut)
        gd30, gd31, gd32, gd33 = _haar_ld(g_ptr, base, o30, mg, d_cut), _haar_ld(g_ptr, base, o31, mg, d_cut), _haar_ld(g_ptr, base, o32, mg, d_cut), _haar_ld(g_ptr, base, o33, mg, d_cut)
        gs0, gs1 = (ga0 + gd1) * inv_s2, (ga0 - gd1) * inv_s2
        gt0, gt1 = (gs0 + gd20) * inv_s2, (gs0 - gd20) * inv_s2
        gt2, gt3 = (gs1 + gd21) * inv_s2, (gs1 - gd21) * inv_s2
        gx0, gx1 = (gt0 + gd30) * inv_s2, (gt0 - gd30) * inv_s2
        gx2, gx3 = (gt1 + gd31) * inv_s2, (gt1 - gd31) * inv_s2
        gx4, gx5 = (gt2 + gd32) * inv_s2, (gt2 - gd32) * inv_s2
        gx6, gx7 = (gt3 + gd33) * inv_s2, (gt3 - gd33) * inv_s2

        # IDWT3(u)
        ua0, ud1 = _haar_ld(u_ptr, base, o0, mg, d_cut), _haar_ld(u_ptr, base, o1, mg, d_cut)
        ud20, ud21 = _haar_ld(u_ptr, base, o20, mg, d_cut), _haar_ld(u_ptr, base, o21, mg, d_cut)
        ud30, ud31, ud32, ud33 = _haar_ld(u_ptr, base, o30, mg, d_cut), _haar_ld(u_ptr, base, o31, mg, d_cut), _haar_ld(u_ptr, base, o32, mg, d_cut), _haar_ld(u_ptr, base, o33, mg, d_cut)
        us0, us1 = (ua0 + ud1) * inv_s2, (ua0 - ud1) * inv_s2
        ut0, ut1 = (us0 + ud20) * inv_s2, (us0 - ud20) * inv_s2
        ut2, ut3 = (us1 + ud21) * inv_s2, (us1 - ud21) * inv_s2
        ux0, ux1 = (ut0 + ud30) * inv_s2, (ut0 - ud30) * inv_s2
        ux2, ux3 = (ut1 + ud31) * inv_s2, (ut1 - ud31) * inv_s2
        ux4, ux5 = (ut2 + ud32) * inv_s2, (ut2 - ud32) * inv_s2
        ux6, ux7 = (ut3 + ud33) * inv_s2, (ut3 - ud33) * inv_s2

        # Spatial SwiGLU with scale_in = inv_s2
        s0, s1 = gx0 * inv_s2, gx1 * inv_s2
        s2, s3 = gx2 * inv_s2, gx3 * inv_s2
        s4, s5 = gx4 * inv_s2, gx5 * inv_s2
        s6, s7 = gx6 * inv_s2, gx7 * inv_s2
        y0, y1 = (s0 * tl.sigmoid(s0)) * ux0, (s1 * tl.sigmoid(s1)) * ux1
        y2, y3 = (s2 * tl.sigmoid(s2)) * ux2, (s3 * tl.sigmoid(s3)) * ux3
        y4, y5 = (s4 * tl.sigmoid(s4)) * ux4, (s5 * tl.sigmoid(s5)) * ux5
        y6, y7 = (s6 * tl.sigmoid(s6)) * ux6, (s7 * tl.sigmoid(s7)) * ux7

        # DWT3(y)
        r0, yd30 = (y0 + y1) * inv_s2, (y0 - y1) * inv_s2
        r1, yd31 = (y2 + y3) * inv_s2, (y2 - y3) * inv_s2
        r2, yd32 = (y4 + y5) * inv_s2, (y4 - y5) * inv_s2
        r3, yd33 = (y6 + y7) * inv_s2, (y6 - y7) * inv_s2
        q0, yd20 = (r0 + r1) * inv_s2, (r0 - r1) * inv_s2
        q1, yd21 = (r2 + r3) * inv_s2, (r2 - r3) * inv_s2
        ya0, yd1 = (q0 + q1) * inv_s2, (q0 - q1) * inv_s2

        _haar_st(y_ptr, base, o0, ya0, mg, d_cut)
        _haar_st(y_ptr, base, o1, yd1, mg, d_cut)
        _haar_st(y_ptr, base, o20, yd20, mg, d_cut)
        _haar_st(y_ptr, base, o21, yd21, mg, d_cut)
        _haar_st(y_ptr, base, o30, yd30, mg, d_cut)
        _haar_st(y_ptr, base, o31, yd31, mg, d_cut)
        _haar_st(y_ptr, base, o32, yd32, mg, d_cut)
        _haar_st(y_ptr, base, o33, yd33, mg, d_cut)

    @triton.jit
    def _triton_haar8_glu_bwd_kernel(
        g_ptr,
        u_ptr,
        dy_ptr,
        dg_ptr,
        du_ptr,
        d_cut,
        g_groups,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid_g = tl.program_id(1)
        g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
        mg = g < g_groups
        base = row * d_cut
        inv_s2 = 0.7071067811865475


        o0 = g
        o1 = g_groups + g
        o20 = 2 * g_groups + 2 * g
        o21 = o20 + 1
        o30 = 4 * g_groups + 4 * g
        o31, o32, o33 = o30 + 1, o30 + 2, o30 + 3

        ga0, gd1 = _haar_ld(g_ptr, base, o0, mg, d_cut), _haar_ld(g_ptr, base, o1, mg, d_cut)
        gd20, gd21 = _haar_ld(g_ptr, base, o20, mg, d_cut), _haar_ld(g_ptr, base, o21, mg, d_cut)
        gd30, gd31, gd32, gd33 = _haar_ld(g_ptr, base, o30, mg, d_cut), _haar_ld(g_ptr, base, o31, mg, d_cut), _haar_ld(g_ptr, base, o32, mg, d_cut), _haar_ld(g_ptr, base, o33, mg, d_cut)
        gs0, gs1 = (ga0 + gd1) * inv_s2, (ga0 - gd1) * inv_s2
        gt0, gt1 = (gs0 + gd20) * inv_s2, (gs0 - gd20) * inv_s2
        gt2, gt3 = (gs1 + gd21) * inv_s2, (gs1 - gd21) * inv_s2
        gx0, gx1 = (gt0 + gd30) * inv_s2, (gt0 - gd30) * inv_s2
        gx2, gx3 = (gt1 + gd31) * inv_s2, (gt1 - gd31) * inv_s2
        gx4, gx5 = (gt2 + gd32) * inv_s2, (gt2 - gd32) * inv_s2
        gx6, gx7 = (gt3 + gd33) * inv_s2, (gt3 - gd33) * inv_s2

        ua0, ud1 = _haar_ld(u_ptr, base, o0, mg, d_cut), _haar_ld(u_ptr, base, o1, mg, d_cut)
        ud20, ud21 = _haar_ld(u_ptr, base, o20, mg, d_cut), _haar_ld(u_ptr, base, o21, mg, d_cut)
        ud30, ud31, ud32, ud33 = _haar_ld(u_ptr, base, o30, mg, d_cut), _haar_ld(u_ptr, base, o31, mg, d_cut), _haar_ld(u_ptr, base, o32, mg, d_cut), _haar_ld(u_ptr, base, o33, mg, d_cut)
        us0, us1 = (ua0 + ud1) * inv_s2, (ua0 - ud1) * inv_s2
        ut0, ut1 = (us0 + ud20) * inv_s2, (us0 - ud20) * inv_s2
        ut2, ut3 = (us1 + ud21) * inv_s2, (us1 - ud21) * inv_s2
        ux0, ux1 = (ut0 + ud30) * inv_s2, (ut0 - ud30) * inv_s2
        ux2, ux3 = (ut1 + ud31) * inv_s2, (ut1 - ud31) * inv_s2
        ux4, ux5 = (ut2 + ud32) * inv_s2, (ut2 - ud32) * inv_s2
        ux6, ux7 = (ut3 + ud33) * inv_s2, (ut3 - ud33) * inv_s2

        ya0, yd1 = _haar_ld(dy_ptr, base, o0, mg, d_cut), _haar_ld(dy_ptr, base, o1, mg, d_cut)
        yd20, yd21 = _haar_ld(dy_ptr, base, o20, mg, d_cut), _haar_ld(dy_ptr, base, o21, mg, d_cut)
        yd30, yd31, yd32, yd33 = _haar_ld(dy_ptr, base, o30, mg, d_cut), _haar_ld(dy_ptr, base, o31, mg, d_cut), _haar_ld(dy_ptr, base, o32, mg, d_cut), _haar_ld(dy_ptr, base, o33, mg, d_cut)
        ys0, ys1 = (ya0 + yd1) * inv_s2, (ya0 - yd1) * inv_s2
        yt0, yt1 = (ys0 + yd20) * inv_s2, (ys0 - yd20) * inv_s2
        yt2, yt3 = (ys1 + yd21) * inv_s2, (ys1 - yd21) * inv_s2
        dy0, dy1 = (yt0 + yd30) * inv_s2, (yt0 - yd30) * inv_s2
        dy2, dy3 = (yt1 + yd31) * inv_s2, (yt1 - yd31) * inv_s2
        dy4, dy5 = (yt2 + yd32) * inv_s2, (yt2 - yd32) * inv_s2
        dy6, dy7 = (yt3 + yd33) * inv_s2, (yt3 - yd33) * inv_s2

        s0, s1 = gx0 * inv_s2, gx1 * inv_s2
        s2, s3 = gx2 * inv_s2, gx3 * inv_s2
        s4, s5 = gx4 * inv_s2, gx5 * inv_s2
        s6, s7 = gx6 * inv_s2, gx7 * inv_s2
        sig0, sig1 = tl.sigmoid(s0), tl.sigmoid(s1)
        sig2, sig3 = tl.sigmoid(s2), tl.sigmoid(s3)
        sig4, sig5 = tl.sigmoid(s4), tl.sigmoid(s5)
        sig6, sig7 = tl.sigmoid(s6), tl.sigmoid(s7)

        du0, du1 = dy0 * s0 * sig0, dy1 * s1 * sig1
        du2, du3 = dy2 * s2 * sig2, dy3 * s3 * sig3
        du4, du5 = dy4 * s4 * sig4, dy5 * s5 * sig5
        du6, du7 = dy6 * s6 * sig6, dy7 * s7 * sig7

        dg0 = dy0 * (sig0 * (1.0 + s0 * (1.0 - sig0))) * inv_s2 * ux0
        dg1 = dy1 * (sig1 * (1.0 + s1 * (1.0 - sig1))) * inv_s2 * ux1
        dg2 = dy2 * (sig2 * (1.0 + s2 * (1.0 - sig2))) * inv_s2 * ux2
        dg3 = dy3 * (sig3 * (1.0 + s3 * (1.0 - sig3))) * inv_s2 * ux3
        dg4 = dy4 * (sig4 * (1.0 + s4 * (1.0 - sig4))) * inv_s2 * ux4
        dg5 = dy5 * (sig5 * (1.0 + s5 * (1.0 - sig5))) * inv_s2 * ux5
        dg6 = dy6 * (sig6 * (1.0 + s6 * (1.0 - sig6))) * inv_s2 * ux6
        dg7 = dy7 * (sig7 * (1.0 + s7 * (1.0 - sig7))) * inv_s2 * ux7

        gr0, dgd30 = (dg0 + dg1) * inv_s2, (dg0 - dg1) * inv_s2
        gr1, dgd31 = (dg2 + dg3) * inv_s2, (dg2 - dg3) * inv_s2
        gr2, dgd32 = (dg4 + dg5) * inv_s2, (dg4 - dg5) * inv_s2
        gr3, dgd33 = (dg6 + dg7) * inv_s2, (dg6 - dg7) * inv_s2
        gq0, dgd20 = (gr0 + gr1) * inv_s2, (gr0 - gr1) * inv_s2
        gq1, dgd21 = (gr2 + gr3) * inv_s2, (gr2 - gr3) * inv_s2
        dga0, dgd1 = (gq0 + gq1) * inv_s2, (gq0 - gq1) * inv_s2

        _haar_st(dg_ptr, base, o0, dga0, mg, d_cut)
        _haar_st(dg_ptr, base, o1, dgd1, mg, d_cut)
        _haar_st(dg_ptr, base, o20, dgd20, mg, d_cut)
        _haar_st(dg_ptr, base, o21, dgd21, mg, d_cut)
        _haar_st(dg_ptr, base, o30, dgd30, mg, d_cut)
        _haar_st(dg_ptr, base, o31, dgd31, mg, d_cut)
        _haar_st(dg_ptr, base, o32, dgd32, mg, d_cut)
        _haar_st(dg_ptr, base, o33, dgd33, mg, d_cut)

        ur0, dud30 = (du0 + du1) * inv_s2, (du0 - du1) * inv_s2
        ur1, dud31 = (du2 + du3) * inv_s2, (du2 - du3) * inv_s2
        ur2, dud32 = (du4 + du5) * inv_s2, (du4 - du5) * inv_s2
        ur3, dud33 = (du6 + du7) * inv_s2, (du6 - du7) * inv_s2
        uq0, dud20 = (ur0 + ur1) * inv_s2, (ur0 - ur1) * inv_s2
        uq1, dud21 = (ur2 + ur3) * inv_s2, (ur2 - ur3) * inv_s2
        dua0, dud1 = (uq0 + uq1) * inv_s2, (uq0 - uq1) * inv_s2

        _haar_st(du_ptr, base, o0, dua0, mg, d_cut)
        _haar_st(du_ptr, base, o1, dud1, mg, d_cut)
        _haar_st(du_ptr, base, o20, dud20, mg, d_cut)
        _haar_st(du_ptr, base, o21, dud21, mg, d_cut)
        _haar_st(du_ptr, base, o30, dud30, mg, d_cut)
        _haar_st(du_ptr, base, o31, dud31, mg, d_cut)
        _haar_st(du_ptr, base, o32, dud32, mg, d_cut)
        _haar_st(du_ptr, base, o33, dud33, mg, d_cut)

    @triton.jit
    def _triton_haar16_glu_fwd_kernel(
        g_ptr,
        u_ptr,
        y_ptr,
        d_cut,
        g_groups,
        BLOCK_G: tl.constexpr,
    ):
        """Fused 4-level (16-pt) Haar SwiGLU for d_cut > 8*G (scale_in = 1.0)."""
        row = tl.program_id(0)
        pid_g = tl.program_id(1)
        g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
        mg = g < g_groups
        base = row * d_cut
        inv_s2 = 0.7071067811865475


        o0 = g
        o1 = g_groups + g
        o20 = 2 * g_groups + 2 * g
        o21 = o20 + 1
        o30 = 4 * g_groups + 4 * g
        o31, o32, o33 = o30 + 1, o30 + 2, o30 + 3
        o40 = 8 * g_groups + 8 * g
        o41, o42, o43 = o40 + 1, o40 + 2, o40 + 3
        o44, o45, o46, o47 = o40 + 4, o40 + 5, o40 + 6, o40 + 7

        # IDWT4(g)
        ga0, gd1 = _haar_ld(g_ptr, base, o0, mg, d_cut), _haar_ld(g_ptr, base, o1, mg, d_cut)
        gd20, gd21 = _haar_ld(g_ptr, base, o20, mg, d_cut), _haar_ld(g_ptr, base, o21, mg, d_cut)
        gd30, gd31, gd32, gd33 = _haar_ld(g_ptr, base, o30, mg, d_cut), _haar_ld(g_ptr, base, o31, mg, d_cut), _haar_ld(g_ptr, base, o32, mg, d_cut), _haar_ld(g_ptr, base, o33, mg, d_cut)
        gd40, gd41, gd42, gd43 = _haar_ld(g_ptr, base, o40, mg, d_cut), _haar_ld(g_ptr, base, o41, mg, d_cut), _haar_ld(g_ptr, base, o42, mg, d_cut), _haar_ld(g_ptr, base, o43, mg, d_cut)
        gd44, gd45, gd46, gd47 = _haar_ld(g_ptr, base, o44, mg, d_cut), _haar_ld(g_ptr, base, o45, mg, d_cut), _haar_ld(g_ptr, base, o46, mg, d_cut), _haar_ld(g_ptr, base, o47, mg, d_cut)

        gs0, gs1 = (ga0 + gd1) * inv_s2, (ga0 - gd1) * inv_s2
        gt0, gt1 = (gs0 + gd20) * inv_s2, (gs0 - gd20) * inv_s2
        gt2, gt3 = (gs1 + gd21) * inv_s2, (gs1 - gd21) * inv_s2
        gq0, gq1 = (gt0 + gd30) * inv_s2, (gt0 - gd30) * inv_s2
        gq2, gq3 = (gt1 + gd31) * inv_s2, (gt1 - gd31) * inv_s2
        gq4, gq5 = (gt2 + gd32) * inv_s2, (gt2 - gd32) * inv_s2
        gq6, gq7 = (gt3 + gd33) * inv_s2, (gt3 - gd33) * inv_s2

        gx0, gx1 = (gq0 + gd40) * inv_s2, (gq0 - gd40) * inv_s2
        gx2, gx3 = (gq1 + gd41) * inv_s2, (gq1 - gd41) * inv_s2
        gx4, gx5 = (gq2 + gd42) * inv_s2, (gq2 - gd42) * inv_s2
        gx6, gx7 = (gq3 + gd43) * inv_s2, (gq3 - gd43) * inv_s2
        gx8, gx9 = (gq4 + gd44) * inv_s2, (gq4 - gd44) * inv_s2
        gx10, gx11 = (gq5 + gd45) * inv_s2, (gq5 - gd45) * inv_s2
        gx12, gx13 = (gq6 + gd46) * inv_s2, (gq6 - gd46) * inv_s2
        gx14, gx15 = (gq7 + gd47) * inv_s2, (gq7 - gd47) * inv_s2

        # IDWT4(u)
        ua0, ud1 = _haar_ld(u_ptr, base, o0, mg, d_cut), _haar_ld(u_ptr, base, o1, mg, d_cut)
        ud20, ud21 = _haar_ld(u_ptr, base, o20, mg, d_cut), _haar_ld(u_ptr, base, o21, mg, d_cut)
        ud30, ud31, ud32, ud33 = _haar_ld(u_ptr, base, o30, mg, d_cut), _haar_ld(u_ptr, base, o31, mg, d_cut), _haar_ld(u_ptr, base, o32, mg, d_cut), _haar_ld(u_ptr, base, o33, mg, d_cut)
        ud40, ud41, ud42, ud43 = _haar_ld(u_ptr, base, o40, mg, d_cut), _haar_ld(u_ptr, base, o41, mg, d_cut), _haar_ld(u_ptr, base, o42, mg, d_cut), _haar_ld(u_ptr, base, o43, mg, d_cut)
        ud44, ud45, ud46, ud47 = _haar_ld(u_ptr, base, o44, mg, d_cut), _haar_ld(u_ptr, base, o45, mg, d_cut), _haar_ld(u_ptr, base, o46, mg, d_cut), _haar_ld(u_ptr, base, o47, mg, d_cut)

        us0, us1 = (ua0 + ud1) * inv_s2, (ua0 - ud1) * inv_s2
        ut0, ut1 = (us0 + ud20) * inv_s2, (us0 - ud20) * inv_s2
        ut2, ut3 = (us1 + ud21) * inv_s2, (us1 - ud21) * inv_s2
        uq0, uq1 = (ut0 + ud30) * inv_s2, (ut0 - ud30) * inv_s2
        uq2, uq3 = (ut1 + ud31) * inv_s2, (ut1 - ud31) * inv_s2
        uq4, uq5 = (ut2 + ud32) * inv_s2, (ut2 - ud32) * inv_s2
        uq6, uq7 = (ut3 + ud33) * inv_s2, (ut3 - ud33) * inv_s2

        ux0, ux1 = (uq0 + ud40) * inv_s2, (uq0 - ud40) * inv_s2
        ux2, ux3 = (uq1 + ud41) * inv_s2, (uq1 - ud41) * inv_s2
        ux4, ux5 = (uq2 + ud42) * inv_s2, (uq2 - ud42) * inv_s2
        ux6, ux7 = (uq3 + ud43) * inv_s2, (uq3 - ud43) * inv_s2
        ux8, ux9 = (uq4 + ud44) * inv_s2, (uq4 - ud44) * inv_s2
        ux10, ux11 = (uq5 + ud45) * inv_s2, (uq5 - ud45) * inv_s2
        ux12, ux13 = (uq6 + ud46) * inv_s2, (uq6 - ud46) * inv_s2
        ux14, ux15 = (uq7 + ud47) * inv_s2, (uq7 - ud47) * inv_s2

        # Spatial SwiGLU
        y0, y1 = (gx0 * tl.sigmoid(gx0)) * ux0, (gx1 * tl.sigmoid(gx1)) * ux1
        y2, y3 = (gx2 * tl.sigmoid(gx2)) * ux2, (gx3 * tl.sigmoid(gx3)) * ux3
        y4, y5 = (gx4 * tl.sigmoid(gx4)) * ux4, (gx5 * tl.sigmoid(gx5)) * ux5
        y6, y7 = (gx6 * tl.sigmoid(gx6)) * ux6, (gx7 * tl.sigmoid(gx7)) * ux7
        y8, y9 = (gx8 * tl.sigmoid(gx8)) * ux8, (gx9 * tl.sigmoid(gx9)) * ux9
        y10, y11 = (gx10 * tl.sigmoid(gx10)) * ux10, (gx11 * tl.sigmoid(gx11)) * ux11
        y12, y13 = (gx12 * tl.sigmoid(gx12)) * ux12, (gx13 * tl.sigmoid(gx13)) * ux13
        y14, y15 = (gx14 * tl.sigmoid(gx14)) * ux14, (gx15 * tl.sigmoid(gx15)) * ux15

        # DWT4(y)
        p0, yd40 = (y0 + y1) * inv_s2, (y0 - y1) * inv_s2
        p1, yd41 = (y2 + y3) * inv_s2, (y2 - y3) * inv_s2
        p2, yd42 = (y4 + y5) * inv_s2, (y4 - y5) * inv_s2
        p3, yd43 = (y6 + y7) * inv_s2, (y6 - y7) * inv_s2
        p4, yd44 = (y8 + y9) * inv_s2, (y8 - y9) * inv_s2
        p5, yd45 = (y10 + y11) * inv_s2, (y10 - y11) * inv_s2
        p6, yd46 = (y12 + y13) * inv_s2, (y12 - y13) * inv_s2
        p7, yd47 = (y14 + y15) * inv_s2, (y14 - y15) * inv_s2

        r0, yd30 = (p0 + p1) * inv_s2, (p0 - p1) * inv_s2
        r1, yd31 = (p2 + p3) * inv_s2, (p2 - p3) * inv_s2
        r2, yd32 = (p4 + p5) * inv_s2, (p4 - p5) * inv_s2
        r3, yd33 = (p6 + p7) * inv_s2, (p6 - p7) * inv_s2
        q0, yd20 = (r0 + r1) * inv_s2, (r0 - r1) * inv_s2
        q1, yd21 = (r2 + r3) * inv_s2, (r2 - r3) * inv_s2
        ya0, yd1 = (q0 + q1) * inv_s2, (q0 - q1) * inv_s2

        _haar_st(y_ptr, base, o0, ya0, mg, d_cut)
        _haar_st(y_ptr, base, o1, yd1, mg, d_cut)
        _haar_st(y_ptr, base, o20, yd20, mg, d_cut)
        _haar_st(y_ptr, base, o21, yd21, mg, d_cut)
        _haar_st(y_ptr, base, o30, yd30, mg, d_cut)
        _haar_st(y_ptr, base, o31, yd31, mg, d_cut)
        _haar_st(y_ptr, base, o32, yd32, mg, d_cut)
        _haar_st(y_ptr, base, o33, yd33, mg, d_cut)
        _haar_st(y_ptr, base, o40, yd40, mg, d_cut)
        _haar_st(y_ptr, base, o41, yd41, mg, d_cut)
        _haar_st(y_ptr, base, o42, yd42, mg, d_cut)
        _haar_st(y_ptr, base, o43, yd43, mg, d_cut)
        _haar_st(y_ptr, base, o44, yd44, mg, d_cut)
        _haar_st(y_ptr, base, o45, yd45, mg, d_cut)
        _haar_st(y_ptr, base, o46, yd46, mg, d_cut)
        _haar_st(y_ptr, base, o47, yd47, mg, d_cut)

    @triton.jit
    def _triton_haar16_glu_bwd_kernel(
        g_ptr,
        u_ptr,
        dy_ptr,
        dg_ptr,
        du_ptr,
        d_cut,
        g_groups,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid_g = tl.program_id(1)
        g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
        mg = g < g_groups
        base = row * d_cut
        inv_s2 = 0.7071067811865475


        o0 = g
        o1 = g_groups + g
        o20 = 2 * g_groups + 2 * g
        o21 = o20 + 1
        o30 = 4 * g_groups + 4 * g
        o31, o32, o33 = o30 + 1, o30 + 2, o30 + 3
        o40 = 8 * g_groups + 8 * g
        o41, o42, o43 = o40 + 1, o40 + 2, o40 + 3
        o44, o45, o46, o47 = o40 + 4, o40 + 5, o40 + 6, o40 + 7

        # IDWT4(g)
        ga0, gd1 = _haar_ld(g_ptr, base, o0, mg, d_cut), _haar_ld(g_ptr, base, o1, mg, d_cut)
        gd20, gd21 = _haar_ld(g_ptr, base, o20, mg, d_cut), _haar_ld(g_ptr, base, o21, mg, d_cut)
        gd30, gd31, gd32, gd33 = _haar_ld(g_ptr, base, o30, mg, d_cut), _haar_ld(g_ptr, base, o31, mg, d_cut), _haar_ld(g_ptr, base, o32, mg, d_cut), _haar_ld(g_ptr, base, o33, mg, d_cut)
        gd40, gd41, gd42, gd43 = _haar_ld(g_ptr, base, o40, mg, d_cut), _haar_ld(g_ptr, base, o41, mg, d_cut), _haar_ld(g_ptr, base, o42, mg, d_cut), _haar_ld(g_ptr, base, o43, mg, d_cut)
        gd44, gd45, gd46, gd47 = _haar_ld(g_ptr, base, o44, mg, d_cut), _haar_ld(g_ptr, base, o45, mg, d_cut), _haar_ld(g_ptr, base, o46, mg, d_cut), _haar_ld(g_ptr, base, o47, mg, d_cut)

        gs0, gs1 = (ga0 + gd1) * inv_s2, (ga0 - gd1) * inv_s2
        gt0, gt1 = (gs0 + gd20) * inv_s2, (gs0 - gd20) * inv_s2
        gt2, gt3 = (gs1 + gd21) * inv_s2, (gs1 - gd21) * inv_s2
        gq0, gq1 = (gt0 + gd30) * inv_s2, (gt0 - gd30) * inv_s2
        gq2, gq3 = (gt1 + gd31) * inv_s2, (gt1 - gd31) * inv_s2
        gq4, gq5 = (gt2 + gd32) * inv_s2, (gt2 - gd32) * inv_s2
        gq6, gq7 = (gt3 + gd33) * inv_s2, (gt3 - gd33) * inv_s2

        gx0, gx1 = (gq0 + gd40) * inv_s2, (gq0 - gd40) * inv_s2
        gx2, gx3 = (gq1 + gd41) * inv_s2, (gq1 - gd41) * inv_s2
        gx4, gx5 = (gq2 + gd42) * inv_s2, (gq2 - gd42) * inv_s2
        gx6, gx7 = (gq3 + gd43) * inv_s2, (gq3 - gd43) * inv_s2
        gx8, gx9 = (gq4 + gd44) * inv_s2, (gq4 - gd44) * inv_s2
        gx10, gx11 = (gq5 + gd45) * inv_s2, (gq5 - gd45) * inv_s2
        gx12, gx13 = (gq6 + gd46) * inv_s2, (gq6 - gd46) * inv_s2
        gx14, gx15 = (gq7 + gd47) * inv_s2, (gq7 - gd47) * inv_s2

        # IDWT4(u)
        ua0, ud1 = _haar_ld(u_ptr, base, o0, mg, d_cut), _haar_ld(u_ptr, base, o1, mg, d_cut)
        ud20, ud21 = _haar_ld(u_ptr, base, o20, mg, d_cut), _haar_ld(u_ptr, base, o21, mg, d_cut)
        ud30, ud31, ud32, ud33 = _haar_ld(u_ptr, base, o30, mg, d_cut), _haar_ld(u_ptr, base, o31, mg, d_cut), _haar_ld(u_ptr, base, o32, mg, d_cut), _haar_ld(u_ptr, base, o33, mg, d_cut)
        ud40, ud41, ud42, ud43 = _haar_ld(u_ptr, base, o40, mg, d_cut), _haar_ld(u_ptr, base, o41, mg, d_cut), _haar_ld(u_ptr, base, o42, mg, d_cut), _haar_ld(u_ptr, base, o43, mg, d_cut)
        ud44, ud45, ud46, ud47 = _haar_ld(u_ptr, base, o44, mg, d_cut), _haar_ld(u_ptr, base, o45, mg, d_cut), _haar_ld(u_ptr, base, o46, mg, d_cut), _haar_ld(u_ptr, base, o47, mg, d_cut)

        us0, us1 = (ua0 + ud1) * inv_s2, (ua0 - ud1) * inv_s2
        ut0, ut1 = (us0 + ud20) * inv_s2, (us0 - ud20) * inv_s2
        ut2, ut3 = (us1 + ud21) * inv_s2, (us1 - ud21) * inv_s2
        uq0, uq1 = (ut0 + ud30) * inv_s2, (ut0 - ud30) * inv_s2
        uq2, uq3 = (ut1 + ud31) * inv_s2, (ut1 - ud31) * inv_s2
        uq4, uq5 = (ut2 + ud32) * inv_s2, (ut2 - ud32) * inv_s2
        uq6, uq7 = (ut3 + ud33) * inv_s2, (ut3 - ud33) * inv_s2

        ux0, ux1 = (uq0 + ud40) * inv_s2, (uq0 - ud40) * inv_s2
        ux2, ux3 = (uq1 + ud41) * inv_s2, (uq1 - ud41) * inv_s2
        ux4, ux5 = (uq2 + ud42) * inv_s2, (uq2 - ud42) * inv_s2
        ux6, ux7 = (uq3 + ud43) * inv_s2, (uq3 - ud43) * inv_s2
        ux8, ux9 = (uq4 + ud44) * inv_s2, (uq4 - ud44) * inv_s2
        ux10, ux11 = (uq5 + ud45) * inv_s2, (uq5 - ud45) * inv_s2
        ux12, ux13 = (uq6 + ud46) * inv_s2, (uq6 - ud46) * inv_s2
        ux14, ux15 = (uq7 + ud47) * inv_s2, (uq7 - ud47) * inv_s2

        # IDWT4(dy)
        ya0, yd1 = _haar_ld(dy_ptr, base, o0, mg, d_cut), _haar_ld(dy_ptr, base, o1, mg, d_cut)
        yd20, yd21 = _haar_ld(dy_ptr, base, o20, mg, d_cut), _haar_ld(dy_ptr, base, o21, mg, d_cut)
        yd30, yd31, yd32, yd33 = _haar_ld(dy_ptr, base, o30, mg, d_cut), _haar_ld(dy_ptr, base, o31, mg, d_cut), _haar_ld(dy_ptr, base, o32, mg, d_cut), _haar_ld(dy_ptr, base, o33, mg, d_cut)
        yd40, yd41, yd42, yd43 = _haar_ld(dy_ptr, base, o40, mg, d_cut), _haar_ld(dy_ptr, base, o41, mg, d_cut), _haar_ld(dy_ptr, base, o42, mg, d_cut), _haar_ld(dy_ptr, base, o43, mg, d_cut)
        yd44, yd45, yd46, yd47 = _haar_ld(dy_ptr, base, o44, mg, d_cut), _haar_ld(dy_ptr, base, o45, mg, d_cut), _haar_ld(dy_ptr, base, o46, mg, d_cut), _haar_ld(dy_ptr, base, o47, mg, d_cut)

        ys0, ys1 = (ya0 + yd1) * inv_s2, (ya0 - yd1) * inv_s2
        yt0, yt1 = (ys0 + yd20) * inv_s2, (ys0 - yd20) * inv_s2
        yt2, yt3 = (ys1 + yd21) * inv_s2, (ys1 - yd21) * inv_s2
        yq0, yq1 = (yt0 + yd30) * inv_s2, (yt0 - yd30) * inv_s2
        yq2, yq3 = (yt1 + yd31) * inv_s2, (yt1 - yd31) * inv_s2
        yq4, yq5 = (yt2 + yd32) * inv_s2, (yt2 - yd32) * inv_s2
        yq6, yq7 = (yt3 + yd33) * inv_s2, (yt3 - yd33) * inv_s2

        dy0, dy1 = (yq0 + yd40) * inv_s2, (yq0 - yd40) * inv_s2
        dy2, dy3 = (yq1 + yd41) * inv_s2, (yq1 - yd41) * inv_s2
        dy4, dy5 = (yq2 + yd42) * inv_s2, (yq2 - yd42) * inv_s2
        dy6, dy7 = (yq3 + yd43) * inv_s2, (yq3 - yd43) * inv_s2
        dy8, dy9 = (yq4 + yd44) * inv_s2, (yq4 - yd44) * inv_s2
        dy10, dy11 = (yq5 + yd45) * inv_s2, (yq5 - yd45) * inv_s2
        dy12, dy13 = (yq6 + yd46) * inv_s2, (yq6 - yd46) * inv_s2
        dy14, dy15 = (yq7 + yd47) * inv_s2, (yq7 - yd47) * inv_s2

        sig0, sig1 = tl.sigmoid(gx0), tl.sigmoid(gx1)
        sig2, sig3 = tl.sigmoid(gx2), tl.sigmoid(gx3)
        sig4, sig5 = tl.sigmoid(gx4), tl.sigmoid(gx5)
        sig6, sig7 = tl.sigmoid(gx6), tl.sigmoid(gx7)
        sig8, sig9 = tl.sigmoid(gx8), tl.sigmoid(gx9)
        sig10, sig11 = tl.sigmoid(gx10), tl.sigmoid(gx11)
        sig12, sig13 = tl.sigmoid(gx12), tl.sigmoid(gx13)
        sig14, sig15 = tl.sigmoid(gx14), tl.sigmoid(gx15)

        du0, du1 = dy0 * gx0 * sig0, dy1 * gx1 * sig1
        du2, du3 = dy2 * gx2 * sig2, dy3 * gx3 * sig3
        du4, du5 = dy4 * gx4 * sig4, dy5 * gx5 * sig5
        du6, du7 = dy6 * gx6 * sig6, dy7 * gx7 * sig7
        du8, du9 = dy8 * gx8 * sig8, dy9 * gx9 * sig9
        du10, du11 = dy10 * gx10 * sig10, dy11 * gx11 * sig11
        du12, du13 = dy12 * gx12 * sig12, dy13 * gx13 * sig13
        du14, du15 = dy14 * gx14 * sig14, dy15 * gx15 * sig15

        dg0 = dy0 * (sig0 * (1.0 + gx0 * (1.0 - sig0))) * ux0
        dg1 = dy1 * (sig1 * (1.0 + gx1 * (1.0 - sig1))) * ux1
        dg2 = dy2 * (sig2 * (1.0 + gx2 * (1.0 - sig2))) * ux2
        dg3 = dy3 * (sig3 * (1.0 + gx3 * (1.0 - sig3))) * ux3
        dg4 = dy4 * (sig4 * (1.0 + gx4 * (1.0 - sig4))) * ux4
        dg5 = dy5 * (sig5 * (1.0 + gx5 * (1.0 - sig5))) * ux5
        dg6 = dy6 * (sig6 * (1.0 + gx6 * (1.0 - sig6))) * ux6
        dg7 = dy7 * (sig7 * (1.0 + gx7 * (1.0 - sig7))) * ux7
        dg8 = dy8 * (sig8 * (1.0 + gx8 * (1.0 - sig8))) * ux8
        dg9 = dy9 * (sig9 * (1.0 + gx9 * (1.0 - sig9))) * ux9
        dg10 = dy10 * (sig10 * (1.0 + gx10 * (1.0 - sig10))) * ux10
        dg11 = dy11 * (sig11 * (1.0 + gx11 * (1.0 - sig11))) * ux11
        dg12 = dy12 * (sig12 * (1.0 + gx12 * (1.0 - sig12))) * ux12
        dg13 = dy13 * (sig13 * (1.0 + gx13 * (1.0 - sig13))) * ux13
        dg14 = dy14 * (sig14 * (1.0 + gx14 * (1.0 - sig14))) * ux14
        dg15 = dy15 * (sig15 * (1.0 + gx15 * (1.0 - sig15))) * ux15

        # DWT4(dg)
        gp0, dgd40 = (dg0 + dg1) * inv_s2, (dg0 - dg1) * inv_s2
        gp1, dgd41 = (dg2 + dg3) * inv_s2, (dg2 - dg3) * inv_s2
        gp2, dgd42 = (dg4 + dg5) * inv_s2, (dg4 - dg5) * inv_s2
        gp3, dgd43 = (dg6 + dg7) * inv_s2, (dg6 - dg7) * inv_s2
        gp4, dgd44 = (dg8 + dg9) * inv_s2, (dg8 - dg9) * inv_s2
        gp5, dgd45 = (dg10 + dg11) * inv_s2, (dg10 - dg11) * inv_s2
        gp6, dgd46 = (dg12 + dg13) * inv_s2, (dg12 - dg13) * inv_s2
        gp7, dgd47 = (dg14 + dg15) * inv_s2, (dg14 - dg15) * inv_s2
        gr0, dgd30 = (gp0 + gp1) * inv_s2, (gp0 - gp1) * inv_s2
        gr1, dgd31 = (gp2 + gp3) * inv_s2, (gp2 - gp3) * inv_s2
        gr2, dgd32 = (gp4 + gp5) * inv_s2, (gp4 - gp5) * inv_s2
        gr3, dgd33 = (gp6 + gp7) * inv_s2, (gp6 - gp7) * inv_s2
        gq0, dgd20 = (gr0 + gr1) * inv_s2, (gr0 - gr1) * inv_s2
        gq1, dgd21 = (gr2 + gr3) * inv_s2, (gr2 - gr3) * inv_s2
        dga0, dgd1 = (gq0 + gq1) * inv_s2, (gq0 - gq1) * inv_s2

        _haar_st(dg_ptr, base, o0, dga0, mg, d_cut)
        _haar_st(dg_ptr, base, o1, dgd1, mg, d_cut)
        _haar_st(dg_ptr, base, o20, dgd20, mg, d_cut)
        _haar_st(dg_ptr, base, o21, dgd21, mg, d_cut)
        _haar_st(dg_ptr, base, o30, dgd30, mg, d_cut)
        _haar_st(dg_ptr, base, o31, dgd31, mg, d_cut)
        _haar_st(dg_ptr, base, o32, dgd32, mg, d_cut)
        _haar_st(dg_ptr, base, o33, dgd33, mg, d_cut)
        _haar_st(dg_ptr, base, o40, dgd40, mg, d_cut)
        _haar_st(dg_ptr, base, o41, dgd41, mg, d_cut)
        _haar_st(dg_ptr, base, o42, dgd42, mg, d_cut)
        _haar_st(dg_ptr, base, o43, dgd43, mg, d_cut)
        _haar_st(dg_ptr, base, o44, dgd44, mg, d_cut)
        _haar_st(dg_ptr, base, o45, dgd45, mg, d_cut)
        _haar_st(dg_ptr, base, o46, dgd46, mg, d_cut)
        _haar_st(dg_ptr, base, o47, dgd47, mg, d_cut)

        # DWT4(du)
        up0, dud40 = (du0 + du1) * inv_s2, (du0 - du1) * inv_s2
        up1, dud41 = (du2 + du3) * inv_s2, (du2 - du3) * inv_s2
        up2, dud42 = (du4 + du5) * inv_s2, (du4 - du5) * inv_s2
        up3, dud43 = (du6 + du7) * inv_s2, (du6 - du7) * inv_s2
        up4, dud44 = (du8 + du9) * inv_s2, (du8 - du9) * inv_s2
        up5, dud45 = (du10 + du11) * inv_s2, (du10 - du11) * inv_s2
        up6, dud46 = (du12 + du13) * inv_s2, (du12 - du13) * inv_s2
        up7, dud47 = (du14 + du15) * inv_s2, (du14 - du15) * inv_s2
        ur0, dud30 = (up0 + up1) * inv_s2, (up0 - up1) * inv_s2
        ur1, dud31 = (up2 + up3) * inv_s2, (up2 - up3) * inv_s2
        ur2, dud32 = (up4 + up5) * inv_s2, (up4 - up5) * inv_s2
        ur3, dud33 = (up6 + up7) * inv_s2, (up6 - up7) * inv_s2
        uq0, dud20 = (ur0 + ur1) * inv_s2, (ur0 - ur1) * inv_s2
        uq1, dud21 = (ur2 + ur3) * inv_s2, (ur2 - ur3) * inv_s2
        dua0, dud1 = (uq0 + uq1) * inv_s2, (uq0 - uq1) * inv_s2

        _haar_st(du_ptr, base, o0, dua0, mg, d_cut)
        _haar_st(du_ptr, base, o1, dud1, mg, d_cut)
        _haar_st(du_ptr, base, o20, dud20, mg, d_cut)
        _haar_st(du_ptr, base, o21, dud21, mg, d_cut)
        _haar_st(du_ptr, base, o30, dud30, mg, d_cut)
        _haar_st(du_ptr, base, o31, dud31, mg, d_cut)
        _haar_st(du_ptr, base, o32, dud32, mg, d_cut)
        _haar_st(du_ptr, base, o33, dud33, mg, d_cut)
        _haar_st(du_ptr, base, o40, dud40, mg, d_cut)
        _haar_st(du_ptr, base, o41, dud41, mg, d_cut)
        _haar_st(du_ptr, base, o42, dud42, mg, d_cut)
        _haar_st(du_ptr, base, o43, dud43, mg, d_cut)
        _haar_st(du_ptr, base, o44, dud44, mg, d_cut)
        _haar_st(du_ptr, base, o45, dud45, mg, d_cut)
        _haar_st(du_ptr, base, o46, dud46, mg, d_cut)
        _haar_st(du_ptr, base, o47, dud47, mg, d_cut)

    class _TritonHaarWaveletGLU(torch.autograd.Function):
        @staticmethod
        def forward(ctx, g_hat: torch.Tensor, u_hat: torch.Tensor, d_full: int) -> torch.Tensor:
            orig_shape = g_hat.shape
            d_cut = orig_shape[-1]
            g_groups = d_full // 16
            g_c = g_hat.contiguous().view(-1, d_cut)
            u_c = u_hat.contiguous().view(-1, d_cut)
            num_rows = g_c.shape[0]
            y = torch.empty_like(g_c)

            block_g = min(64, triton.next_power_of_2(g_groups))
            grid = (num_rows, triton.cdiv(g_groups, block_g))

            if d_cut <= 4 * g_groups:
                mode = 4
                _triton_haar4_glu_fwd_kernel[grid](g_c, u_c, y, d_cut, g_groups, BLOCK_G=block_g)
            elif d_cut <= 8 * g_groups:
                mode = 8
                _triton_haar8_glu_fwd_kernel[grid](g_c, u_c, y, d_cut, g_groups, BLOCK_G=block_g)
            else:
                mode = 16
                _triton_haar16_glu_fwd_kernel[grid](g_c, u_c, y, d_cut, g_groups, BLOCK_G=block_g)

            ctx.save_for_backward(g_c, u_c)
            ctx.orig_shape = orig_shape
            ctx.d_cut = d_cut
            ctx.g_groups = g_groups
            ctx.mode = mode
            return y.view(*orig_shape)

        @staticmethod
        def backward(ctx, dy_hat: torch.Tensor):
            g_c, u_c = ctx.saved_tensors
            d_cut, g_groups, mode = ctx.d_cut, ctx.g_groups, ctx.mode
            dy_c = dy_hat.contiguous().view(-1, d_cut)
            num_rows = g_c.shape[0]

            dg = torch.empty_like(g_c)
            du = torch.empty_like(u_c)
            block_g = min(64, triton.next_power_of_2(g_groups))
            grid = (num_rows, triton.cdiv(g_groups, block_g))

            if mode == 4:
                _triton_haar4_glu_bwd_kernel[grid](g_c, u_c, dy_c, dg, du, d_cut, g_groups, BLOCK_G=block_g)
            elif mode == 8:
                _triton_haar8_glu_bwd_kernel[grid](g_c, u_c, dy_c, dg, du, d_cut, g_groups, BLOCK_G=block_g)
            else:
                _triton_haar16_glu_bwd_kernel[grid](g_c, u_c, dy_c, dg, du, d_cut, g_groups, BLOCK_G=block_g)

            return dg.view(*ctx.orig_shape), du.view(*ctx.orig_shape), None


# ==============================================================================
# 3. Public Auto-Dispatch Entry Points
# ==============================================================================


def haar_wavelet_glu(
    g_hat: torch.Tensor, u_hat: torch.Tensor, d_full: int, use_triton: bool = True
) -> torch.Tensor:
    if use_triton and _HAS_TRITON and g_hat.is_cuda:
        return _TritonHaarWaveletGLU.apply(g_hat, u_hat, d_full)
    return _pt_haar_wavelet_glu(g_hat, u_hat, d_full)


def gated_band_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    band_gain: torch.Tensor,
    eps: float = 1e-6,
    use_triton: bool = True,
) -> torch.Tensor:
    if use_triton and _HAS_TRITON and x.is_cuda:
        return _TritonGatedBandRMSNorm.apply(x, weight, band_gain, eps)
    return _pt_gated_band_rmsnorm(x, weight, band_gain, eps)


def causal_wavefront_conv2d(
    z: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    conv_state: Optional[torch.Tensor] = None,
    return_state: bool = False,
    use_triton: bool = True,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    if use_triton and _HAS_TRITON and z.is_cuda and conv_state is None and not return_state:
        return _TritonCausalWavefrontConv2d.apply(z, w1, b1, w2, b2)
    return _pt_causal_wavefront_conv2d(z, w1, b1, w2, b2, conv_state=conv_state, return_state=return_state)
