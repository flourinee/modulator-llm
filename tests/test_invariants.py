"""Comprehensive invariant, numerical parity, caching, and end-to-end training tests."""

from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import pytest
except ImportError:
    pytest = None  # type: ignore[assignment]
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from modulator_llm import ModelConfig, ModulatorLM, build_model, get_preset
from modulator_llm.lm_eval_wrapper import ElasticLMHarnessWrapper
from modulator_llm.model import CausalWavefrontConv2d, DispersiveBandAttention, GatedBandRMSNorm, GlobalRMSNorm
from modulator_llm.ops import (
    _pt_causal_wavefront_conv2d,
    _pt_gated_band_rmsnorm,
    _pt_haar_wavelet_glu,
    _pt_haar_wavelet_glu_full4,
    causal_wavefront_conv2d,
    gated_band_rmsnorm,
    haar_dwt_levels,
    haar_idwt_levels,
    haar_wavelet_glu,
    has_triton_ops,
)
from scripts.eval_benchmark import build_arg_parser as build_eval_parser
from scripts.eval_benchmark import run_benchmark
from scripts.prepare_data import build_synthetic_dataset
from scripts.train import build_arg_parser as build_train_parser
from scripts.train import run_training


def _mark_parametrize(*args, **kwargs):
    if pytest is not None:
        return pytest.mark.parametrize(*args, **kwargs)
    return lambda fn: fn


def _mark_skipif(cond, reason=""):
    if pytest is not None:
        return pytest.mark.skipif(cond, reason=reason)
    return lambda fn: fn


def test_haar_band_alignment_validation():
    for name in ("tiny-debug", "bilingual-185m", "bilingual-380m", "bilingual-755m"):
        cfg = get_preset(name, arch="modulator")
        assert cfg.d_full % 16 == 0
        assert (cfg.d_full // 16) % cfg.band_dim == 0

    # Original upstream 768 (12 x 64) has G=48 not divisible by band_dim=64
    raised = False
    try:
        ModelConfig(n_bands=12, band_dim=64, strict_haar_band_align=True)
    except ValueError as exc:
        raised = "Haar group size" in str(exc)
    assert raised, "Expected ValueError mentioning Haar group size"

    # Bypass flag allows legacy non-aligned experiments explicitly
    cfg_legacy = ModelConfig(n_bands=12, band_dim=64, strict_haar_band_align=False)
    assert cfg_legacy.d_full == 768


@_mark_parametrize("preset", ["bilingual-185m", "bilingual-380m", "bilingual-755m"])
def test_dual_architecture_parameter_parity(preset: str):
    """ModulatorLM and LlamaMatFormerLM must match active params within < 0.15% at all ratios."""
    cfg_m = get_preset(preset, arch="modulator")
    cfg_b = get_preset(preset, arch="llama_matformer")

    # Compute analytically without allocating 755M tensors in RAM
    for r in (1.0, 0.5, 0.25):
        d_cut = cfg_m.resolve_d_cut(r)
        h_cut = cfg_m.resolve_h_cut(r)
        emb = cfg_m.vocab_size * d_cut
        conv_p = cfg_m.conv_hidden_channels * 9 + cfg_m.conv_hidden_channels * 2 + 1
        mod_blk = conv_p + 2 * (d_cut + h_cut) + (4 * d_cut * d_cut + h_cut) + (
            3 * cfg_m.n_waves * d_cut * d_cut + (2 * cfg_m.n_waves + 1) * d_cut
        )
        mod_total = emb + cfg_m.n_layers * mod_blk + (d_cut + h_cut)

        base_blk = 2 * d_cut + 4 * d_cut * d_cut + 3 * cfg_b.n_waves * d_cut * d_cut
        base_total = emb + cfg_b.n_layers * base_blk + d_cut

        rel_diff = abs(mod_total - base_total) / base_total
        assert rel_diff < 0.0015, f"{preset} r={r}: mod={mod_total:,} vs base={base_total:,} (diff={rel_diff:.4%})"

    # Also cross-check actual instantiated tiny-debug active_params() matches sum(p.numel())
    tiny_m = build_model(get_preset("tiny-debug", arch="modulator"))
    tiny_b = build_model(get_preset("tiny-debug", arch="llama_matformer"))
    assert tiny_m.active_params(1.0) == sum(p.numel() for p in tiny_m.parameters())
    assert tiny_b.active_params(1.0) == sum(p.numel() for p in tiny_b.parameters())


def test_haar_orthogonality_and_adaptive_shortcut_parity():
    torch.manual_seed(0)
    d_full = 256
    g_groups = d_full // 16
    z = torch.randn(2, 5, d_full, dtype=torch.float32)

    # Exact orthogonal reconstruction
    recon = haar_dwt_levels(haar_idwt_levels(z, g_groups, 4), 4)
    assert torch.max(torch.abs(recon - z)).item() < 1e-5

    # Adaptive 2/3/4-level shortcut must match full 4-level zero-padded Haar in fwd AND bwd
    for d_cut in (64, 96, 128, 192, 256):
        g1 = torch.randn(2, 4, 3, d_cut, requires_grad=True)
        u1 = torch.randn(2, 4, 3, d_cut, requires_grad=True)
        g2 = g1.detach().clone().requires_grad_(True)
        u2 = u1.detach().clone().requires_grad_(True)

        y_fast = _pt_haar_wavelet_glu(g1, u1, d_full)
        y_full = _pt_haar_wavelet_glu_full4(g2, u2, d_full)
        assert torch.max(torch.abs(y_fast - y_full)).item() < 1e-5

        grad_out = torch.randn_like(y_fast)
        y_fast.backward(grad_out)
        y_full.backward(grad_out)
        assert torch.max(torch.abs(g1.grad - g2.grad)).item() < 1e-5
        assert torch.max(torch.abs(u1.grad - u2.grad)).item() < 1e-5


def test_prefix_truncation_equivariance():
    torch.manual_seed(1)
    B, N, n_bands, band_dim = 2, 16, 16, 16
    d_full = n_bands * band_dim
    z = torch.randn(B, N, d_full)

    conv = CausalWavefrontConv2d(hidden_channels=8, use_triton=False)
    # Give w2 non-zero weights so residual branch is active
    with torch.no_grad():
        conv.w2.normal_(std=0.2)
        conv.b1.normal_(std=0.1)
        conv.b2.normal_(std=0.1)

    y_full = conv(z)
    for d_cut in (64, 128, 192):
        y_cut = conv(z[:, :, :d_cut])
        assert torch.max(torch.abs(y_cut - y_full[:, :, :d_cut])).item() < 1e-6

    band_norm = GatedBandRMSNorm(n_bands, band_dim, use_triton=False)
    with torch.no_grad():
        band_norm.weight.uniform_(0.5, 1.5)
        band_norm.band_gain.uniform_(0.5, 1.5)
    bn_full = band_norm(z, d_full)
    for d_cut in (64, 128, 192):
        bn_cut = band_norm(z[:, :, :d_cut], d_cut)
        assert torch.max(torch.abs(bn_cut - bn_full[:, :, :d_cut])).item() < 1e-6

    # Confirm GlobalRMSNorm DOES exhibit drift under truncation (sanity contrast)
    glob_norm = GlobalRMSNorm(d_full)
    gn_full = glob_norm(z, d_full)
    gn_cut = glob_norm(z[:, :, :64], 64)
    assert torch.max(torch.abs(gn_cut - gn_full[:, :, :64])).item() > 1e-3


@_mark_parametrize("arch", ["modulator", "llama_matformer"])
@_mark_parametrize("keep_ratio", [1.0, 0.5, 0.25])
@_mark_parametrize("prefill_len", [1, 7])
def test_streaming_cache_equivalence(arch: str, keep_ratio: float, prefill_len: int):
    torch.manual_seed(7)
    cfg = get_preset("tiny-debug", arch=arch, use_triton_ops=False, use_flex_attention=False)
    model = build_model(cfg).eval()
    # Activate conv residual branch in Modulator for a rigorous conv-state test
    if isinstance(model, ModulatorLM):
        with torch.no_grad():
            for blk in model.blocks:
                blk.wave_conv2d.w2.normal_(std=0.2)

    total_len = prefill_len + 5
    x = torch.randint(0, cfg.vocab_size, (2, total_len))

    with torch.no_grad():
        full_logits = model(x, keep_ratio=keep_ratio, use_cache=False)

        # Prefill first `prefill_len` tokens, then decode 1 token at a time
        prefill_logits, caches = model(x[:, :prefill_len], keep_ratio=keep_ratio, use_cache=True)
        assert torch.max(torch.abs(prefill_logits - full_logits[:, :prefill_len, :])).item() < 1e-5

        step_logits = [prefill_logits]
        for t in range(prefill_len, total_len):
            cur_logits, caches = model(
                x[:, t : t + 1], keep_ratio=keep_ratio, past_key_values=caches, use_cache=True
            )
            step_logits.append(cur_logits)

        cat_logits = torch.cat(step_logits, dim=1)
        assert torch.max(torch.abs(cat_logits - full_logits)).item() < 1e-4

        # Verify greedy generation with cache vs without cache produces identical token IDs
        gen_cached = model.generate(
            x[:, :prefill_len], max_new_tokens=6, keep_ratio=keep_ratio, temperature=0.0, repetition_penalty=1.0, use_cache=True
        )
        gen_uncached = model.generate(
            x[:, :prefill_len], max_new_tokens=6, keep_ratio=keep_ratio, temperature=0.0, repetition_penalty=1.0, use_cache=False
        )
        assert torch.equal(gen_cached, gen_uncached)


@_mark_parametrize("arch", ["modulator", "llama_matformer"])
@_mark_parametrize("keep_ratio", [1.0, 0.5, 0.25])
def test_gradient_checkpointing_parity(arch: str, keep_ratio: float):
    """Recomputation must use the original layer, including at the student widths."""
    torch.manual_seed(412)
    cfg = get_preset("tiny-debug", arch=arch, use_triton_ops=False, use_flex_attention=False)
    model = build_model(cfg).train()
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    target = torch.randint(0, cfg.vocab_size, (2, 16))

    def backward(checkpointing: bool):
        cfg.gradient_checkpointing = checkpointing
        model.zero_grad(set_to_none=True)
        logits = model(x, keep_ratio=keep_ratio)
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten()).backward()
        return logits.detach(), {name: p.grad for name, p in model.named_parameters()}

    logits, grads = backward(False)
    recomputed, checkpoint_grads = backward(True)
    torch.testing.assert_close(recomputed, logits)
    torch.testing.assert_close(checkpoint_grads, grads)


@_mark_skipif(not has_triton_ops(), reason="Requires CUDA GPU with Triton installed")
def test_triton_and_flex_parity_on_cuda():
    torch.manual_seed(123)
    device = torch.device("cuda")

    # 1. Haar Wavelet GLU Triton vs PyTorch across 4-pt / 8-pt / 16-pt
    d_full = 256
    for d_cut in (64, 128, 256):
        g_t = torch.randn(2, 8, 3, d_cut, device=device, requires_grad=True)
        u_t = torch.randn(2, 8, 3, d_cut, device=device, requires_grad=True)
        g_p = g_t.detach().clone().requires_grad_(True)
        u_p = u_t.detach().clone().requires_grad_(True)

        y_t = haar_wavelet_glu(g_t, u_t, d_full, use_triton=True)
        y_p = _pt_haar_wavelet_glu(g_p, u_p, d_full)
        assert torch.max(torch.abs(y_t - y_p)).item() < 1e-4

        dy = torch.randn_like(y_t)
        y_t.backward(dy)
        y_p.backward(dy)
        assert torch.max(torch.abs(g_t.grad - g_p.grad)).item() < 1e-4
        assert torch.max(torch.abs(u_t.grad - u_p.grad)).item() < 1e-4

    # 2. GatedBandRMSNorm Triton vs PyTorch
    x_t = torch.randn(2, 16, 256, device=device, requires_grad=True)
    w_t = torch.randn(16, 16, device=device, requires_grad=True)
    gn_t = torch.randn(16, device=device, requires_grad=True)
    x_p = x_t.detach().clone().requires_grad_(True)
    w_p = w_t.detach().clone().requires_grad_(True)
    gn_p = gn_t.detach().clone().requires_grad_(True)

    y_t = gated_band_rmsnorm(x_t, w_t, gn_t, 1e-6, use_triton=True)
    y_p = _pt_gated_band_rmsnorm(x_p, w_p, gn_p, 1e-6)
    assert torch.max(torch.abs(y_t - y_p)).item() < 1e-4
    dy = torch.randn_like(y_t)
    y_t.backward(dy)
    y_p.backward(dy)
    assert torch.max(torch.abs(x_t.grad - x_p.grad)).item() < 1e-4
    assert torch.max(torch.abs(w_t.grad - w_p.grad)).item() < 1e-3
    assert torch.max(torch.abs(gn_t.grad - gn_p.grad)).item() < 1e-3

    # 3. CausalWavefrontConv2d Triton vs PyTorch
    z_t = torch.randn(2, 32, 128, device=device, requires_grad=True)
    w1_t = torch.randn(8, 3, 3, device=device, requires_grad=True)
    b1_t = torch.randn(8, device=device, requires_grad=True)
    w2_t = torch.randn(8, device=device, requires_grad=True)
    b2_t = torch.randn(1, device=device, requires_grad=True)

    z_p = z_t.detach().clone().requires_grad_(True)
    w1_p = w1_t.detach().clone().requires_grad_(True)
    b1_p = b1_t.detach().clone().requires_grad_(True)
    w2_p = w2_t.detach().clone().requires_grad_(True)
    b2_p = b2_t.detach().clone().requires_grad_(True)

    y_t = causal_wavefront_conv2d(z_t, w1_t, b1_t, w2_t, b2_t, use_triton=True)
    with torch.backends.cudnn.flags(allow_tf32=False):
        y_p = _pt_causal_wavefront_conv2d(z_p, w1_p, b1_p, w2_p, b2_p)
    assert torch.max(torch.abs(y_t - y_p)).item() < 1e-4
    dy = torch.randn_like(y_t)
    y_t.backward(dy)
    with torch.backends.cudnn.flags(allow_tf32=False):
        y_p.backward(dy)
    assert torch.max(torch.abs(z_t.grad - z_p.grad)).item() < 1e-3
    assert torch.max(torch.abs(w1_t.grad - w1_p.grad)).item() < 1e-2
    assert torch.max(torch.abs(b1_t.grad - b1_p.grad)).item() < 1e-2
    assert torch.max(torch.abs(w2_t.grad - w2_p.grad)).item() < 1e-2
    assert torch.max(torch.abs(b2_t.grad - b2_p.grad)).item() < 1e-2

    # 4. Require the actual FlexAttention path. Older GPUs lack native BF16.
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    cfg_flex = get_preset("tiny-debug", arch="modulator", use_flex_attention=True)
    attn_flex = DispersiveBandAttention(cfg_flex).to(device)
    attn_sdpa = DispersiveBandAttention(get_preset("tiny-debug", arch="modulator", use_flex_attention=False)).to(device)
    attn_sdpa.load_state_dict(attn_flex.state_dict())

    z_flex = torch.randn(1, 128, cfg_flex.d_full, device=device, dtype=dtype, requires_grad=True)
    z_sdpa = z_flex.detach().clone().requires_grad_(True)
    from modulator_llm.model import build_rope_cache

    cos, sin = build_rope_cache(128, cfg_flex.band_dim, device, z_flex.dtype)
    with torch.amp.autocast("cuda", dtype=dtype):
        with patch.object(attn_flex, "_sdpa_dispersive", side_effect=AssertionError("Unexpected SDPA fallback")):
            out_flex, _ = attn_flex(z_flex, cfg_flex.d_full, cos, sin)
        out_sdpa, _ = attn_sdpa(z_sdpa, cfg_flex.d_full, cos, sin)
    assert torch.max(torch.abs(out_flex.float() - out_sdpa.float())).item() < 2e-2

    dy_a = torch.randn_like(out_flex)
    out_flex.backward(dy_a)
    out_sdpa.backward(dy_a)
    assert attn_flex.raw_slopes.grad is not None and attn_sdpa.raw_slopes.grad is not None
    assert torch.max(torch.abs(z_flex.grad.float() - z_sdpa.grad.float())).item() < 5e-2

    with patch("modulator_llm.model._get_compiled_flex_attention", side_effect=RuntimeError("compile failed")):
        with warnings.catch_warnings(record=True) as caught, torch.amp.autocast("cuda", dtype=dtype):
            warnings.simplefilter("always")
            fallback, _ = attn_flex(z_flex, cfg_flex.d_full, cos, sin)
        assert any("compile failed" in str(w.message) and "SDPA" in str(w.message) for w in caught)
        torch.testing.assert_close(fallback, out_sdpa)


@_mark_skipif(not has_triton_ops(), reason="Requires CUDA GPU with Triton installed")
def test_conv_backward_partial_tiles():
    """Exercise both tile heights, a ragged feature axis and the production channel count."""
    torch.manual_seed(314)
    z = torch.randn(2, 67, 19, device="cuda").transpose(1, 2)
    dy = torch.randn_like(z)
    params = [torch.randn(*shape, device="cuda") * 0.2 for shape in [(16, 3, 3), (16,), (16,), (1,)]]
    inputs = [t.requires_grad_() for t in (z, *params)]
    ref_inputs = [t.detach().cpu().requires_grad_() for t in inputs]
    y = causal_wavefront_conv2d(*inputs, use_triton=True)
    ref_y = _pt_causal_wavefront_conv2d(*ref_inputs)
    torch.testing.assert_close(y.cpu(), ref_y, atol=1e-5, rtol=1e-5)
    grads = torch.autograd.grad(y, inputs, dy, retain_graph=True)
    repeated = torch.autograd.grad(y, inputs, dy)
    ref_grads = torch.autograd.grad(ref_y, ref_inputs, dy.cpu())
    torch.testing.assert_close(grads, repeated, atol=0, rtol=0)
    torch.testing.assert_close(tuple(g.cpu() for g in grads), ref_grads, atol=1e-4, rtol=1e-4)


def test_stage2_resume_matches_uninterrupted_training(tmp_path: Path):
    data_dir = tmp_path / "data"
    build_synthetic_dataset(data_dir, vocab_size=512, train_tokens=1024, val_tokens=64, seed=42)
    parser = build_train_parser()
    args = parser.parse_args([
        "--preset", "tiny-debug", "--cpu", "--data_dir", str(data_dir),
        "--out_dir", str(tmp_path / "continuous"), "--max_steps", "6", "--stage1_ratio", "0.5",
        "--seq_len", "16", "--micro_bs", "1", "--grad_accum", "2", "--eval_batches", "1",
        "--save_interval", "4",
    ])
    continuous = torch.load(run_training(args), map_location="cpu", weights_only=False)
    # The rolling backup is from step 4, after the first two student width draws.
    args.resume = str(Path(args.out_dir) / "prev_latest.pt")
    args.out_dir = str(tmp_path / "resumed")
    resumed = torch.load(run_training(args), map_location="cpu", weights_only=False)
    assert resumed["data_cursor"] == continuous["data_cursor"] == 12
    torch.testing.assert_close(resumed["model"], continuous["model"], rtol=0, atol=0)


def test_end_to_end_training_resume_and_eval_smoke(tmp_path: Path):
    """Full pipeline smoke test: synthetic data -> Stage1+2 train -> resume -> benchmark & lm-eval wrapper."""
    data_dir = tmp_path / "data"
    meta = build_synthetic_dataset(data_dir, vocab_size=512, train_tokens=60_000, val_tokens=4_096, seed=42)
    tok_path = data_dir / meta["tokenizer_path"]

    mod_dir = tmp_path / "mod_run"
    base_dir = tmp_path / "base_run"
    bench_dir = tmp_path / "bench"

    t_parser = build_train_parser()

    # 1. Train Modulator for 10 steps (5 Stage1 + 5 Stage2)
    args_m1 = t_parser.parse_args(
        [
            "--arch", "modulator",
            "--preset", "tiny-debug",
            "--data_dir", str(data_dir),
            "--out_dir", str(mod_dir),
            "--max_steps", "10",
            "--stage1_ratio", "0.5",
            "--seq_len", "32",
            "--extrap_seq_len", "64",
            "--micro_bs", "2",
            "--grad_accum", "1",
            "--log_interval", "5",
            "--eval_interval", "5",
            "--eval_batches", "2",
            "--save_interval", "5",
            "--cpu",
        ]
    )
    run_training(args_m1)
    assert (mod_dir / "latest.pt").exists()
    assert (mod_dir / "stage1_end.pt").exists()
    assert (mod_dir / "diagnostics_step_000010.json").exists()
    ckpt_m1 = torch.load(str(mod_dir / "latest.pt"), map_location="cpu", weights_only=False)
    assert ckpt_m1["step"] == 10 and ckpt_m1["data_cursor"] == 20  # exact: 10 steps * micro_bs 2 * grad_accum 1

    # 2. Resume Modulator from step 10 -> step 14
    args_m2 = t_parser.parse_args(
        [
            "--arch", "modulator",
            "--preset", "tiny-debug",
            "--data_dir", str(data_dir),
            "--out_dir", str(mod_dir),
            "--resume", "auto",
            "--max_steps", "14",
            "--stage1_ratio", "0.5",
            "--seq_len", "32",
            "--extrap_seq_len", "64",
            "--micro_bs", "2",
            "--grad_accum", "1",
            "--log_interval", "2",
            "--eval_interval", "14",
            "--eval_batches", "2",
            "--save_interval", "4",
            "--cpu",
        ]
    )
    mod_final = run_training(args_m2)
    assert mod_final.exists()

    # 3. Train Llama+MatFormer baseline for 10 steps
    args_b = t_parser.parse_args(
        [
            "--arch", "llama_matformer",
            "--preset", "tiny-debug",
            "--data_dir", str(data_dir),
            "--out_dir", str(base_dir),
            "--max_steps", "10",
            "--stage1_ratio", "0.5",
            "--seq_len", "32",
            "--extrap_seq_len", "64",
            "--micro_bs", "2",
            "--grad_accum", "1",
            "--log_interval", "5",
            "--eval_interval", "10",
            "--eval_batches", "2",
            "--save_interval", "10",
            "--cpu",
        ]
    )
    base_final = run_training(args_b)
    assert base_final.exists()

    # 4. Run side-by-side benchmark report (PPL + 2x extrap + throughput + bilingual generation)
    e_parser = build_eval_parser()
    e_args = e_parser.parse_args(
        [
            "--modulator_ckpt", str(mod_final),
            "--baseline_ckpt", str(base_final),
            "--tokenizer", str(tok_path),
            "--data_dir", str(data_dir),
            "--out_dir", str(bench_dir),
            "--ratios", "1.0", "0.5", "0.25",
            "--seq_len", "32",
            "--extrap_seq_len", "64",
            "--eval_batches", "2",
            "--eval_batch_size", "2",
            "--prefill_len", "16",
            "--decode_steps", "4",
            "--max_new_tokens", "8",
            "--cpu",
        ]
    )
    bench_res = run_benchmark(e_args)
    assert (bench_dir / "benchmark_report.md").exists()
    assert (bench_dir / "benchmark_results.json").exists()
    assert "modulator" in bench_res["models"] and "llama_matformer" in bench_res["models"]

    # 5. Verify ElasticLMHarnessWrapper loglikelihood / rolling / generate_until on mock requests
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    ckpt = torch.load(str(mod_final), map_location="cpu", weights_only=False)
    model = build_model(ModelConfig.from_dict(ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    wrapper = ElasticLMHarnessWrapper(model=model, tokenizer=tok, device="cpu", batch_size=2, max_length=64, keep_ratio=0.5)

    ll_res = wrapper.loglikelihood(
        [
            SimpleNamespace(args=("In physics, a wave", " is a disturbance")),
            SimpleNamespace(args=("多分辨率小波", "波场语言模型")),
        ]
    )
    assert len(ll_res) == 2
    assert all(isinstance(score, float) and isinstance(greedy, bool) for score, greedy in ll_res)

    roll_res = wrapper.loglikelihood_rolling([SimpleNamespace(args=("Hello world wavefield language model",))])
    assert len(roll_res) == 1 and isinstance(roll_res[0][0], float)

    gen_res = wrapper.generate_until(
        [SimpleNamespace(args=("In physics", {"until": ["\n"], "max_gen_toks": 6, "temperature": 0.0}))]
    )
    assert len(gen_res) == 1 and isinstance(gen_res[0], str)


if __name__ == "__main__":
    print("[1/6] test_haar_band_alignment_validation ...")
    test_haar_band_alignment_validation()
    print("[2/6] test_dual_architecture_parameter_parity ...")
    for p in ("bilingual-185m", "bilingual-380m", "bilingual-755m"):
        test_dual_architecture_parameter_parity(p)
    print("[3/6] test_haar_orthogonality_and_adaptive_shortcut_parity ...")
    test_haar_orthogonality_and_adaptive_shortcut_parity()
    print("[4/6] test_prefix_truncation_equivariance ...")
    test_prefix_truncation_equivariance()
    print("[5/6] test_streaming_cache_equivalence ...")
    for a in ("modulator", "llama_matformer"):
        for r in (1.0, 0.5, 0.25):
            test_gradient_checkpointing_parity(a, r)
            for pl in (1, 7):
                test_streaming_cache_equivalence(a, r, pl)
    if has_triton_ops():
        print("[5b/6] test_triton_and_flex_parity_on_cuda ...")
        test_triton_and_flex_parity_on_cuda()
        test_conv_backward_partial_tiles()
    else:
        print("[5b/6] test_triton_and_flex_parity_on_cuda SKIPPED (no CUDA+Triton)")
    print("[6/6] test_end_to_end_training_resume_and_eval_smoke ...")
    with tempfile.TemporaryDirectory() as td:
        test_end_to_end_training_resume_and_eval_smoke(Path(td))
    with tempfile.TemporaryDirectory() as td:
        test_stage2_resume_matches_uninterrupted_training(Path(td))
    print("ALL TESTS PASSED!")
