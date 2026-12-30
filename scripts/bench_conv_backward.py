"""Single-GPU ablation of the causal convolution backward pass, without training data."""

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modulator_llm import TRAIN_DEFAULTS, get_preset, ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=TRAIN_DEFAULTS, default="bilingual-185m")
    parser.add_argument("--micro_bs", type=int)
    parser.add_argument("--seq_len", type=int)
    parser.add_argument("--repeats", type=int, default=16)
    args = parser.parse_args()
    if not ops.has_triton_ops():
        parser.error("Select a CUDA runtime with Triton installed.")
    defaults = TRAIN_DEFAULTS[args.preset]
    cfg = get_preset(args.preset)
    batch = args.micro_bs if args.micro_bs is not None else defaults["micro_bs"]
    n = args.seq_len if args.seq_len is not None else defaults["seq_len"]
    d, c = cfg.d_full, cfg.conv_hidden_channels
    if min(batch, n, args.repeats) < 1:
        parser.error("Batch size, sequence length and repetitions must be positive.")

    free, total = torch.cuda.mem_get_info()
    print(f"{torch.cuda.get_device_name()} | free {free / 2**30:.2f}/{total / 2**30:.2f} GiB | "
          f"PyTorch {torch.__version__} | Triton {ops.triton.__version__} | CUDA {torch.version.cuda}")
    # Budget for input, upstream gradient, outputs and comparison temporaries.
    while batch > 1 and batch * n * d * 4 * 12 > free:
        batch //= 2
    print(f"FP32 B={batch} N={n} D={d} C={c} | {args.repeats} rounds | backward only")
    torch.manual_seed(314)
    z = torch.randn(batch, n, d, device="cuda")
    w1 = torch.randn(c, 3, 3, device="cuda") * 0.2
    b1 = torch.randn(c, device="cuda") * 0.2
    w2 = torch.randn(c, device="cuda") * 0.2
    dy = torch.randn_like(z)

    def run(atomic, tile):
        return ops._triton_causal_conv2d_backward(z, dy, w1, b1, w2, atomic=atomic, dz_t=tile)

    cases = [(True, 16), (False, 16), (True, 4), (False, 4)]
    for case in cases:
        run(*case)
    torch.cuda.synchronize()
    start = time.monotonic()
    while time.monotonic() - start < 1.0:
        for case in cases:
            run(*case)
        torch.cuda.synchronize()

    samples = {case: [] for case in cases}
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(args.repeats):
        for case in (cases if i % 2 == 0 else reversed(cases)):
            begin.record()
            run(*case)
            end.record()
            end.synchronize()
            samples[case].append(begin.elapsed_time(end))

    baseline = statistics.median(samples[cases[0]])
    print("Reduction    dz tile   Median ms    Time saved    Peak allocated delta")
    for case, times in samples.items():
        atomic, tile = case
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        run(*case)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - before
        ms = statistics.median(times)
        label = "atomic" if atomic else "two-stage"
        print(f"{label:<12} {tile:2}x32     {ms:8.3f}       {1 - ms / baseline:+7.2%}       {peak / 2**20:.2f} MiB")

    original, optimized = run(*cases[0]), run(*cases[-1])
    print("Two-stage 4x32 vs atomic 16x32")
    for name, ref, actual in zip(("dz", "dw1", "db1", "dw2", "db2"), original, optimized):
        diff = actual - ref
        rel = diff.norm() / ref.norm().clamp_min(1e-12)
        print(f"{name:4} max abs {diff.abs().max().item():.4e} | relative L2 {rel.item():.4e}")
        if not torch.isfinite(rel) or rel > 1e-3:
            raise AssertionError(f"{name} gradient mismatch")


if __name__ == "__main__":
    main()
