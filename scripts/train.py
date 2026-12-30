"""Unified two-stage Base pretraining engine for ModulatorLM and LlamaMatFormerLM.

Supports:
- Identical training recipe across `--arch modulator` and `--arch llama_matformer`
- Stage 1 (0..70%): Full-width pretraining (+ optional Sobolev prior for Modulator)
- Stage 2 (70..100%): Weight-shared self-distillation (1.0 -> 0.5 / 0.25 with chunked KL)
- O(1)-memory deterministic sharded memmap stream with 1-integer exact checkpoint resume
- Atomic checkpoint saving (safe against Google Colab disconnects)
- Multi-ratio (100%/50%/25%) & 2x length extrapolation validation + Modulator band/slope diagnostics
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Allow running directly via `python scripts/train.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from modulator_llm import ModulatorLM, TRAIN_DEFAULTS, build_model, get_preset
from modulator_llm.ops import has_triton_ops


class ShardedBlockStream:
    """Zero-RAM deterministic pseudo-random block stream over sharded uint16/uint32 memmaps.

    Uses a coprime affine bijection over total non-overlapping `(seq_len + 1)` blocks so every
    block is visited exactly once per epoch across all shards, with exact resume via a single
    integer `cursor`.
    """

    def __init__(self, data_dir: Path, seq_len: int, seed: int = 42, start_cursor: int = 0) -> None:
        with open(data_dir / "meta.json", "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.data_dir = data_dir
        self.seq_len = seq_len
        self.dtype = np.uint16 if self.meta["dtype"] == "uint16" else np.uint32
        self.shards: List[np.memmap] = []
        self.cum_blocks: List[int] = [0]

        for entry in self.meta["train_shards"]:
            path = data_dir / entry["file"]
            mm = np.memmap(str(path), dtype=self.dtype, mode="r")
            n_blocks = max(0, (len(mm) - 1) // seq_len)
            if n_blocks > 0:
                self.shards.append(mm)
                self.cum_blocks.append(self.cum_blocks[-1] + n_blocks)

        self.total_blocks = self.cum_blocks[-1]
        if self.total_blocks <= 0:
            raise ValueError(f"No valid training blocks of length {seq_len}+1 found in {data_dir}.")

        # Coprime stride for exact full-cycle permutation
        stride = max(1, int(self.total_blocks * 0.61803398875)) | 1
        while math.gcd(stride, self.total_blocks) != 1:
            stride += 2
        self.stride = stride
        self.offset = (seed * 2654435761) % self.total_blocks
        self.cursor = int(start_cursor)

    def _locate_block(self, block_id: int) -> Tuple[int, int]:
        # Binary search over shard boundaries
        lo, hi = 0, len(self.shards) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if self.cum_blocks[mid] <= block_id < self.cum_blocks[mid + 1]:
                return mid, block_id - self.cum_blocks[mid]
            if block_id < self.cum_blocks[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        raise IndexError(f"block_id {block_id} out of range [0, {self.total_blocks})")

    def next_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((batch_size, self.seq_len), dtype=np.int64)

        for b in range(batch_size):
            epoch = self.cursor // self.total_blocks
            pos_in_epoch = self.cursor % self.total_blocks
            # Slightly vary offset each epoch so multi-epoch order differs
            epoch_off = (self.offset + epoch * 1000003) % self.total_blocks
            block_id = (pos_in_epoch * self.stride + epoch_off) % self.total_blocks
            shard_i, local_b = self._locate_block(block_id)
            start = local_b * self.seq_len
            chunk = self.shards[shard_i][start : start + self.seq_len + 1]
            xs[b] = chunk[:-1]
            ys[b] = chunk[1:]
            self.cursor += 1

        x_t = torch.from_numpy(xs)
        y_t = torch.from_numpy(ys)
        if device.type == "cuda":
            x_t = x_t.pin_memory().to(device, non_blocking=True)
            y_t = y_t.pin_memory().to(device, non_blocking=True)
        else:
            x_t = x_t.to(device)
            y_t = y_t.to(device)
        return x_t, y_t


def chunked_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Memory-safe token-chunked KL(sg(teacher) || student) scaled by T^2."""
    s_flat = student_logits.reshape(-1, student_logits.size(-1))
    t_flat = teacher_logits.detach().reshape(-1, teacher_logits.size(-1))
    n_toks = s_flat.size(0)
    inv_t = 1.0 / temperature
    total_kl = s_flat.new_zeros((), dtype=torch.float32)

    for start in range(0, n_toks, chunk_size):
        end = min(start + chunk_size, n_toks)
        s_logp = F.log_softmax(s_flat[start:end].float() * inv_t, dim=-1)
        t_prob = F.softmax(t_flat[start:end].float() * inv_t, dim=-1)
        total_kl = total_kl + F.kl_div(s_logp, t_prob, reduction="sum")

    return (total_kl / n_toks) * (temperature * temperature)


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    optim_name: str,
    device: torch.device,
) -> torch.optim.Optimizer:
    decay_params = []
    no_decay_params = []
    no_decay_keywords = ("norm", "bias", "conv", "slopes", "gain", "embed")

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(kw in name.lower() for kw in no_decay_keywords):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    if optim_name == "adamw_8bit":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)

    use_fused = device.type == "cuda"
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)


def get_lr(step: int, max_steps: int, warmup_steps: int, peak_lr: float, min_lr: float) -> float:
    if step <= warmup_steps:
        return peak_lr * (step / max(1, warmup_steps))
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


@torch.no_grad()
def evaluate_validation(
    model: torch.nn.Module,
    data_dir: Path,
    meta: Dict[str, Any],
    seq_len: int,
    extrap_seq_len: int,
    eval_batches: int,
    micro_bs: int,
    ratios: List[float],
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    """Evaluate 1x (all ratios) and 2x extrapolation (1.0 & 0.5) PPL across val splits."""
    model.eval()
    np_dtype = np.uint16 if meta["dtype"] == "uint16" else np.uint32
    results: Dict[str, float] = {}

    def eval_file(bin_path: Path, cur_seq_len: int, cur_bs: int, ratio: float) -> Optional[float]:
        mm = np.memmap(str(bin_path), dtype=np_dtype, mode="r")
        max_blocks = (len(mm) - 1) // cur_seq_len
        if max_blocks < 1:
            return None
        n_batches = min(eval_batches, max(1, max_blocks // cur_bs))
        total_loss = 0.0
        total_toks = 0

        for b_idx in range(n_batches):
            actual_bs = min(cur_bs, max_blocks - b_idx * cur_bs)
            if actual_bs <= 0:
                break
            xs = np.empty((actual_bs, cur_seq_len), dtype=np.int64)
            ys = np.empty((actual_bs, cur_seq_len), dtype=np.int64)
            for i in range(actual_bs):
                blk = b_idx * cur_bs + i
                start = blk * cur_seq_len
                chunk = mm[start : start + cur_seq_len + 1]
                xs[i] = chunk[:-1]
                ys[i] = chunk[1:]
            x_t = torch.from_numpy(xs).to(device)
            y_t = torch.from_numpy(ys).to(device)

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(x_t, keep_ratio=ratio)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y_t.reshape(-1), reduction="sum")

            total_loss += float(loss.item())
            total_toks += actual_bs * cur_seq_len

        if total_toks == 0:
            return None
        avg_loss = total_loss / total_toks
        return math.exp(min(avg_loss, 20.0))

    for bucket_name, fname in meta.get("val_files", {}).items():
        path = data_dir / fname
        if not path.exists():
            continue
        # 1x sequence length across all elastic ratios
        for r in ratios:
            ppl = eval_file(path, seq_len, micro_bs, r)
            if ppl is not None:
                results[f"{bucket_name}_len{seq_len}_r{int(round(r*100))}"] = round(ppl, 4)

        # 2x extrapolation on 100% and 50%
        if extrap_seq_len > seq_len:
            extrap_bs = max(1, micro_bs // 2)
            for r in [1.0, 0.5]:
                if r in ratios:
                    ppl = eval_file(path, extrap_seq_len, extrap_bs, r)
                    if ppl is not None:
                        results[f"{bucket_name}_len{extrap_seq_len}_r{int(round(r*100))}"] = round(ppl, 4)

    model.train()
    return results


def save_checkpoint(
    out_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    data_cursor: int,
    cfg_dict: Dict[str, Any],
    args_dict: Dict[str, Any],
    tag: str = "latest",
    *,
    rng_sub: Optional[np.random.Generator] = None,
) -> Path:
    """Atomically write checkpoint so Colab disconnects never leave a corrupt file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    payload = {
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "data_cursor": data_cursor,
        "model_config": cfg_dict,
        "train_args": args_dict,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy_rng_state": np.random.get_state(),
    }
    if rng_sub is not None:
        # default_rng has its own state, independent of np.random.get_state().
        payload["sub_ratio_rng_state"] = rng_sub.bit_generator.state
    target = out_dir / f"{tag}.pt"
    tmp = out_dir / f"{tag}.pt.tmp"
    torch.save(payload, str(tmp))
    if tag == "latest" and target.exists():
        backup = out_dir / "prev_latest.pt"
        os.replace(str(target), str(backup))
    os.replace(str(tmp), str(target))
    return target


def load_checkpoint(
    ckpt_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    rng_sub: Optional[np.random.Generator] = None,
) -> Tuple[int, int]:
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state = ckpt["model"]
    # Strip torch.compile prefix if present
    cleaned = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw_model.load_state_dict(cleaned)
    optimizer.load_state_dict(ckpt["optimizer"])

    if ckpt.get("torch_rng_state") is not None:
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
    if torch.cuda.is_available() and ckpt.get("cuda_rng_state") is not None:
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng_state"]])
        except Exception:
            pass
    if ckpt.get("numpy_rng_state") is not None:
        np.random.set_state(ckpt["numpy_rng_state"])
    if rng_sub is not None:
        if "sub_ratio_rng_state" in ckpt:
            rng_sub.bit_generator.state = ckpt["sub_ratio_rng_state"]
        else:
            print("[Resume] Legacy checkpoint lacks student width RNG state. Sampling restarts from the seed.")

    return int(ckpt["step"]), int(ckpt["data_cursor"])


def run_training(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp_dtype = torch.bfloat16 if (args.dtype == "bfloat16" and device.type == "cuda") else torch.float32

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    defaults = TRAIN_DEFAULTS[args.preset]
    seq_len = args.seq_len or defaults["seq_len"]
    micro_bs = args.micro_bs or defaults["micro_bs"]
    grad_accum = args.grad_accum or defaults["grad_accum"]
    peak_lr = args.peak_lr or defaults["peak_lr"]
    min_lr = peak_lr * args.min_lr_ratio

    tokens_per_step = seq_len * micro_bs * grad_accum
    if args.max_steps is not None:
        max_steps = args.max_steps
    else:
        max_steps = max(1, defaults["target_tokens"] // tokens_per_step)

    warmup_steps = max(1, int(max_steps * args.warmup_ratio))
    stage1_steps = int(max_steps * args.stage1_ratio)
    extrap_seq_len = args.extrap_seq_len or (seq_len * 2)

    cfg = get_preset(
        args.preset,
        arch=args.arch,
        vocab_size=meta["vocab_size"],
        max_seq_len=max(extrap_seq_len, seq_len),
        use_triton_ops=not args.no_triton,
        use_flex_attention=not args.no_flex,
        gradient_checkpointing=args.grad_ckpt,
    )

    model = build_model(cfg).to(device)
    if args.compile and device.type == "cuda":
        model = torch.compile(model)

    optimizer = build_optimizer(model, lr=peak_lr, weight_decay=args.weight_decay, optim_name=args.optim, device=device)

    start_step = 0
    start_cursor = 0
    rng_sub = np.random.default_rng(args.seed)
    if args.resume != "none":
        resume_path: Optional[Path] = None
        if args.resume == "auto":
            cand = out_dir / "latest.pt"
            if cand.exists():
                resume_path = cand
        else:
            resume_path = Path(args.resume)

        if resume_path is not None and resume_path.exists():
            start_step, start_cursor = load_checkpoint(resume_path, model, optimizer, device, rng_sub=rng_sub)
            print(f"[Resume] Loaded {resume_path} -> step={start_step}, data_cursor={start_cursor}")

    stream = ShardedBlockStream(data_dir=data_dir, seq_len=seq_len, seed=args.seed, start_cursor=start_cursor)

    def save_step(step: int, tag: str) -> Path:
        return save_checkpoint(
            out_dir, model, optimizer, step, stream.cursor, cfg.to_dict(), vars(args), tag=tag, rng_sub=rng_sub
        )

    sub_ratios = [float(r) for r in args.sub_ratios]
    sub_probs = np.array([float(p) for p in args.sub_probs], dtype=np.float64)
    sub_probs /= sub_probs.sum()
    eval_ratios = sorted(set([1.0] + sub_ratios), reverse=True)

    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    params_info = {f"r{int(round(r*100))}": raw_model.active_params(r) for r in eval_ratios}

    print(
        f"[Train] arch={cfg.arch} | preset={args.preset} | device={device} | triton={has_triton_ops() and cfg.use_triton_ops}\n"
        f"        active_params={params_info} | max_steps={max_steps} (stage1={stage1_steps}) | "
        f"tok/step={tokens_per_step:,} | total_toks={max_steps * tokens_per_step:,}"
    )

    metrics_path = out_dir / "metrics.jsonl"

    model.train()
    t0 = time.perf_counter()
    tokens_since_log = 0

    for step in range(start_step + 1, max_steps + 1):
        lr = get_lr(step, max_steps, warmup_steps, peak_lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        is_stage2 = step > stage1_steps
        optimizer.zero_grad(set_to_none=True)

        log_loss_total = 0.0
        log_loss_full = 0.0
        log_loss_sub_ce = 0.0
        log_loss_kl = 0.0
        log_sob = 0.0
        cur_sub_ratio = 1.0

        for _ in range(grad_accum):
            x, y = stream.next_batch(micro_bs, device)
            tokens_since_log += micro_bs * seq_len

            if not is_stage2:
                want_sob = (cfg.arch == "modulator") and (args.sobolev_weight > 0.0)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    if want_sob:
                        logits, sob = model(x, keep_ratio=1.0, return_sobolev=True)
                    else:
                        logits = model(x, keep_ratio=1.0, return_sobolev=False)
                        sob = logits.new_zeros(())
                    ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
                    loss = ce + args.sobolev_weight * sob

                (loss / grad_accum).backward()
                log_loss_total += float(loss.item()) / grad_accum
                log_loss_full += float(ce.item()) / grad_accum
                log_sob += float(sob.item()) / grad_accum
            else:
                # Stage 2: Full-spectrum teacher pass + truncated student self-distillation
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits_full = model(x, keep_ratio=1.0)
                    loss_full = F.cross_entropy(logits_full.float().reshape(-1, logits_full.size(-1)), y.reshape(-1))

                # Save teacher logits detached, free teacher graph immediately to keep peak VRAM low!
                teacher_logits = logits_full.detach()
                ((args.teacher_weight * loss_full) / grad_accum).backward()
                del logits_full

                cur_sub_ratio = float(rng_sub.choice(sub_ratios, p=sub_probs))
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits_sub = model(x, keep_ratio=cur_sub_ratio)
                    loss_sub_ce = F.cross_entropy(logits_sub.float().reshape(-1, logits_sub.size(-1)), y.reshape(-1))
                    loss_kl = chunked_kl_loss(
                        logits_sub,
                        teacher_logits,
                        temperature=args.kd_temp,
                        chunk_size=args.kd_chunk_size,
                    )
                    loss_student = (1.0 - args.teacher_weight) * (0.5 * loss_sub_ce + 0.5 * loss_kl)

                (loss_student / grad_accum).backward()
                del teacher_logits, logits_sub

                log_loss_full += float(loss_full.item()) / grad_accum
                log_loss_sub_ce += float(loss_sub_ce.item()) / grad_accum
                log_loss_kl += float(loss_kl.item()) / grad_accum
                log_loss_total += float(args.teacher_weight * loss_full.item() + loss_student.item()) / grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        optimizer.step()

        # Logging
        if step % args.log_interval == 0 or step == 1 or step == max_steps:
            dt = max(1e-6, time.perf_counter() - t0)
            tok_s = tokens_since_log / dt
            peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
            rec: Dict[str, Any] = {
                "type": "train",
                "step": step,
                "stage": 2 if is_stage2 else 1,
                "lr": lr,
                "loss_total": round(log_loss_total, 5),
                "loss_full_ce": round(log_loss_full, 5),
                "loss_sub_ce": round(log_loss_sub_ce, 5),
                "loss_kl": round(log_loss_kl, 5),
                "sobolev": round(log_sob, 6),
                "sub_ratio": cur_sub_ratio,
                "grad_norm": round(grad_norm, 4),
                "tok_per_s": round(tok_s, 1),
                "peak_vram_gb": round(peak_gb, 2),
                "tokens_seen": step * tokens_per_step,
            }
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"step {step:6d}/{max_steps} [S{rec['stage']}] | loss={log_loss_total:.4f} "
                f"(full={log_loss_full:.4f}, sub={log_loss_sub_ce:.4f}, kl={log_loss_kl:.4f}) | "
                f"gnorm={grad_norm:.2f} | lr={lr:.2e} | {tok_s:,.0f} tok/s | vram={peak_gb:.1f}GB"
            )
            t0 = time.perf_counter()
            tokens_since_log = 0

        # Periodic evaluation + Modulator diagnostics
        if (args.eval_interval > 0 and step % args.eval_interval == 0) or step == stage1_steps or step == max_steps:
            val_metrics = evaluate_validation(
                model=model,
                data_dir=data_dir,
                meta=meta,
                seq_len=seq_len,
                extrap_seq_len=extrap_seq_len,
                eval_batches=args.eval_batches,
                micro_bs=micro_bs,
                ratios=eval_ratios,
                device=device,
                amp_dtype=amp_dtype,
            )
            eval_rec = {"type": "eval", "step": step, "stage": 2 if is_stage2 else 1, "metrics": val_metrics}
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(eval_rec) + "\n")
            print(f"  [Eval step {step}] {val_metrics}")

            if isinstance(raw_model, ModulatorLM):
                saved_cursor = stream.cursor
                sample_x, _ = stream.next_batch(min(4, micro_bs), device)
                stream.cursor = saved_cursor
                diag = raw_model.collect_diagnostics(sample_x)
                with open(out_dir / f"diagnostics_step_{step:06d}.json", "w", encoding="utf-8") as f:
                    json.dump({"step": step, **diag}, f)
                model.train()

        # Milestone & rolling checkpoints
        if step == stage1_steps:
            save_step(step, "stage1_end")
        if (args.save_interval > 0 and step % args.save_interval == 0) or step == max_steps:
            save_step(step, "latest")

    final_path = save_step(max_steps, "final")
    print(f"[Train] Completed! Final checkpoint saved at {final_path}")
    return final_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train ModulatorLM or LlamaMatFormerLM Base model")
    parser.add_argument("--arch", type=str, choices=["modulator", "llama_matformer"], default="modulator")
    parser.add_argument("--preset", type=str, choices=list(TRAIN_DEFAULTS.keys()), default="bilingual-185m")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--resume", type=str, default="auto", help="'auto', 'none', or explicit .pt path")
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--seq_len", type=int, default=None)
    parser.add_argument("--extrap_seq_len", type=int, default=None)
    parser.add_argument("--micro_bs", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--peak_lr", type=float, default=None)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--stage1_ratio", type=float, default=0.70)
    parser.add_argument("--sobolev_weight", type=float, default=1e-4)
    parser.add_argument("--sub_ratios", type=float, nargs="+", default=[0.5, 0.25])
    parser.add_argument("--sub_probs", type=float, nargs="+", default=[0.55, 0.45])
    parser.add_argument("--teacher_weight", type=float, default=0.65)
    parser.add_argument("--kd_temp", type=float, default=2.0)
    parser.add_argument("--kd_chunk_size", type=int, default=1024)
    parser.add_argument("--optim", type=str, choices=["adamw", "adamw_8bit"], default="adamw")
    parser.add_argument("--dtype", type=str, choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--grad_ckpt", action="store_true")
    parser.add_argument("--no_triton", action="store_true")
    parser.add_argument("--no_flex", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--eval_batches", type=int, default=16)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
