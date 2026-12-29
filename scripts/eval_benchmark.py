"""Side-by-side benchmark suite for ModulatorLM vs LlamaMatFormerLM.

Evaluates:
1. Active parameters across elastic ratios (e.g. 1.0, 0.5, 0.25)
2. 1x and 2x length-extrapolation PPL across val_zh / val_en / val_math
3. Prefill & Cached Decode throughput and peak VRAM
4. Public LLM benchmarks via lm-evaluation-harness (hellaswag, piqa, winogrande,
   arc_easy, arc_challenge, lambada_openai, ceval-valid, cmmlu)
5. Bilingual sample generations across elastic ratios

Exports `benchmark_results.json` and a side-by-side `benchmark_report.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from modulator_llm import ModelConfig, build_model
from modulator_llm.lm_eval_wrapper import ElasticLMHarnessWrapper

DEFAULT_PROMPTS = [
    "在物理学中，波是传递能量的扰动，而多分辨率小波变换可以",
    "人工智能语言模型的核心原理是通过预测下一个词元来学习",
    "In physics, a wave is a disturbance that transfers energy through",
    "Theorem: Let f(x) be a continuous function on [a, b]. Then",
]

FIVE_SHOT_TASKS = {"ceval-valid", "cmmlu", "mmlu"}


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, ModelConfig]:
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = build_model(cfg).to(device)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    model.eval()
    return model, cfg


@torch.no_grad()
def eval_val_ppl(
    model: torch.nn.Module,
    data_dir: Path,
    seq_len: int,
    extrap_seq_len: int,
    ratios: List[float],
    max_batches: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, Dict[str, float]]:
    with open(data_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    np_dtype = np.uint16 if meta["dtype"] == "uint16" else np.uint32
    out: Dict[str, Dict[str, float]] = {}

    def run_bin(path: Path, cur_len: int, cur_bs: int, ratio: float) -> Optional[float]:
        mm = np.memmap(str(path), dtype=np_dtype, mode="r")
        max_blocks = (len(mm) - 1) // cur_len
        if max_blocks < 1:
            return None
        n_batches = min(max_batches, max(1, max_blocks // cur_bs))
        total_loss = 0.0
        total_toks = 0
        for b_idx in range(n_batches):
            bs = min(cur_bs, max_blocks - b_idx * cur_bs)
            if bs <= 0:
                break
            xs = np.empty((bs, cur_len), dtype=np.int64)
            ys = np.empty((bs, cur_len), dtype=np.int64)
            for i in range(bs):
                st = (b_idx * cur_bs + i) * cur_len
                chunk = mm[st : st + cur_len + 1]
                xs[i] = chunk[:-1]
                ys[i] = chunk[1:]
            x_t = torch.from_numpy(xs).to(device)
            y_t = torch.from_numpy(ys).to(device)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(x_t, keep_ratio=ratio)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y_t.reshape(-1), reduction="sum")
            total_loss += float(loss.item())
            total_toks += bs * cur_len
        if total_toks == 0:
            return None
        return round(math.exp(min(total_loss / total_toks, 20.0)), 4)

    for r in ratios:
        r_key = f"r{int(round(r * 100))}"
        out[r_key] = {}
        for bucket, fname in meta.get("val_files", {}).items():
            p = data_dir / fname
            if not p.exists():
                continue
            ppl_1x = run_bin(p, seq_len, batch_size, r)
            if ppl_1x is not None:
                out[r_key][f"{bucket}_1x({seq_len})"] = ppl_1x
            if extrap_seq_len > seq_len:
                ppl_2x = run_bin(p, extrap_seq_len, max(1, batch_size // 2), r)
                if ppl_2x is not None:
                    out[r_key][f"{bucket}_2x({extrap_seq_len})"] = ppl_2x
    return out


@torch.no_grad()
def benchmark_throughput(
    model: torch.nn.Module,
    vocab_size: int,
    ratios: List[float],
    prefill_len: int,
    decode_steps: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, Dict[str, float]]:
    results: Dict[str, Dict[str, float]] = {}
    prompt = torch.randint(0, vocab_size, (1, prefill_len), device=device)

    for r in ratios:
        r_key = f"r{int(round(r * 100))}"
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        # Warmup
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            _ = model(prompt, keep_ratio=r, use_cache=True)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            _, caches = model(prompt, keep_ratio=r, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        prefill_dt = max(1e-6, time.perf_counter() - t0)

        tok = torch.randint(0, vocab_size, (1, 1), device=device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        cur_caches = caches
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            for _ in range(decode_steps):
                logits, cur_caches = model(tok, keep_ratio=r, past_key_values=cur_caches, use_cache=True)
                tok = logits[:, -1:, :].argmax(dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        decode_dt = max(1e-6, time.perf_counter() - t1)

        peak_mb = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
        results[r_key] = {
            "prefill_tok_per_s": round(prefill_len / prefill_dt, 1),
            "decode_tok_per_s": round(decode_steps / decode_dt, 1),
            "peak_vram_mb": round(peak_mb, 1),
        }
    return results


def _extract_primary_metric(task_res: Dict[str, Any]) -> Optional[float]:
    for key in ("acc_norm,none", "acc,none", "exact_match,none", "perplexity,none", "acc_norm", "acc"):
        if key in task_res and isinstance(task_res[key], (int, float)):
            return round(float(task_res[key]) * (100.0 if "acc" in key or "exact" in key else 1.0), 2)
    return None


def run_public_lm_eval(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    tasks: List[str],
    ratios: List[float],
    device: torch.device,
    batch_size: int,
    max_length: int,
    limit: Optional[int],
    amp_dtype: torch.dtype,
) -> Dict[str, Dict[str, float]]:
    import lm_eval

    zero_shot = [t for t in tasks if t not in FIVE_SHOT_TASKS]
    five_shot = [t for t in tasks if t in FIVE_SHOT_TASKS]
    all_scores: Dict[str, Dict[str, float]] = {}

    for r in ratios:
        r_key = f"r{int(round(r * 100))}"
        all_scores[r_key] = {}
        wrapper = ElasticLMHarnessWrapper(
            model=model,
            tokenizer=tokenizer,
            device=str(device),
            batch_size=batch_size,
            max_length=max_length,
            keep_ratio=r,
            dtype=amp_dtype,
        )
        for shot_n, task_group in ((0, zero_shot), (5, five_shot)):
            if not task_group:
                continue
            eval_out = lm_eval.simple_evaluate(
                model=wrapper,
                tasks=task_group,
                num_fewshot=shot_n,
                limit=limit,
                log_samples=False,
            )
            for t_name in task_group:
                t_res = eval_out.get("results", {}).get(t_name, {})
                score = _extract_primary_metric(t_res)
                if score is not None:
                    all_scores[r_key][f"{t_name} ({shot_n}s)"] = score
    return all_scores


@torch.no_grad()
def generate_samples(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    prompts: List[str],
    ratios: List[float],
    max_new_tokens: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, Dict[str, str]]:
    eos_id = tokenizer.token_to_id("<|eos|>")
    samples: Dict[str, Dict[str, str]] = {}
    for prompt in prompts:
        samples[prompt] = {}
        ids = tokenizer.encode(prompt).ids
        if not ids:
            ids = [eos_id if eos_id is not None else 0]
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        for r in ratios:
            r_key = f"r{int(round(r * 100))}"
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                gen = model.generate(
                    inp,
                    max_new_tokens=max_new_tokens,
                    keep_ratio=r,
                    temperature=0.7,
                    top_k=40,
                    repetition_penalty=1.1,
                    eos_token_id=eos_id,
                    use_cache=True,
                )
            samples[prompt][r_key] = tokenizer.decode(gen[0].tolist())
    return samples


def format_markdown_report(results: Dict[str, Any], ratios: List[float]) -> str:
    lines = ["# Modulator vs Llama+MatFormer Benchmark Report\n"]
    models = list(results["models"].keys())

    # 1. Active Params
    lines.append("## 1. Active Parameters\n")
    header = "| Model | " + " | ".join(f"r={int(round(r*100))}%" for r in ratios) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in ratios) + " |"
    lines.extend([header, sep])
    for name in models:
        ap = results["models"][name]["active_params"]
        row = f"| `{name}` | " + " | ".join(f"{ap[f'r{int(round(r*100))}']:,}" for r in ratios) + " |"
        lines.append(row)
    lines.append("")

    # 2. Validation PPL (1x & 2x Extrapolation)
    lines.append("## 2. Validation Perplexity (1x & 2x Length Extrapolation)\n")
    first_ppl = results["models"][models[0]].get("val_ppl", {})
    if first_ppl:
        metric_keys = list(next(iter(first_ppl.values())).keys())
        lines.append("| Model | Ratio | " + " | ".join(metric_keys) + " |")
        lines.append("| :--- | :---: | " + " | ".join("---:" for _ in metric_keys) + " |")
        for name in models:
            vp = results["models"][name].get("val_ppl", {})
            for r in ratios:
                rk = f"r{int(round(r*100))}"
                vals = [str(vp.get(rk, {}).get(mk, "—")) for mk in metric_keys]
                lines.append(f"| `{name}` | {int(round(r*100))}% | " + " | ".join(vals) + " |")
        lines.append("")

    # 3. Throughput
    lines.append("## 3. Inference Throughput (Prefill & Cached Decode)\n")
    lines.append("| Model | Ratio | Prefill (tok/s) | Decode (tok/s) | Peak VRAM (MB) |")
    lines.append("| :--- | :---: | ---: | ---: | ---: |")
    for name in models:
        tp = results["models"][name].get("throughput", {})
        for r in ratios:
            rk = f"r{int(round(r*100))}"
            t = tp.get(rk, {})
            lines.append(
                f"| `{name}` | {int(round(r*100))}% | {t.get('prefill_tok_per_s', '—')} | "
                f"{t.get('decode_tok_per_s', '—')} | {t.get('peak_vram_mb', '—')} |"
            )
    lines.append("")

    # 4. Public lm-eval benchmarks
    has_lmeval = any(results["models"][m].get("lm_eval") for m in models)
    if has_lmeval:
        lines.append("## 4. Public Benchmarks (`lm-evaluation-harness`)\n")
        sample_lmeval = next(results["models"][m]["lm_eval"] for m in models if results["models"][m].get("lm_eval"))
        bench_keys = list(next(iter(sample_lmeval.values())).keys())
        lines.append("| Model | Ratio | " + " | ".join(bench_keys) + " |")
        lines.append("| :--- | :---: | " + " | ".join("---:" for _ in bench_keys) + " |")
        for name in models:
            le = results["models"][name].get("lm_eval", {})
            for r in ratios:
                rk = f"r{int(round(r*100))}"
                vals = [str(le.get(rk, {}).get(bk, "—")) for bk in bench_keys]
                lines.append(f"| `{name}` | {int(round(r*100))}% | " + " | ".join(vals) + " |")
        lines.append("")

    # 5. Generation Samples
    lines.append("## 5. Bilingual Generation Samples\n")
    for name in models:
        lines.append(f"### `{name}`\n")
        gens = results["models"][name].get("generations", {})
        for prompt, by_r in gens.items():
            lines.append(f"- **Prompt**: `{prompt}`")
            for rk, text in by_r.items():
                clean_txt = text.replace("\n", " ")[:240]
                lines.append(f"  - `{rk}`: {clean_txt}")
        lines.append("")

    return "\n".join(lines)


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp_dtype = torch.bfloat16 if (args.dtype == "bfloat16" and device.type == "cuda") else torch.float32

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    ratios = [float(r) for r in args.ratios]

    ckpts: Dict[str, Path] = {}
    if args.modulator_ckpt:
        ckpts["modulator"] = Path(args.modulator_ckpt)
    if args.baseline_ckpt:
        ckpts["llama_matformer"] = Path(args.baseline_ckpt)
    if not ckpts:
        raise ValueError("Provide at least one of --modulator_ckpt or --baseline_ckpt.")

    results: Dict[str, Any] = {"ratios": ratios, "device": str(device), "models": {}}

    for label, path in ckpts.items():
        print(f"[Benchmark] Loading {label} from {path} ...")
        model, cfg = load_model_from_ckpt(path, device)
        entry: Dict[str, Any] = {
            "arch": cfg.arch,
            "preset": cfg.preset_name,
            "checkpoint": str(path),
            "active_params": {f"r{int(round(r * 100))}": model.active_params(r) for r in ratios},
        }

        if args.data_dir:
            entry["val_ppl"] = eval_val_ppl(
                model=model,
                data_dir=Path(args.data_dir),
                seq_len=args.seq_len,
                extrap_seq_len=args.extrap_seq_len,
                ratios=ratios,
                max_batches=args.eval_batches,
                batch_size=args.eval_batch_size,
                device=device,
                amp_dtype=amp_dtype,
            )

        entry["throughput"] = benchmark_throughput(
            model=model,
            vocab_size=cfg.vocab_size,
            ratios=ratios,
            prefill_len=min(args.prefill_len, cfg.max_seq_len),
            decode_steps=args.decode_steps,
            device=device,
            amp_dtype=amp_dtype,
        )

        if args.run_lm_eval:
            entry["lm_eval"] = run_public_lm_eval(
                model=model,
                tokenizer=tokenizer,
                tasks=args.lm_eval_tasks,
                ratios=ratios,
                device=device,
                batch_size=args.lm_eval_batch_size,
                max_length=args.seq_len,
                limit=args.lm_eval_limit,
                amp_dtype=amp_dtype,
            )

        entry["generations"] = generate_samples(
            model=model,
            tokenizer=tokenizer,
            prompts=args.prompts or DEFAULT_PROMPTS,
            ratios=ratios,
            max_new_tokens=args.max_new_tokens,
            device=device,
            amp_dtype=amp_dtype,
        )
        results["models"][label] = entry

    with open(out_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    report_md = format_markdown_report(results, ratios)
    report_path = out_dir / "benchmark_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"[Benchmark] Saved report to {report_path}")
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark Modulator vs Llama+MatFormer")
    parser.add_argument("--modulator_ckpt", type=str, default=None)
    parser.add_argument("--baseline_ckpt", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--ratios", type=float, nargs="+", default=[1.0, 0.5, 0.25])
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--extrap_seq_len", type=int, default=2048)
    parser.add_argument("--eval_batches", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--prefill_len", type=int, default=512)
    parser.add_argument("--decode_steps", type=int, default=64)
    parser.add_argument("--max_new_tokens", type=int, default=48)
    parser.add_argument("--run_lm_eval", action="store_true")
    parser.add_argument(
        "--lm_eval_tasks",
        type=str,
        nargs="+",
        default=["hellaswag", "piqa", "winogrande", "arc_easy", "arc_challenge", "lambada_openai", "ceval-valid", "cmmlu"],
    )
    parser.add_argument("--lm_eval_batch_size", type=int, default=16)
    parser.add_argument("--lm_eval_limit", type=int, default=None, help="Cap samples per task for quick test runs")
    parser.add_argument("--prompts", type=str, nargs="*", default=None)
    parser.add_argument("--dtype", type=str, choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
