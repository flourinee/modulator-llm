"""Streaming bilingual (Chinese + English + Math) tokenizer trainer and uint16 memmap shard builder.

Default 6-source non-gated HuggingFace streaming mix:
  - 25% openbmb/Ultra-FineWeb           (split='zh', column='content')
  - 20% HuggingFaceFW/fineweb-2         (config='cmn_Hani', split='train', column='text')
  - 20% openbmb/Ultra-FineWeb           (split='en', column='content')
  - 15% HuggingFaceFW/fineweb-edu       (config='sample-10BT', split='train', column='text')
  - 12% HuggingFaceTB/smollm-corpus     (config='cosmopedia-v2', split='train', column='text')
  -  8% HuggingFaceTB/finemath          (config='finemath-4plus', split='train', column='text')

Also supports `--build_synthetic` for instant offline smoke-testing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from tqdm import tqdm

SPECIAL_TOKENS = ["<|eos|>", "<|bos|>", "<|pad|>", "<|unk|>"]

DEFAULT_BILINGUAL_MIX: List[Dict[str, Any]] = [
    {
        "name": "ultra_fineweb_zh",
        "repo": "openbmb/Ultra-FineWeb",
        "config": None,
        "split": "zh",
        "column": "content",
        "weight": 0.25,
        "val_bucket": "val_zh",
    },
    {
        "name": "fineweb2_zh",
        "repo": "HuggingFaceFW/fineweb-2",
        "config": "cmn_Hani",
        "split": "train",
        "column": "text",
        "weight": 0.20,
        "val_bucket": "val_zh",
    },
    {
        "name": "ultra_fineweb_en",
        "repo": "openbmb/Ultra-FineWeb",
        "config": None,
        "split": "en",
        "column": "content",
        "weight": 0.20,
        "val_bucket": "val_en",
    },
    {
        "name": "fineweb_edu_en",
        "repo": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "column": "text",
        "weight": 0.15,
        "val_bucket": "val_en",
    },
    {
        "name": "cosmopedia_v2",
        "repo": "HuggingFaceTB/smollm-corpus",
        "config": "cosmopedia-v2",
        "split": "train",
        "column": "text",
        "weight": 0.12,
        "val_bucket": "val_en",
    },
    {
        "name": "finemath_4plus",
        "repo": "HuggingFaceTB/finemath",
        "config": "finemath-4plus",
        "split": "train",
        "column": "text",
        "weight": 0.08,
        "val_bucket": "val_math",
    },
]


def load_mix_config(path: Optional[str]) -> List[Dict[str, Any]]:
    if not path:
        return DEFAULT_BILINGUAL_MIX
    with open(path, "r", encoding="utf-8") as f:
        mix = json.load(f)
    total_w = sum(item["weight"] for item in mix)
    if total_w <= 0:
        raise ValueError("Mix weights must sum to a positive value.")
    for item in mix:
        item["weight"] = float(item["weight"]) / total_w
    return mix


def _open_hf_stream(spec: Dict[str, Any], hf_token: Optional[str] = None) -> Iterator[str]:
    from datasets import load_dataset

    kwargs: Dict[str, Any] = {"split": spec["split"], "streaming": True}
    if hf_token:
        kwargs["token"] = hf_token
    if spec.get("config"):
        ds = load_dataset(spec["repo"], spec["config"], **kwargs)
    else:
        ds = load_dataset(spec["repo"], **kwargs)

    col = spec["column"]
    it = iter(ds)
    consecutive_errors = 0
    while True:
        try:
            row = next(it)
            consecutive_errors = 0
        except StopIteration:
            break
        except Exception as exc:
            consecutive_errors += 1
            print(f"[Stream Warn] {spec['name']} error ({consecutive_errors}/5): {exc}", file=sys.stderr)
            if consecutive_errors >= 5:
                print(f"[Stream Drop] Skipping unstable source {spec['name']}", file=sys.stderr)
                break
            time.sleep(min(10, 2 ** consecutive_errors))
            continue
        text = row.get(col)
        if isinstance(text, str) and len(text) >= 16:
            yield text


def train_bilingual_tokenizer(
    mix: List[Dict[str, Any]],
    out_path: Path,
    vocab_size: int = 49152,
    sample_mb: float = 150.0,
    hf_token: Optional[str] = None,
    seed: int = 42,
) -> Tokenizer:
    """Stream balanced bilingual samples and train a ByteLevel BPE tokenizer."""
    target_bytes = int(sample_mb * 1024 * 1024)
    rng = np.random.default_rng(seed)
    weights = np.array([m["weight"] for m in mix], dtype=np.float64)
    weights /= weights.sum()

    streams = [_open_hf_stream(spec, hf_token=hf_token) for spec in mix]
    active = list(range(len(mix)))

    def text_iterator() -> Iterator[str]:
        collected_bytes = 0
        pbar = tqdm(total=target_bytes, unit="B", unit_scale=True, desc="Sampling tokenizer corpus")
        while collected_bytes < target_bytes and active:
            probs = weights[active]
            probs = probs / probs.sum()
            idx = int(rng.choice(active, p=probs))
            try:
                text = next(streams[idx])
            except StopIteration:
                active.remove(idx)
                continue
            b_len = len(text.encode("utf-8"))
            collected_bytes += b_len
            pbar.update(b_len)
            yield text
        pbar.close()

    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(text_iterator(), trainer=trainer)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))

    # Print quick compression diagnostics
    zh_sample = "多分辨率小波变换能够将连续语义波函数分解为由粗到细的正交频带，实现零重训弹性推理。"
    en_sample = "Multi-resolution Haar wavelets decompose continuous token wavefunctions from coarse semantics to fine detail."
    zh_ids = tok.encode(zh_sample).ids
    en_ids = tok.encode(en_sample).ids
    print(f"[Tokenizer] Saved to {out_path} (vocab={tok.get_vocab_size()})")
    print(f"  ZH sample: {len(zh_sample)} chars -> {len(zh_ids)} tokens ({len(zh_sample)/max(1,len(zh_ids)):.2f} chars/tok)")
    print(f"  EN sample: {len(en_sample)} chars -> {len(en_ids)} tokens ({len(en_sample)/max(1,len(en_ids)):.2f} chars/tok)")
    return tok


def _flush_shard(buf: List[int], path: Path, np_dtype: np.dtype) -> int:
    arr = np.asarray(buf, dtype=np_dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(str(path))
    return int(arr.size)


def build_memmap_shards(
    mix: List[Dict[str, Any]],
    tokenizer_path: Path,
    out_dir: Path,
    target_train_tokens: int = 100_000_000,
    val_tokens_per_bucket: int = 2_000_000,
    shard_tokens: int = 100_000_000,
    encode_batch_size: int = 256,
    hf_token: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stream bilingual sources, carve disjoint val buckets first, then write sharded train memmaps."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tok.get_vocab_size()
    eos_id = tok.token_to_id("<|eos|>")
    bos_id = tok.token_to_id("<|bos|>")
    if eos_id is None:
        eos_id = 0
    if bos_id is None:
        bos_id = eos_id

    np_dtype = np.uint16 if vocab_size <= 65536 else np.uint32
    dtype_name = "uint16" if np_dtype is np.uint16 else "uint32"

    out_dir.mkdir(parents=True, exist_ok=True)
    streams = [_open_hf_stream(spec, hf_token=hf_token) for spec in mix]

    # 1. Carve strictly held-out validation buckets from the head of each stream
    buckets: Dict[str, List[int]] = {}
    for spec in mix:
        buckets.setdefault(spec["val_bucket"], [])

    val_files: Dict[str, str] = {}
    val_counts: Dict[str, int] = {}

    for bucket_name in sorted(buckets.keys()):
        bucket_indices = [i for i, m in enumerate(mix) if m["val_bucket"] == bucket_name]
        b_weights = np.array([mix[i]["weight"] for i in bucket_indices], dtype=np.float64)
        b_weights /= b_weights.sum()
        rng = np.random.default_rng(seed + hash(bucket_name) % 10000)

        tok_buf: List[int] = []
        pbar = tqdm(total=val_tokens_per_bucket, unit="tok", unit_scale=True, desc=f"Val [{bucket_name}]")
        active = list(range(len(bucket_indices)))

        while len(tok_buf) < val_tokens_per_bucket and active:
            probs = b_weights[active]
            probs /= probs.sum()
            local_i = int(rng.choice(active, p=probs))
            src_i = bucket_indices[local_i]

            batch_texts: List[str] = []
            for _ in range(min(64, encode_batch_size)):
                try:
                    batch_texts.append(next(streams[src_i]))
                except StopIteration:
                    active.remove(local_i)
                    break

            if not batch_texts:
                continue
            encs = tok.encode_batch(batch_texts)
            added = 0
            for enc in encs:
                ids = enc.ids
                if ids:
                    tok_buf.extend(ids)
                    tok_buf.append(eos_id)
                    added += len(ids) + 1
            pbar.update(added)

        pbar.close()
        val_slice = tok_buf[:val_tokens_per_bucket]
        val_path = out_dir / f"{bucket_name}.bin"
        n_written = _flush_shard(val_slice, val_path, np_dtype)
        val_files[bucket_name] = val_path.name
        val_counts[bucket_name] = n_written

    # 2. Stream remaining documents into training shards
    rng = np.random.default_rng(seed + 1337)
    weights = np.array([m["weight"] for m in mix], dtype=np.float64)
    weights /= weights.sum()
    active = list(range(len(mix)))

    train_shards: List[Dict[str, Any]] = []
    shard_buf: List[int] = []
    total_written = 0
    shard_idx = 0

    pbar = tqdm(total=target_train_tokens, unit="tok", unit_scale=True, desc="Train shards")
    while total_written + len(shard_buf) < target_train_tokens and active:
        probs = weights[active]
        probs = probs / probs.sum()
        # Sample a mini-batch of sources for fast Rust batch tokenization
        chosen = rng.choice(active, size=encode_batch_size, p=probs)
        batch_texts: List[str] = []
        exhausted = set()
        for src_i in chosen:
            si = int(src_i)
            if si in exhausted:
                continue
            try:
                batch_texts.append(next(streams[si]))
            except StopIteration:
                exhausted.add(si)
        for si in exhausted:
            if si in active:
                active.remove(si)

        if not batch_texts:
            continue

        encs = tok.encode_batch(batch_texts)
        added = 0
        for enc in encs:
            ids = enc.ids
            if ids:
                shard_buf.extend(ids)
                shard_buf.append(eos_id)
                added += len(ids) + 1
        pbar.update(added)

        while len(shard_buf) >= shard_tokens and total_written < target_train_tokens:
            take = min(shard_tokens, target_train_tokens - total_written)
            shard_name = f"train_{shard_idx:04d}.bin"
            n_w = _flush_shard(shard_buf[:take], out_dir / shard_name, np_dtype)
            train_shards.append({"file": shard_name, "tokens": n_w})
            total_written += n_w
            shard_buf = shard_buf[take:]
            shard_idx += 1

    pbar.close()

    if shard_buf and total_written < target_train_tokens:
        take = min(len(shard_buf), target_train_tokens - total_written)
        shard_name = f"train_{shard_idx:04d}.bin"
        n_w = _flush_shard(shard_buf[:take], out_dir / shard_name, np_dtype)
        train_shards.append({"file": shard_name, "tokens": n_w})
        total_written += n_w

    meta = {
        "dtype": dtype_name,
        "vocab_size": vocab_size,
        "eos_token_id": eos_id,
        "bos_token_id": bos_id,
        "tokenizer_path": str(tokenizer_path.name),
        "total_train_tokens": total_written,
        "train_shards": train_shards,
        "val_files": val_files,
        "val_counts": val_counts,
        "mix": mix,
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[Data] Done! Train tokens: {total_written:,} across {len(train_shards)} shard(s). Val: {val_counts}")
    return meta


def build_synthetic_dataset(
    out_dir: Path,
    vocab_size: int = 512,
    train_tokens: int = 120_000,
    val_tokens: int = 16_384,
    seed: int = 42,
) -> Dict[str, Any]:
    """Create a fast offline synthetic dataset + tiny tokenizer for unit/smoke testing."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Train a tiny bilingual BPE tokenizer on synthetic repetitive text
    sample_corpus = [
        "多分辨率小波波场语言模型用于中英双语自回归建模。Hello world wavefield language model 1 + 2 = 3.",
        "在物理学中，波是传递能量的扰动。In physics, a wave is a disturbance that transfers energy across space.",
        "数学推理：设函数 f(x) = x^2 + 2x + 1，则其导数为 f'(x) = 2x + 2。",
    ] * 200

    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(sample_corpus, trainer=trainer)
    tok_path = out_dir / "tokenizer_synthetic.json"
    tok.save(str(tok_path))

    actual_vocab = tok.get_vocab_size()
    rng = np.random.default_rng(seed)

    # Create structured pattern tokens (Markov-like repeating motifs) so models can visibly lower loss
    motif_len = 16
    motifs = rng.integers(4, actual_vocab, size=(16, motif_len), dtype=np.uint16)

    def make_structured_stream(n_toks: int) -> np.ndarray:
        chunks = []
        cur = 0
        while cur < n_toks:
            m = motifs[int(rng.integers(0, len(motifs)))]
            chunks.append(m)
            cur += motif_len
        return np.concatenate(chunks)[:n_toks]

    half = train_tokens // 2
    make_structured_stream(half).tofile(str(out_dir / "train_0000.bin"))
    make_structured_stream(train_tokens - half).tofile(str(out_dir / "train_0001.bin"))

    val_files = {}
    val_counts = {}
    for bucket in ("val_zh", "val_en", "val_math"):
        arr = make_structured_stream(val_tokens)
        arr.tofile(str(out_dir / f"{bucket}.bin"))
        val_files[bucket] = f"{bucket}.bin"
        val_counts[bucket] = int(arr.size)

    meta = {
        "dtype": "uint16",
        "vocab_size": actual_vocab,
        "eos_token_id": int(tok.token_to_id("<|eos|>") or 0),
        "bos_token_id": int(tok.token_to_id("<|bos|>") or 1),
        "tokenizer_path": tok_path.name,
        "total_train_tokens": train_tokens,
        "train_shards": [
            {"file": "train_0000.bin", "tokens": half},
            {"file": "train_0001.bin", "tokens": train_tokens - half},
        ],
        "val_files": val_files,
        "val_counts": val_counts,
        "mix": [{"name": "synthetic", "weight": 1.0}],
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare bilingual streaming memmap data for Modulator LLM")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for tokenizer and shards")
    parser.add_argument("--mix_config", type=str, default=None, help="Optional JSON file overriding 6-source mix")
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Existing tokenizer JSON (skip training)")
    parser.add_argument("--train_tokenizer", action="store_true", help="Train 49k bilingual ByteLevel BPE tokenizer")
    parser.add_argument("--build_shards", action="store_true", help="Build sharded train/val memmap bins")
    parser.add_argument("--build_synthetic", action="store_true", help="Build offline synthetic dataset for smoke tests")
    parser.add_argument("--vocab_size", type=int, default=49152)
    parser.add_argument("--tokenizer_sample_mb", type=float, default=150.0)
    parser.add_argument("--target_tokens", type=int, default=100_000_000, help="Total training tokens to prepare")
    parser.add_argument("--val_tokens_per_bucket", type=int, default=2_000_000)
    parser.add_argument("--shard_tokens", type=int, default=100_000_000)
    parser.add_argument("--hf_token", type=str, default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    if args.build_synthetic:
        build_synthetic_dataset(
            out_dir=out_dir,
            vocab_size=args.vocab_size if args.vocab_size <= 2048 else 512,
            train_tokens=min(args.target_tokens, 200_000),
            seed=args.seed,
        )
        return

    mix = load_mix_config(args.mix_config)
    tok_path = Path(args.tokenizer_path) if args.tokenizer_path else (out_dir / f"tokenizer_bilingual_{args.vocab_size}.json")

    if args.train_tokenizer:
        train_bilingual_tokenizer(
            mix=mix,
            out_path=tok_path,
            vocab_size=args.vocab_size,
            sample_mb=args.tokenizer_sample_mb,
            hf_token=args.hf_token,
            seed=args.seed,
        )

    if args.build_shards:
        if not tok_path.exists():
            print(f"Tokenizer not found at {tok_path}. Pass --train_tokenizer or --tokenizer_path.", file=sys.stderr)
            sys.exit(1)
        build_memmap_shards(
            mix=mix,
            tokenizer_path=tok_path,
            out_dir=out_dir,
            target_train_tokens=args.target_tokens,
            val_tokens_per_bucket=args.val_tokens_per_bucket,
            shard_tokens=args.shard_tokens,
            hf_token=args.hf_token,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
