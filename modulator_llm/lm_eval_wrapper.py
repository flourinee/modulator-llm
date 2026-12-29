"""Custom lm-evaluation-harness adapter for ModulatorLM and LlamaMatFormerLM.

Allows running standard public LLM benchmarks (hellaswag, arc_easy, arc_challenge,
piqa, winogrande, lambada_openai, ceval-valid, cmmlu, etc.) across arbitrary elastic
widths (`keep_ratio` in {1.0, 0.5, 0.25}).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from tqdm import tqdm

try:
    from lm_eval.api.model import LM
except ImportError:
    class LM:  # type: ignore[no-redef]
        """Lightweight shim allowing module import even when lm-eval is not installed."""

        def __init__(self) -> None:
            pass


class ElasticLMHarnessWrapper(LM):
    """lm-evaluation-harness wrapper supporting elastic `keep_ratio` evaluation."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Tokenizer,
        device: str = "cuda",
        batch_size: int = 16,
        max_length: int = 1024,
        keep_ratio: float = 1.0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self._device = torch.device(device)
        self._batch_size = int(batch_size)
        self._max_length = int(max_length)
        self.keep_ratio = float(keep_ratio)
        self.dtype = dtype

        self.eos_token_id = self._resolve_special_id("<|eos|>", fallback=0)
        self.bos_token_id = self._resolve_special_id("<|bos|>", fallback=self.eos_token_id)
        self.model.eval()

    def _resolve_special_id(self, token: str, fallback: int) -> int:
        tid = self.tokenizer.token_to_id(token)
        return int(tid) if tid is not None else fallback

    @property
    def eot_token_id(self) -> int:
        return self.eos_token_id

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return 256

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self):
        return self._device

    def tok_encode(self, string: str) -> List[int]:
        return self.tokenizer.encode(string).ids

    def tok_decode(self, tokens: List[int]) -> str:
        return self.tokenizer.decode(tokens)

    def _autocast_ctx(self):
        if self._device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=self.dtype)
        return torch.amp.autocast("cpu", enabled=False)

    @torch.no_grad()
    def _score_batch(self, items: List[Tuple[List[int], int]]) -> List[Tuple[float, bool]]:
        """Score a batch of (input_ids, continuation_len) pairs."""
        max_len = max(len(ids) for ids, _ in items)
        B = len(items)
        pad_id = self.eos_token_id

        inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=self._device)
        for i, (ids, _) in enumerate(items):
            inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=self._device)

        with self._autocast_ctx():
            logits = self.model(inp, keep_ratio=self.keep_ratio)

        log_probs = F.log_softmax(logits.float(), dim=-1)
        results: List[Tuple[float, bool]] = []

        for i, (ids, cont_len) in enumerate(items):
            seq_len = len(ids)
            start = seq_len - cont_len
            # logits at position p-1 predict token at position p
            target_tokens = inp[i, start:seq_len]
            pred_slice = log_probs[i, start - 1 : seq_len - 1, :]
            tok_lps = pred_slice.gather(dim=-1, index=target_tokens.unsqueeze(-1)).squeeze(-1)
            greedy = pred_slice.argmax(dim=-1)
            is_greedy = bool((greedy == target_tokens).all().item())
            results.append((float(tok_lps.sum().item()), is_greedy))

        return results

    def loglikelihood(self, requests) -> List[Tuple[float, bool]]:
        encoded: List[Tuple[int, List[int], int]] = []
        for idx, req in enumerate(requests):
            context, continuation = req.args
            if context == "":
                ctx_ids = [self.bos_token_id]
                cont_ids = self.tok_encode(continuation)
            else:
                # Encode whole string together to avoid BPE boundary artifacts
                ctx_ids = self.tok_encode(context)
                full_ids = self.tok_encode(context + continuation)
                if len(full_ids) > len(ctx_ids) and full_ids[: len(ctx_ids)] == ctx_ids:
                    cont_ids = full_ids[len(ctx_ids) :]
                else:
                    cont_ids = self.tok_encode(continuation)

            if not cont_ids:
                cont_ids = [self.eos_token_id]

            combined = (ctx_ids + cont_ids)[-self._max_length :]
            cont_len = min(len(cont_ids), len(combined) - 1)
            if cont_len <= 0:
                combined = [self.bos_token_id] + cont_ids[-(self._max_length - 1) :]
                cont_len = len(combined) - 1
            encoded.append((idx, combined, cont_len))

        # Sort by sequence length for minimal padding waste
        encoded.sort(key=lambda x: len(x[1]), reverse=True)
        out: List[Optional[Tuple[float, bool]]] = [None] * len(encoded)

        for i in tqdm(range(0, len(encoded), self._batch_size), desc=f"lm-eval ll (r={self.keep_ratio})", leave=False):
            chunk = encoded[i : i + self._batch_size]
            scores = self._score_batch([(c[1], c[2]) for c in chunk])
            for (orig_idx, _, _), score in zip(chunk, scores):
                out[orig_idx] = score

        return out  # type: ignore[return-value]

    def loglikelihood_rolling(self, requests) -> List[Tuple[float]]:
        results: List[Tuple[float]] = []
        stride = max(1, self._max_length // 2)

        for req in tqdm(requests, desc=f"lm-eval rolling (r={self.keep_ratio})", leave=False):
            (text,) = req.args
            token_ids = [self.bos_token_id] + self.tok_encode(text)
            total_ll = 0.0
            prev_end = 1
            n_tok = len(token_ids)

            while prev_end < n_tok:
                win_start = max(0, prev_end - (self._max_length - stride))
                win_end = min(n_tok, win_start + self._max_length)
                cont_len = win_end - prev_end
                window = token_ids[win_start:win_end]
                ll, _ = self._score_batch([(window, cont_len)])[0]
                total_ll += ll
                prev_end = win_end

            results.append((total_ll,))
        return results

    @torch.no_grad()
    def generate_until(self, requests) -> List[str]:
        outputs: List[str] = []
        for req in tqdm(requests, desc=f"lm-eval gen (r={self.keep_ratio})", leave=False):
            context, gen_kwargs = req.args
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            max_gen = int(gen_kwargs.get("max_gen_toks", self.max_gen_toks))
            temperature = float(gen_kwargs.get("temperature", 0.0))

            ctx_ids = self.tok_encode(context)
            if not ctx_ids:
                ctx_ids = [self.bos_token_id]
            ctx_ids = ctx_ids[-(self._max_length - 1) :]
            inp = torch.tensor([ctx_ids], dtype=torch.long, device=self._device)

            with self._autocast_ctx():
                gen_ids = self.model.generate(
                    inp,
                    max_new_tokens=max_gen,
                    keep_ratio=self.keep_ratio,
                    temperature=temperature,
                    top_k=0,
                    repetition_penalty=1.0,
                    eos_token_id=self.eos_token_id,
                    use_cache=True,
                )

            new_tokens = gen_ids[0, len(ctx_ids) :].tolist()
            text = self.tok_decode(new_tokens)
            for stop in until:
                if stop and stop in text:
                    text = text.split(stop)[0]
            outputs.append(text)
        return outputs
