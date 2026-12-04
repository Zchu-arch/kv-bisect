"""Optional HuggingFace `DynamicCache` zero-copy prefix-slicing oracle (from the repository root: `python -m pip install ".[hf]"`)."""

from __future__ import annotations

from functools import partial
from inspect import signature
from typing import List, Literal, Optional, Sequence, Tuple

from .oracle import BaseOracle, StepCallback, longest_contiguous_prefix

HFMode = Literal["logprob_retention", "exact_greedy"]


def _output_cache(output):
    if hasattr(output, "cache"):
        return output.cache
    return output.past_key_values


def _slice_dynamic_cache(full_cache, length: int):
    """Build a read-only prefix view `[0 : length]` of a HuggingFace `DynamicCache` without copying tensors."""
    from transformers import DynamicCache

    sliced = DynamicCache()
    if hasattr(full_cache, "layers") and full_cache.layers:
        for layer_idx, layer in enumerate(full_cache.layers):
            k_slice = layer.keys[:, :, :length, :]
            v_slice = layer.values[:, :, :length, :]
            sliced.update(k_slice, v_slice, layer_idx)
    else:
        for layer_idx in range(len(full_cache)):
            k_tensor, v_tensor = full_cache[layer_idx]
            sliced.update(k_tensor[:, :, :length, :], v_tensor[:, :, :length, :], layer_idx)
    return sliced


def _has_full_document_tape(cache, token_count: int) -> bool:
    """A rolling or truncated layer cannot supply arbitrary original prefixes."""
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return bool(layers) and all(
            not getattr(layer, "is_sliding", False)
            and getattr(layer, "keys", None) is not None
            and layer.keys.shape[-2] == token_count
            for layer in layers
        )
    return cache is not None and len(cache) > 0 and all(
        cache[i][0].shape[-2] == token_count for i in range(len(cache))
    )


def _target_scores(window, target_ids):
    """Score consecutive target tokens using the logits at their preceding positions."""
    import torch

    window = window.float()
    target = torch.tensor(target_ids, device=window.device)
    scores = torch.log_softmax(window, dim=-1).gather(1, target[:, None])
    greedy = torch.equal(window.argmax(dim=-1), target)
    top = window.topk(min(2, window.shape[-1]), dim=-1).values
    margin = (top[:, 0] - top[:, -1]).min().item() if top.shape[-1] > 1 else 999.0
    return greedy, scores.sum().item(), margin


class HuggingFaceKVOracle(BaseOracle):
    """Zero-copy prefix-sliced CausalLM oracle using single-pass teacher-forced verification.

    Slices `KV_0[0 : b_m]` directly on GPU/CPU without mutating global PyTorch thread settings,
    re-anchors `y_0` to a `GEMM` teacher-forced fixed point on `bfloat16` kernels, and rechecks
    near-threshold boundary probes standalone when `boundary_guard_nats > 0`.
    """

    def __init__(
        self,
        model,
        tokenizer,
        chunks: Sequence[str],
        query: str,
        *,
        mode: HFMode = "logprob_retention",
        epsilon_nats: float = 0.50,
        max_new_tokens: int = 16,
        boundary_guard_nats: float = 0.25,
        add_document_headers: bool = True,
        on_step: Optional[StepCallback] = None,
    ) -> None:
        try:
            import torch
            from transformers import DynamicCache
        except ImportError as exc:
            raise ImportError(
                "HuggingFaceKVOracle requires PyTorch and Transformers. "
                "From the repository root, run: python -m pip install \".[hf]\""
            ) from exc

        self._torch = torch
        self.model = model
        parameters = signature(model.forward).parameters
        self._cache_arg = next((name for name in ("cache", "past_key_values") if name in parameters), None)
        self._prefill_cache_factory = None
        if self._cache_arg == "past_key_values" and hasattr(DynamicCache, "from_legacy_cache"):
            supports_dynamic = getattr(model, "_supports_default_dynamic_cache", None)
            if supports_dynamic and supports_dynamic():
                self._prefill_cache_factory = DynamicCache
                if "config" in signature(DynamicCache).parameters:
                    self._prefill_cache_factory = partial(DynamicCache, config=model.config)
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        if mode not in ("exact_greedy", "logprob_retention"):
            raise ValueError(f"Unknown Hugging Face verification mode: {mode}")
        self.mode: HFMode = mode
        self.epsilon_nats = float(epsilon_nats)
        self.max_new_tokens = max(1, int(max_new_tokens))
        self.boundary_guard_nats = max(0.0, float(boundary_guard_nats))

        formatted_chunks = [
            (f"[Document {i + 1}]\n{c}\n\n" if add_document_headers else f"{c}\n\n")
            for i, c in enumerate(chunks)
        ]
        bos_id = tokenizer.bos_token_id
        self._bos_ids: List[int] = [int(bos_id)] if bos_id is not None else []
        self._chunk_token_ids: List[List[int]] = [
            list(tokenizer(fc, add_special_tokens=False).input_ids)
            for fc in formatted_chunks
        ]
        self._query_ids: List[int] = list(tokenizer(query, add_special_tokens=False).input_ids)
        if not self._query_ids:
            raise ValueError("`query` tokenized to zero tokens.")

        # Token offset table b_0, b_1, ..., b_N in KV_0
        self._boundaries: List[int] = [len(self._bos_ids)]
        for c_ids in self._chunk_token_ids:
            self._boundaries.append(self._boundaries[-1] + len(c_ids))

        full_ctx_ids = list(self._bos_ids)
        for c_ids in self._chunk_token_ids:
            full_ctx_ids.extend(c_ids)

        # Pre-compute KV_0 across BOS + c_1 + ... + c_N once
        with torch.no_grad():
            if full_ctx_ids:
                ctx_tensor = torch.tensor([full_ctx_ids], dtype=torch.long, device=self.device)
                out_kv0 = self._prefill(ctx_tensor)
                cache = _output_cache(out_kv0)
                self._kv0 = cache if _has_full_document_tape(cache, len(full_ctx_ids)) else None
                del cache, out_kv0
            else:
                self._kv0 = None

        # Roll out deterministic greedy answer y_0 and lock GEMM fixed point
        self.target_ids: List[int] = self._rollout_and_reanchor(full_ctx_ids)
        self.baseline_answer: str = tokenizer.decode(self.target_ids, skip_special_tokens=True).strip()

        super().__init__(
            chunks,
            chunk_tokens=[max(1, len(ids)) for ids in self._chunk_token_ids],
            query_tokens=len(self._query_ids) + len(self.target_ids),
            on_step=on_step,
        )
        self._has_distinct_standalone = True
        greedy_full, ref_ll, _ = self._teacher_forced_pass(self._full_seq, use_cache_slice=False)
        self.ref_logprob: float = ref_ll
        if not self._decide(greedy_full, ref_ll):
            raise ValueError("The full context failed the reference output criterion.")
        self._full_ref_score = ref_ll
        self._full_standalone_score = ref_ll
        self.reset_stats()

    def _prefill(self, input_ids):
        # A fresh instance keeps the document tape independent of the rollout cache.
        if self._prefill_cache_factory is not None:
            return self.model(input_ids=input_ids, use_cache=True, past_key_values=self._prefill_cache_factory())
        return self.model(input_ids=input_ids, use_cache=True)

    def _rollout_and_reanchor(self, full_ctx_ids: List[int]) -> List[int]:
        torch = self._torch
        eos_id = self.tokenizer.eos_token_id
        prompt_ids = full_ctx_ids + self._query_ids
        generated: List[int] = []

        with torch.no_grad():
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            out = self._prefill(inp)
            if self._cache_arg is None:
                # A wrapper exposing only **kwargs normally uses its backend's cache name.
                self._cache_arg = "cache" if hasattr(out, "cache") else "past_key_values"
            past = _output_cache(out)
            next_tok = int(torch.argmax(out.logits[0, -1, :]).item())
            generated.append(next_tok)

            for _ in range(self.max_new_tokens - 1):
                if eos_id is not None and next_tok == eos_id:
                    break
                step_in = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
                out = self.model(input_ids=step_in, use_cache=True, **{self._cache_arg: past})
                past = _output_cache(out)
                next_tok = int(torch.argmax(out.logits[0, -1, :]).item())
                generated.append(next_tok)

            # Re-anchor to parallel GEMM prefill fixed point on bfloat16/float16 kernels
            for _ in range(len(generated) + 1):
                all_ids = prompt_ids + generated
                t_in = torch.tensor([all_ids], dtype=torch.long, device=self.device)
                logits = self.model(input_ids=t_in, use_cache=False).logits[0]
                q_end = len(prompt_ids) - 1
                mismatch = False
                for t_idx, target_tok in enumerate(generated):
                    pred_tok = int(torch.argmax(logits[q_end + t_idx]).item())
                    if pred_tok != target_tok:
                        generated[t_idx] = pred_tok
                        if eos_id is not None and pred_tok == eos_id:
                            generated = generated[: t_idx + 1]
                        mismatch = True
                        break
                if not mismatch:
                    break
        return generated

    def _effective_prefix_len(self, seq: Tuple[int, ...]) -> int:
        # This backend slices only the original document tape.
        return longest_contiguous_prefix(seq) if self._kv0 is not None else 0

    def _teacher_forced_pass(
        self,
        seq: Tuple[int, ...],
        *,
        use_cache_slice: bool,
    ) -> Tuple[bool, float, float]:
        """Return `(greedy_all_match, sum_logprob, min_top2_margin)` in a single prefill pass."""
        torch = self._torch
        t_len = len(self.target_ids)
        prefix_m = self._effective_prefix_len(seq) if use_cache_slice else 0

        with torch.no_grad():
            if use_cache_slice and self._kv0 is not None and prefix_m > 0:
                cached_len = self._boundaries[prefix_m]
                past = _slice_dynamic_cache(self._kv0, cached_len)
                suffix_ids: List[int] = []
                for k in range(prefix_m, len(seq)):
                    suffix_ids.extend(self._chunk_token_ids[seq[k]])
                suffix_ids.extend(self._query_ids)
                suffix_ids.extend(self.target_ids)
                inp = torch.tensor([suffix_ids], dtype=torch.long, device=self.device)
                logits = self.model(input_ids=inp, use_cache=False, **{self._cache_arg: past}).logits[0]
                pred_start = len(suffix_ids) - t_len - 1
            else:
                raw_ids = list(self._bos_ids)
                for idx in seq:
                    raw_ids.extend(self._chunk_token_ids[idx])
                raw_ids.extend(self._query_ids)
                raw_ids.extend(self.target_ids)
                inp = torch.tensor([raw_ids], dtype=torch.long, device=self.device)
                logits = self.model(input_ids=inp, use_cache=False).logits[0]
                pred_start = len(raw_ids) - t_len - 1

            window = logits[pred_start : pred_start + t_len]
            return _target_scores(window, self.target_ids)

    def _decide(self, greedy_ok: bool, total_ll: float) -> bool:
        if self.mode == "exact_greedy":
            return greedy_ok
        return total_ll >= (self.ref_logprob - self.epsilon_nats)

    def _run_probe(self, seq: Tuple[int, ...]) -> Tuple[bool, float]:
        use_slice = self._effective_prefix_len(seq) > 0
        greedy_ok, total_ll, margin = self._teacher_forced_pass(seq, use_cache_slice=use_slice)
        ran_standalone = not use_slice
        band = max(self.boundary_guard_nats, 0.05 * len(self.target_ids))
        if use_slice and band > 0.0:
            near_ll = abs(total_ll - (self.ref_logprob - self.epsilon_nats)) <= band
            near_greedy = margin <= band
            if (self.mode == "logprob_retention" and near_ll) or (self.mode == "exact_greedy" and near_greedy):
                greedy_ok, total_ll, _ = self._teacher_forced_pass(seq, use_cache_slice=False)
                ran_standalone = True
        decided = self._decide(greedy_ok, total_ll)
        if ran_standalone and self.memoize:
            self._standalone_memo[seq] = (decided, total_ll)
        return decided, total_ll

    def _run_standalone_probe(self, seq: Tuple[int, ...]) -> Tuple[bool, float]:
        greedy_ok, total_ll, _ = self._teacher_forced_pass(seq, use_cache_slice=False)
        return self._decide(greedy_ok, total_ll), total_ll

    def close(self) -> None:
        """Release cached KV tensors."""
        self._kv0 = None

    def __enter__(self) -> "HuggingFaceKVOracle":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
