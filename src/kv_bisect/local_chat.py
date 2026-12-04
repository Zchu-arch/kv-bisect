"""Prefix-aware attribution over a tokenizer's actual chat template."""
from __future__ import annotations

from inspect import signature
from itertools import combinations
import math
import time

from .algorithms import bisect, iterative_loo, seal_standalone
from .hf import _has_full_document_tape, _slice_dynamic_cache, _target_scores
from .oracle import BaseOracle, longest_common_prefix
from .rag import PassageRequest


def generation_limit(request):
    supported = {"model", "messages", "temperature", "max_tokens", "max_completion_tokens", "n", "stream"}
    unknown = sorted(request.keys() - supported)
    if unknown:
        raise ValueError(f"Unsupported local generation fields: {', '.join(unknown)}.")
    if request.get("temperature", 0) != 0:
        raise ValueError("Local attribution requires greedy generation (temperature 0).")
    if "max_tokens" in request and "max_completion_tokens" in request:
        raise ValueError("Provide only one completion-token limit.")
    limit = request.get("max_tokens", request.get("max_completion_tokens", 64))
    if type(limit) is not int or limit < 1:
        raise ValueError("The completion-token limit must be a positive integer.")
    for msg in request["messages"]:
        if (set(msg) != {"role", "content"} or msg["role"] not in ("system", "user", "assistant")
                or not isinstance(msg["content"], str)):
            raise ValueError("Local attribution expects plain system, user and assistant text messages.")
    return limit


def _sync(device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class LocalChatOracle(BaseOracle):
    """Search a captured request, independently verifying final subsets without cross-request KV."""

    def __init__(self, model, tokenizer, template, *, wrong_answer, epsilon_nats, reuse):
        self.model = model
        self.tokenizer = tokenizer
        self.template = template
        self.device = next(model.parameters()).device
        self.limit = generation_limit(template.request)
        self.epsilon = epsilon_nats
        self.observations = {}
        self.reused_tokens = 0
        self.fresh_prompt_tokens = 0
        self.generations = 0
        self.score_calls = 0
        self.tape = None
        params = signature(model.forward).parameters
        self.cache_arg = next((key for key in ("past_key_values", "cache") if key in params), None)
        self.keep_logits = next((key for key in ("logits_to_keep", "num_logits_to_keep") if key in params), None)
        super().__init__(template.passages)
        self.full_ids = self._prompt(self._full_seq)
        generated = self._generate(self.full_ids, retain_cache=reuse and self.cache_arg is not None)
        self.target_ids = generated
        self.answer = self._text(generated)
        if wrong_answer is not None and self.answer != wrong_answer:
            raise ValueError(f"The full local request produced {self.answer!r}; expected {wrong_answer!r}.")
        self.ref_ll = None
        if self.epsilon is not None:
            _, self.ref_ll = self._score(self.full_ids, cache=False)
        self._full_ref_score = self._full_standalone_score = self.ref_ll if self.ref_ll is not None else 1.0
        self._has_distinct_standalone = True
        self.observations[self._full_seq] = {"matches": True, "answer": self.answer, "logprob": self.ref_ll}
        self.reset_stats()

    def _prompt(self, seq):
        messages = self.template.candidate(seq)["messages"]
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                 return_dict=False)
        if not isinstance(ids, list) or not ids or not all(isinstance(i, int) for i in ids):
            raise ValueError("The tokenizer chat template must produce one nonempty token sequence.")
        return ids

    def _text(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def _generate(self, prompt, *, retain_cache=False):
        import torch

        inputs = torch.tensor([prompt], device=self.device)
        with torch.inference_mode():
            out = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                      do_sample=False, num_beams=1, num_return_sequences=1,
                                      max_new_tokens=self.limit, use_cache=True,
                                      return_dict_in_generate=retain_cache, output_scores=False)
        self.generations += 1
        seq = out.sequences if retain_cache else out
        ids = seq[0, len(prompt):].tolist()
        if not ids:
            raise ValueError("The model returned no completion tokens.")
        if retain_cache:
            past = getattr(out, "past_key_values", None)
            if past is None:
                past = getattr(out, "cache", None)
            # Standard greedy decoding caches the prompt and all but the last output token.
            # Only untruncated, conventional KV layers can seed independent prefix views.
            if _sliceable_tape(past, len(prompt) + len(ids) - 1):
                self.tape = past
        return ids

    def _score(self, prompt, *, cache):
        import torch

        prefix = 0
        kwargs = {}
        if cache and self.tape is not None:
            prefix = min(longest_common_prefix(self.full_ids, prompt), len(prompt) - 1)
            if prefix:
                kwargs[self.cache_arg] = _slice_dynamic_cache(self.tape, prefix)
        n = len(self.target_ids)
        if self.keep_logits:
            kwargs[self.keep_logits] = n
        ids = prompt[prefix:] + self.target_ids[:-1]
        with torch.inference_mode():
            tokens = torch.tensor([ids], device=self.device)
            logits = self.model(input_ids=tokens, use_cache=bool(prefix), **kwargs).logits
            greedy, ll, _ = _target_scores(logits[0, -n:], self.target_ids)
        self.score_calls += 1
        if cache:
            self.reused_tokens += prefix
            self.fresh_prompt_tokens += len(prompt) - prefix
        return greedy, ll

    def _run_probe(self, seq):
        greedy, ll = self._score(self._prompt(seq), cache=True)
        return (greedy if self.epsilon is None else ll >= self.ref_ll - self.epsilon), ll

    def _run_standalone_probe(self, seq):
        prompt = self._prompt(seq)
        if self.epsilon is None:
            answer = self._text(self._generate(prompt))
            passed = answer == self.answer
            row = {"matches": passed, "answer": answer}
            score = float(passed)
        else:
            _, score = self._score(prompt, cache=False)
            passed = score >= self.ref_ll - self.epsilon
            row = {"matches": passed, "logprob": score}
        self.observations[seq] = row
        return passed, score


def _sliceable_tape(cache, length):
    from transformers import DynamicCache

    if not isinstance(cache, (tuple, list, DynamicCache)):
        return False
    if isinstance(cache, (tuple, list)):
        if not cache or any(not isinstance(layer, (list, tuple)) or len(layer) != 2 or
                            any(getattr(t, "ndim", None) != 4 for t in layer) for layer in cache):
            return False
    return _has_full_document_tape(cache, length)


def _failmin(oracle):
    from failmin import RunResult, Trace, TraceEvent, minimize

    trace = Trace(tuple(TraceEvent(id=str(i), type="passage") for i in range(oracle.num_chunks)))
    def replay(candidate):
        return RunResult(output=oracle.evaluate(tuple(int(e.id) for e in candidate.events)))
    if oracle.verify_standalone(()):
        return [()]
    reduced = minimize(trace, replay, lambda result: result.output)
    candidate = [int(e.id) for e in reduced.minimal.events]
    sealed, _, _ = seal_standalone(oracle, candidate, prechecked_empty=False)
    return [tuple(sealed)]


def _small_alternatives(oracle, witnesses, limit):
    # A failing branch may still contain a passing subset when passages conflict.
    # Six passages bound this fallback to at most 64 distinct standalone inputs.
    known = set(witnesses)
    for size in range(1, oracle.num_chunks + 1):
        for subset in combinations(oracle._full_seq, size):
            if subset in known or not oracle.verify_standalone(subset):
                continue
            if any(oracle.verify_standalone(subset[:j] + subset[j+1:]) for j in range(size)):
                continue
            witnesses.append(subset)
            if len(witnesses) == limit:
                return


def localize(model, tokenizer, request, *, passages=None, message_index=None, answer=None,
             mode="bisection", epsilon_nats=None, reuse=True, max_witnesses=1, method="right-first"):
    """Find ordered passage subsets that preserve an answer from a text chat request.

    Pass an eval-mode causal LM and its tokenizer. Each returned subset passes a
    standalone check and every single deletion fails that same check. Document
    positions in the result start at one. Timings include the original generation,
    search and verification with the already-loaded model.
    """
    if epsilon_nats is not None and (not math.isfinite(epsilon_nats) or epsilon_nats < 0):
        raise ValueError("epsilon_nats must be finite and nonnegative.")
    if type(max_witnesses) is not int or max_witnesses < 1:
        raise ValueError("max_witnesses must be a positive integer.")
    if method not in ("right-first", "linear", "failmin") or (method != "right-first" and max_witnesses != 1):
        raise ValueError("Select a supported search method and one witness for baseline comparisons.")
    if model.training:
        raise ValueError("Set the model to evaluation mode with model.eval() before localization.")
    template = PassageRequest(request, passages, message_index)
    device = next(model.parameters()).device
    _sync(device)
    start = time.perf_counter()
    oracle = LocalChatOracle(model, tokenizer, template, wrong_answer=answer, epsilon_nats=epsilon_nats,
                             reuse=reuse)
    _sync(device)
    setup = time.perf_counter() - start
    if method == "failmin":
        witnesses = _failmin(oracle)
    elif method == "linear":
        witnesses = iterative_loo(oracle, standalone_seal=True).all_witnesses
    else:
        witnesses = bisect(oracle=oracle, mode=mode, standalone_seal=True,
                           find_all=max_witnesses > 1, max_witnesses=max_witnesses).all_witnesses
        if len(witnesses) < max_witnesses and oracle.num_chunks <= 6 and witnesses[0]:
            _small_alternatives(oracle, witnesses, max_witnesses)

    results = []
    for kept in witnesses:
        kept = tuple(kept)
        oracle.verify_standalone(kept)
        deletions = []
        for j, index in enumerate(kept):
            smaller = kept[:j] + kept[j+1:]
            if oracle.verify_standalone(smaller):
                raise ValueError("The final single-deletion verification diverged.")
            deletions.append({"removed_document": index + 1, **oracle.observations[smaller]})
        if not oracle.observations[kept]["matches"]:
            raise ValueError("The reduced request failed independent verification.")
        results.append({"documents": [i+1 for i in kept], "verification": oracle.observations[kept],
                        "single_deletions": deletions, "request": template.candidate(kept)})
    _sync(device)
    elapsed = time.perf_counter() - start
    return {"method": method, "schedule": mode if method == "right-first" else None,
            "criterion": "exact_text" if epsilon_nats is None else "total_logprob_retention",
            "epsilon_nats": epsilon_nats, "full": oracle.observations[oracle._full_seq],
            "empty": oracle.observations[()], "passages": oracle.num_chunks, "prompt_tokens": len(oracle.full_ids),
            "witnesses": results, "prefix_cache_available": oracle.tape is not None,
            "search_prompt_tokens_reused": oracle.reused_tokens, "search_prompt_tokens_computed": oracle.fresh_prompt_tokens,
            "generations": oracle.generations, "scoring_forwards": oracle.score_calls,
            "setup_seconds": setup, "total_seconds": elapsed}
