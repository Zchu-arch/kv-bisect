"""Prefix-accounting counterfactual oracles (pure Python stdlib)."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import json
import os
import random
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

from .types import ProbeStep, TokenStats, format_indexed_chunks

StepCallback = Callable[[ProbeStep], None]


def longest_contiguous_prefix(seq: Sequence[int]) -> int:
    """Length `m` of the longest prefix `(0, 1, ..., m - 1)` intact at the front of `seq`."""
    matched = 0
    for idx in seq:
        if idx == matched:
            matched += 1
        else:
            break
    return matched


def longest_common_prefix(seq_a: Sequence[int], seq_b: Sequence[int]) -> int:
    """Length of the longest shared prefix between two index sequences."""
    limit = min(len(seq_a), len(seq_b))
    idx = 0
    while idx < limit and seq_a[idx] == seq_b[idx]:
        idx += 1
    return idx


class BaseOracle:
    """Base deterministic subset oracle with exact prefix-KV, Radix-LRU, and standalone seal accounting."""

    def __init__(
        self,
        chunks: Sequence[str],
        *,
        chunk_tokens: Optional[Sequence[int]] = None,
        query_tokens: int = 32,
        memoize: bool = True,
        radix_cache_size: int = 8,
        on_step: Optional[StepCallback] = None,
    ) -> None:
        if isinstance(chunks, (str, bytes)):
            raise ValueError("Pass a sequence of passages, for example [text] for one passage.")
        self.chunks = list(chunks)
        if not all(isinstance(chunk, str) for chunk in self.chunks):
            raise ValueError("Each passage must be a string.")
        self.num_chunks: int = len(self.chunks)
        if chunk_tokens is not None:
            if len(chunk_tokens) != self.num_chunks:
                raise ValueError(f"Expected {self.num_chunks} chunk token counts, got {len(chunk_tokens)}.")
            self.chunk_tokens = [max(1, int(n)) for n in chunk_tokens]
        else:
            self.chunk_tokens = [
                max(1, len(f"[Document {i + 1}]\n{text}".split()))
                for i, text in enumerate(self.chunks)
            ]
        self.query_tokens = max(1, int(query_tokens))
        self.memoize = bool(memoize)
        self.radix_cache_size = max(1, int(radix_cache_size))
        self.on_step = on_step

        self._full_seq: Tuple[int, ...] = tuple(range(self.num_chunks))
        self._active_branch_seq: Optional[Tuple[int, ...]] = None
        self._radix_lru: OrderedDict[Tuple[int, ...], None] = OrderedDict()
        self._history_trie: Dict[int, Any] = {}
        self._memo: Dict[Tuple[int, ...], Tuple[bool, float]] = {}
        self._standalone_memo: Dict[Tuple[int, ...], Tuple[bool, float]] = {}
        self._full_ref_score: Optional[float] = None
        self._full_standalone_score: Optional[float] = None
        self._has_distinct_standalone: bool = False
        self.stats = TokenStats()

    def has_independent_standalone(self) -> bool:
        """Return True iff `verify_standalone` executes an independent evaluation path rather than reusing `_memo`."""
        return (
            self._has_distinct_standalone
            or (type(self)._run_standalone_probe is not BaseOracle._run_standalone_probe)
            or ("_run_standalone_probe" in self.__dict__)
            or (type(self).verify_standalone is not BaseOracle.verify_standalone)
            or ("verify_standalone" in self.__dict__)
        )

    def _uses_distinct_standalone(self) -> bool:
        return (
            self._has_distinct_standalone
            or (type(self)._run_standalone_probe is not BaseOracle._run_standalone_probe)
            or ("_run_standalone_probe" in self.__dict__)
        )

    def reset_stats(self) -> None:
        """Reset per-run counters while keeping pre-validated full-context baselines cached."""
        self.stats = TokenStats()
        self._memo.clear()
        self._standalone_memo.clear()
        self._radix_lru.clear()
        self._history_trie.clear()
        self._active_branch_seq = None
        if self._full_ref_score is not None:
            self._memo[self._full_seq] = (True, self._full_ref_score)
        if self._full_standalone_score is not None:
            self._standalone_memo[self._full_seq] = (True, self._full_standalone_score)

    def _effective_prefix_len(self, seq: Tuple[int, ...]) -> int:
        best = longest_contiguous_prefix(seq)
        if self._active_branch_seq is not None:
            best = max(best, longest_common_prefix(seq, self._active_branch_seq))
        if len(seq) > best and self._radix_lru:
            best_key: Optional[Tuple[int, ...]] = None
            first = seq[0]
            for cached_seq in self._radix_lru:
                if len(cached_seq) > best and cached_seq[0] == first:
                    shared = longest_common_prefix(seq, cached_seq)
                    if shared > best:
                        best = shared
                        best_key = cached_seq
            if best_key is not None:
                self._radix_lru.move_to_end(best_key)
        return best

    def _trie_prefix_len(self, seq: Tuple[int, ...]) -> int:
        best = longest_contiguous_prefix(seq)
        if best == len(seq):
            return best
        node = self._history_trie
        depth = 0
        matched = 0
        still_matching = True
        for idx in seq:
            if still_matching and idx in node:
                depth += 1
                matched = depth
                node = node[idx]
            else:
                still_matching = False
                node = node.setdefault(idx, {})
        return max(best, matched)

    def _record_radix(self, seq: Tuple[int, ...], prefix_m: int) -> None:
        if len(seq) > prefix_m:
            if seq in self._radix_lru:
                self._radix_lru.move_to_end(seq)
            else:
                self._radix_lru[seq] = None
                while len(self._radix_lru) > self.radix_cache_size:
                    self._radix_lru.popitem(last=False)

    @contextmanager
    def active_branch_scope(
        self,
        seq: Sequence[int],
        *,
        standalone_seal: bool = False,
    ) -> Iterator[bool]:
        """Evaluate an active hitting-set branch `A` and expose its prefix for Stage-3 slicing."""
        branch = tuple(dict.fromkeys(int(i) for i in seq))
        passed = self.verify_standalone(branch) if standalone_seal else self.certify(branch)
        if not passed:
            yield False
            return
        prev = self._active_branch_seq
        self._active_branch_seq = branch
        try:
            yield True
        finally:
            self._active_branch_seq = prev

    def evaluate_with_score(self, seq: Sequence[int]) -> Tuple[bool, float]:
        """Evaluate ordered indices `seq`, updating prefix-cache statistics and memo table."""
        key = tuple(dict.fromkeys(int(i) for i in seq))
        if key == self._full_seq and self._full_ref_score is not None:
            self.stats.memo_hits += 1
            return True, self._full_ref_score
        if self.memoize and key in self._memo:
            self.stats.memo_hits += 1
            return self._memo[key]

        self.stats.oracle_calls += 1
        prefix_m = self._effective_prefix_len(key)
        trie_m = self._trie_prefix_len(key)
        reused_tok = sum(self.chunk_tokens[key[k]] for k in range(prefix_m))
        new_tok = sum(self.chunk_tokens[key[k]] for k in range(prefix_m, len(key)))
        trie_new_tok = sum(self.chunk_tokens[key[k]] for k in range(trie_m, len(key)))

        self.stats.reused_prefix_tokens += reused_tok
        self.stats.newly_prefilled_tokens += new_tok
        self.stats.trie_newly_prefilled_tokens += trie_new_tok
        self.stats.query_overhead_tokens += self.query_tokens
        if prefix_m == len(key):
            self.stats.pure_prefix_calls += 1
        self._record_radix(key, prefix_m)

        t0 = time.perf_counter()
        passed, score = self._run_probe(key)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.wall_time_ms += elapsed_ms

        if self.memoize:
            self._memo[key] = (passed, score)
        if self.on_step is not None:
            self.on_step(
                ProbeStep(
                    step=self.stats.oracle_calls,
                    indices=key,
                    passed=passed,
                    score=score,
                    prefix_chunks_reused=prefix_m,
                    reused_tokens=reused_tok,
                    newly_prefilled_tokens=new_tok,
                    elapsed_ms=elapsed_ms,
                    standalone=False,
                )
            )
        return passed, score

    def evaluate(self, seq: Sequence[int]) -> bool:
        return self.evaluate_with_score(seq)[0]

    def score(self, seq: Sequence[int]) -> float:
        return self.evaluate_with_score(seq)[1]

    def certify(self, seq: Sequence[int]) -> bool:
        """Certification hook (overridden by reduced-precision GPU oracles for boundary checks)."""
        return self.evaluate(seq)

    def verify_standalone_with_score(self, seq: Sequence[int]) -> Tuple[bool, float]:
        """Evaluate `seq` under the standalone predicate (without KV-prefix slicing)."""
        key = tuple(dict.fromkeys(int(i) for i in seq))
        if self.memoize and key in self._standalone_memo:
            self.stats.memo_hits += 1
            return self._standalone_memo[key]

        if not self._uses_distinct_standalone():
            res = self.evaluate_with_score(key)
            if self.memoize:
                self._standalone_memo[key] = res
            return res

        self.stats.oracle_calls += 1
        self.stats.standalone_calls += 1
        new_tok = sum(self.chunk_tokens[idx] for idx in key)
        self.stats.newly_prefilled_tokens += new_tok
        self.stats.trie_newly_prefilled_tokens += new_tok
        self.stats.query_overhead_tokens += self.query_tokens

        t0 = time.perf_counter()
        fn = self.__dict__.get("_run_standalone_probe")
        passed, score = fn(key) if fn is not None else self._run_standalone_probe(key)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.wall_time_ms += elapsed_ms

        if self.memoize:
            self._standalone_memo[key] = (passed, score)
        if self.on_step is not None:
            self.on_step(
                ProbeStep(
                    step=self.stats.oracle_calls,
                    indices=key,
                    passed=passed,
                    score=score,
                    prefix_chunks_reused=0,
                    reused_tokens=0,
                    newly_prefilled_tokens=new_tok,
                    elapsed_ms=elapsed_ms,
                    standalone=True,
                )
            )
        return passed, score

    def verify_standalone(self, seq: Sequence[int]) -> bool:
        """Standalone verification without cache slicing (for reduced-precision GPU kernels or two-stage checks)."""
        return self.verify_standalone_with_score(seq)[0]

    def _run_probe(self, seq: Tuple[int, ...]) -> Tuple[bool, float]:
        raise NotImplementedError

    def _run_standalone_probe(self, seq: Tuple[int, ...]) -> Tuple[bool, float]:
        return self._run_probe(seq)


class FunctionOracle(BaseOracle):
    """Oracle backed by any Python boolean check function (with optional standalone check hook)."""

    def __init__(
        self,
        chunks: Sequence[str],
        check_fn: Optional[Callable[[str], bool]] = None,
        *,
        index_check_fn: Optional[Callable[[Tuple[int, ...]], bool]] = None,
        standalone_check_fn: Optional[Callable[[str], bool]] = None,
        standalone_index_check_fn: Optional[Callable[[Tuple[int, ...]], bool]] = None,
        chunk_tokens: Optional[Sequence[int]] = None,
        query_tokens: int = 32,
        require_full_pass: bool = True,
        on_step: Optional[StepCallback] = None,
    ) -> None:
        if (check_fn is None) == (index_check_fn is None):
            raise ValueError("Provide exactly one of `check_fn(context_str)` or `index_check_fn(indices)`.")
        if standalone_check_fn is not None and standalone_index_check_fn is not None:
            raise ValueError("Provide at most one of `standalone_check_fn` or `standalone_index_check_fn`.")
        self._check_fn = check_fn
        self._index_check_fn = index_check_fn
        self._standalone_check_fn = standalone_check_fn
        self._standalone_index_check_fn = standalone_index_check_fn

        super().__init__(
            chunks,
            chunk_tokens=chunk_tokens,
            query_tokens=query_tokens,
            on_step=on_step,
        )
        self._has_distinct_standalone = (
            standalone_check_fn is not None or standalone_index_check_fn is not None
        )
        full_passed, full_score = self._run_probe(self._full_seq)
        if require_full_pass and not full_passed:
            raise ValueError(
                "Target condition returned False on the full context (all chunks present). "
                "Verify that `check_fn` reproduces the expected answer or bug on the full prompt first."
            )
        self._full_ref_score = full_score if full_passed else None

        if self._has_distinct_standalone:
            sa_passed, sa_score = self._run_standalone_probe(self._full_seq)
            if require_full_pass and not sa_passed:
                raise ValueError(
                    "Standalone condition returned False on the full context (all chunks present)."
                )
            self._full_standalone_score = sa_score if sa_passed else None

        self.reset_stats()

    def has_independent_standalone(self) -> bool:
        return (
            self._has_distinct_standalone
            or (type(self)._run_standalone_probe is not FunctionOracle._run_standalone_probe)
            or ("_run_standalone_probe" in self.__dict__)
            or (type(self).verify_standalone is not BaseOracle.verify_standalone)
            or ("verify_standalone" in self.__dict__)
        )

    def _uses_distinct_standalone(self) -> bool:
        return (
            self._has_distinct_standalone
            or (type(self)._run_standalone_probe is not FunctionOracle._run_standalone_probe)
            or ("_run_standalone_probe" in self.__dict__)
        )

    def _run_probe(self, seq: Tuple[int, ...]) -> Tuple[bool, float]:
        if self._index_check_fn is not None:
            ok = bool(self._index_check_fn(seq))
        else:
            assert self._check_fn is not None
            ok = bool(self._check_fn(format_indexed_chunks(self.chunks, seq)))
        return ok, (1.0 if ok else 0.0)

    def _run_standalone_probe(self, seq: Tuple[int, ...]) -> Tuple[bool, float]:
        if self._standalone_index_check_fn is not None:
            ok = bool(self._standalone_index_check_fn(seq))
            return ok, (1.0 if ok else 0.0)
        if self._standalone_check_fn is not None:
            ok = bool(self._standalone_check_fn(format_indexed_chunks(self.chunks, seq)))
            return ok, (1.0 if ok else 0.0)
        return self._run_probe(seq)


class TruthTableOracle(BaseOracle):
    """Exact boolean truth-table oracle over `2^N` subsets (supports distinct standalone truth table)."""

    def __init__(
        self,
        num_chunks: int,
        truth_bits: int,
        *,
        standalone_truth_bits: Optional[int] = None,
        chunk_tokens: Optional[Sequence[int]] = None,
    ) -> None:
        self.truth_bits = int(truth_bits)
        self.standalone_truth_bits = (
            int(standalone_truth_bits) if standalone_truth_bits is not None else None
        )
        dummy_chunks = [f"Chunk {i + 1}" for i in range(num_chunks)]
        super().__init__(
            dummy_chunks,
            chunk_tokens=chunk_tokens or ([128] * num_chunks),
        )
        self._has_distinct_standalone = standalone_truth_bits is not None
        full_ok, full_sc = self._run_probe(self._full_seq)
        if not full_ok:
            raise ValueError("Truth table must satisfy Phi([N]) = 1 on the full set.")
        self._full_ref_score = full_sc

        if self._has_distinct_standalone:
            sa_ok, sa_sc = self._run_standalone_probe(self._full_seq)
            if not sa_ok:
                raise ValueError("Standalone truth table must satisfy Phi_sa([N]) = 1 on the full set.")
            self._full_standalone_score = sa_sc

        self.reset_stats()

    def has_independent_standalone(self) -> bool:
        return (
            self._has_distinct_standalone
            or (type(self)._run_standalone_probe is not TruthTableOracle._run_standalone_probe)
            or ("_run_standalone_probe" in self.__dict__)
            or (type(self).verify_standalone is not BaseOracle.verify_standalone)
            or ("verify_standalone" in self.__dict__)
        )

    def _uses_distinct_standalone(self) -> bool:
        return (
            self._has_distinct_standalone
            or (type(self)._run_standalone_probe is not TruthTableOracle._run_standalone_probe)
            or ("_run_standalone_probe" in self.__dict__)
        )

    def _run_probe(self, seq: Tuple[int, ...]) -> Tuple[bool, float]:
        mask = 0
        for idx in seq:
            mask |= 1 << idx
        ok = bool((self.truth_bits >> mask) & 1)
        return ok, (1.0 if ok else 0.0)

    def _run_standalone_probe(self, seq: Tuple[int, ...]) -> Tuple[bool, float]:
        if self.standalone_truth_bits is None:
            return self._run_probe(seq)
        mask = 0
        for idx in seq:
            mask |= 1 << idx
        ok = bool((self.standalone_truth_bits >> mask) & 1)
        return ok, (1.0 if ok else 0.0)


class OpenAICompatibleOracle(BaseOracle):
    """Zero-dependency client for OpenAI, vLLM, SGLang, and DeepSeek `/v1/chat/completions`.

    Places `system_prompt` and `[Document i]` passages strictly ahead of `query` to preserve
    byte-identical left prefixes for prefix-caching servers (when above their minimum block
    threshold on a cache-warm worker). When `reverify_on_seal=True` (default), `standalone_seal=True`
    issues fresh verification requests bypassing `_memo`; when `reverify_on_seal=False`, it reuses
    memoized responses and reports `standalone_mode="reused_memo"` (`standalone_sealed=False`).
    """

    RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})

    def __init__(
        self,
        chunks: Sequence[str],
        query: str,
        *,
        model: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        system_prompt: str = "Answer concisely using only the provided documents. If insufficient, reply UNKNOWN.",
        expected_substring: Optional[str] = None,
        validator: Optional[Callable[[str, str], bool]] = None,
        max_tokens: int = 32,
        timeout_sec: float = 60.0,
        max_retries: int = 3,
        reverify_on_seal: bool = True,
        extra_headers: Optional[Dict[str, str]] = None,
        on_step: Optional[StepCallback] = None,
    ) -> None:
        self.query = str(query)
        self.model = str(model)
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.system_prompt = str(system_prompt)
        if expected_substring is not None and not expected_substring.strip():
            raise ValueError("expected_substring must contain a non-whitespace character.")
        self.expected_substring = expected_substring
        self.validator = validator
        self.max_tokens = int(max_tokens)
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(0, int(max_retries))
        self.reverify_on_seal = bool(reverify_on_seal)
        self.extra_headers = dict(extra_headers or {})

        super().__init__(
            chunks,
            query_tokens=max(8, len(self.query.split()) + self.max_tokens),
            on_step=on_step,
        )
        self._has_distinct_standalone = self.reverify_on_seal
        self.baseline_answer: str = self._request_completion(self._full_seq)
        if not self._matches(self.baseline_answer):
            raise ValueError(
                f"Full-context model response {self.baseline_answer!r} did not match target criterion."
            )
        self._full_ref_score = 1.0
        self.reset_stats()

    def has_independent_standalone(self) -> bool:
        return (
            self.reverify_on_seal
            or ("_run_standalone_probe" in self.__dict__)
            or (type(self).verify_standalone is not BaseOracle.verify_standalone)
            or ("verify_standalone" in self.__dict__)
        )

    def _uses_distinct_standalone(self) -> bool:
        return self.reverify_on_seal or ("_run_standalone_probe" in self.__dict__)

    def _matches(self, text: str) -> bool:
        if self.validator is not None:
            return bool(self.validator(text, self.baseline_answer))
        if self.expected_substring is not None:
            return self.expected_substring.strip().lower() in text.lower()
        return text.strip().lower() == self.baseline_answer.strip().lower()

    def _request_completion(self, seq: Tuple[int, ...]) -> str:
        context_block = format_indexed_chunks(self.chunks, seq)
        user_content = f"{context_block}\n\nQuestion: {self.query}" if context_block else f"Question: {self.query}"
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_content},
                ],
            }
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "kv-bisect/1.1.0rc1",
            **self.extra_headers,
        }

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=payload,
                method="POST",
            )
            for name, value in headers.items():
                req.add_unredirected_header(name, value)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    body: Dict[str, Any] = json.loads(resp.read().decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("The endpoint returned an invalid chat completion.")
                choices = body.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    raise ValueError("The endpoint returned no text answer for the requested check.")
                message = choices[0].get("message")
                content = message.get("content") if isinstance(message, dict) else None
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("The endpoint returned no text answer for the requested check.")
                usage = body.get("usage") or {}
                self.stats.server_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                details = usage.get("prompt_tokens_details") or {}
                cached = usage.get("prompt_cache_hit_tokens", details.get("cached_tokens", 0))
                self.stats.server_cached_tokens += int(cached or 0)
                return content.strip()
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code not in self.RETRYABLE_STATUS or attempt >= self.max_retries:
                    raise
            except urllib.error.URLError as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    raise
            sleep_s = min(16.0, (2 ** attempt) * 0.5 + random.uniform(0.0, 0.25))
            time.sleep(sleep_s)
        assert last_err is not None
        raise last_err

    def _run_probe(self, seq: Tuple[int, ...]) -> Tuple[bool, float]:
        answer = self._request_completion(seq)
        ok = self._matches(answer)
        return ok, (1.0 if ok else 0.0)

    def _run_standalone_probe(self, seq: Tuple[int, ...]) -> Tuple[bool, float]:
        if not self.reverify_on_seal:
            return self._run_probe(seq)
        answer = self._request_completion(seq)
        ok = self._matches(answer)
        return ok, (1.0 if ok else 0.0)
