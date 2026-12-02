"""Core data types for kv-bisect."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Optional, Sequence, Tuple

SearchMode = Literal["bisection", "fwd_exp", "dnc", "galloping"]
StandaloneMode = Literal["none", "recomputed", "reused_memo"]


def format_indexed_chunks(chunks: Sequence[str], indices: Sequence[int]) -> str:
    """Format selected chunks in ascending index order with stable 1-based headers.

    Keeping `[Document i]` headers fixed ensures that any contiguous prefix `(0, 1, ..., m - 1)`
    produces a byte-identical prompt prefix across probes, preserving local `DynamicCache` slices
    and prefix-cache eligibility on prefix-caching inference servers (e.g., vLLM or SGLang) when
    above their block-caching threshold on a cache-warm worker.
    """
    ordered = sorted(dict.fromkeys(int(i) for i in indices))
    return "\n\n".join(f"[Document {i + 1}]\n{chunks[i]}" for i in ordered)


@dataclass(frozen=True, slots=True)
class ProbeStep:
    """Telemetry emitted after each uncached oracle evaluation."""

    step: int
    indices: Tuple[int, ...]
    passed: bool
    score: float
    prefix_chunks_reused: int
    reused_tokens: int
    newly_prefilled_tokens: int
    elapsed_ms: float
    standalone: bool = False


@dataclass(slots=True)
class TokenStats:
    """Cumulative call and KV-prefix token accounting across a bisection run."""

    oracle_calls: int = 0
    standalone_calls: int = 0
    memo_hits: int = 0
    reused_prefix_tokens: int = 0
    newly_prefilled_tokens: int = 0
    trie_newly_prefilled_tokens: int = 0
    query_overhead_tokens: int = 0
    pure_prefix_calls: int = 0
    wall_time_ms: float = 0.0
    server_prompt_tokens: int = 0
    server_cached_tokens: int = 0

    @property
    def query_Overhead_tokens(self) -> int:
        return self.query_overhead_tokens

    @query_Overhead_tokens.setter
    def query_Overhead_tokens(self, value: int) -> None:
        self.query_overhead_tokens = int(value)


@dataclass(slots=True)
class BisectResult:
    """Certified 1-minimal context attribution / bisection report."""

    method: str
    indices: Tuple[int, ...]
    selected_chunks: List[str] = field(default_factory=list)
    all_witnesses: List[Tuple[int, ...]] = field(default_factory=list)
    empty_context_sufficient: bool = False
    standalone_sealed: bool = False
    standalone_mode: StandaloneMode = "none"
    seal_repaired: bool = False
    seal_deletions: int = 0
    stage1_candidates: int = 0
    stage2_pruned: int = 0
    oracle_calls: int = 0
    standalone_calls: int = 0
    memo_hits: int = 0
    reused_prefix_tokens: int = 0
    newly_prefilled_tokens: int = 0
    trie_newly_prefilled_tokens: int = 0
    pure_prefix_calls: int = 0
    wall_time_ms: float = 0.0
    server_prompt_tokens: int = 0
    server_cached_tokens: int = 0
    scores: Optional[List[float]] = None

    def __post_init__(self) -> None:
        if not self.all_witnesses:
            self.all_witnesses = [self.indices]

    @property
    def one_based_docs(self) -> Tuple[int, ...]:
        """1-based document numbers matching `[Document i]` headers."""
        return tuple(i + 1 for i in self.indices)

    @property
    def prefix_reuse_ratio(self) -> float:
        """Fraction of evaluated chunk tokens served from cached left prefixes."""
        total = self.reused_prefix_tokens + self.newly_prefilled_tokens
        return (self.reused_prefix_tokens / total) if total > 0 else 1.0

    def format_minimal_context(self, all_chunks: Optional[Sequence[str]] = None) -> str:
        """Render the minimal reproducing prompt preserving original `[Document i]` headers."""
        if all_chunks is not None:
            return format_indexed_chunks(all_chunks, self.indices)
        return "\n\n".join(
            f"[Document {doc_no}]\n{text}"
            for doc_no, text in zip(self.one_based_docs, self.selected_chunks)
        )

    def summary(self) -> str:
        """Return a concise human-readable multi-line report."""
        if self.empty_context_sufficient:
            headline = "Empty context sufficient (0 chunks needed — behavior holds without any chunks)"
        else:
            doc_labels = ", ".join(f"Doc {d}" for d in self.one_based_docs)
            headline = f"{len(self.indices)} minimal chunk(s): [{doc_labels}] (0-based: {list(self.indices)})"
        seal_tag = ""
        if self.standalone_mode == "recomputed":
            seal_tag = " [standalone-sealed: repaired]" if self.seal_repaired else " [standalone-sealed]"
        elif self.standalone_mode == "reused_memo":
            seal_tag = " [seal: reused memoized predicate]"
        call_detail = f"{self.oracle_calls}"
        if self.standalone_calls > 0:
            call_detail += f" ({self.standalone_calls} standalone)"
        lines = [
            f"[{self.method}]{seal_tag} {headline}",
            f"  Calls: {call_detail} (+{self.memo_hits} memo hits) | Time: {self.wall_time_ms:.1f} ms",
            (
                f"  KV prefix reuse: {self.reused_prefix_tokens:,} reused vs. "
                f"{self.newly_prefilled_tokens:,} newly prefilled ({self.prefix_reuse_ratio * 100:.1f}% saved)"
            ),
        ]
        if self.server_prompt_tokens > 0:
            pct = 100.0 * self.server_cached_tokens / max(1, self.server_prompt_tokens)
            lines.append(
                f"  API-reported cache: {self.server_cached_tokens:,} / {self.server_prompt_tokens:,} "
                f"prompt tokens cached ({pct:.1f}%)"
            )
        if len(self.all_witnesses) > 1:
            formatted = ["[" + ", ".join(f"Doc {i + 1}" for i in w) + "]" for w in self.all_witnesses]
            lines.append(f"  Distinct 1-minimal sets ({len(self.all_witnesses)}): {', '.join(formatted)}")
        return "\n".join(lines)
