"""Diagnose a fixed failure over ordered passage subsets using a bounded checker."""
from __future__ import annotations

from collections.abc import Callable
from itertools import combinations


def diagnose(
    count: int,
    observe: Callable[[tuple[int, ...]], bool],
    max_calls: int = 128,
    exact_limit: int = 8,
    *,
    search: str = "coverage",
    try_last_singleton: bool = False,
) -> dict:
    """Observe the original failure signature at most once per ordered subset.

    Indices are zero-based original positions. A clearing deletion only means that
    the checked signature was absent. In bounded mode witnesses require observed
    negative single deletions; they need not be globally inclusion-minimal for a
    nonmonotone checker. All statements refer to observations of this checker.
    """
    for name, value, minimum in (
        ("count", count, 0), ("max_calls", max_calls, 1), ("exact_limit", exact_limit, 0)
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if search not in ("coverage", "first"):
        raise ValueError("search must be 'coverage' or 'first'.")
    full = tuple(range(count))
    observed: dict[tuple[int, ...], bool] = {}

    def probe(indices: tuple[int, ...]) -> bool | None:
        if indices not in observed:
            if len(observed) >= max_calls:
                return None
            reproduced = observe(indices)
            if not isinstance(reproduced, bool):
                raise TypeError("observe must return a bool for the original failure signature.")
            observed[indices] = reproduced
        return observed[indices]

    full_reproduces = probe(full)
    empty_reproduces = probe(())
    exact_fits = count <= exact_limit and count < max_calls.bit_length()
    if full_reproduces:
        if search == "first":
            if empty_reproduces is False:
                # A singleton matching after an empty miss already has minimum size.
                if not (try_last_singleton and count > 1 and probe(full[-1:]) is True):
                    if count <= 8:
                        _reduce_one_at_a_time(full, probe)
                    else:
                        _reduce_blocks(full, probe)
        elif exact_fits:
            for size in range(1, count):
                for subset in combinations(full, size):
                    probe(subset)
        else:
            def probe_full_deletions(limit: int) -> None:
                for i in range(limit):
                    if probe(full[:i] + full[i + 1:]) is None:
                        break

            # Spend some probes on the full input even if witness search runs out.
            front = min(count, (max_calls - len(observed) + 3) // 4)
            probe_full_deletions(front)
            if empty_reproduces is False:
                _reduce_blocks(full, probe)
            probe_full_deletions(count)

    # Exact coverage can also occur accidentally on very small bounded cases.
    exhaustive = count < len(observed).bit_length() and len(observed) == (1 << count)
    witnesses: list[tuple[int, ...]] = []
    if full_reproduces and empty_reproduces:
        witnesses = [()]
    elif full_reproduces:
        passing = sorted((s for s, ok in observed.items() if ok), key=lambda s: (len(s), s))
        if exhaustive:
            minimal: list[frozenset[int]] = []
            for candidate in passing:
                members = frozenset(candidate)
                if not any(witness <= members for witness in minimal):
                    minimal.append(members)
                    witnesses.append(candidate)
        else:
            for candidate in passing:
                if len(candidate) < len(observed) and all(
                    observed.get(candidate[:i] + candidate[i + 1:]) is False
                    for i in range(len(candidate))
                ):
                    witnesses.append(candidate)

    full_deletions = []
    if full_reproduces:
        full_sum = count * (count - 1) // 2
        for subset, reproduced in observed.items():
            if len(subset) == count - 1:
                full_deletions.append({"index": full_sum - sum(subset), "reproduces": reproduced})
        full_deletions.sort(key=lambda row: row["index"])
    deletions_complete = len(full_deletions) == count
    incomplete = bool(full_reproduces and (not witnesses or (search == "coverage" and not deletions_complete)))
    if not full_reproduces:
        status = "full_not_reproduced"
    elif empty_reproduces:
        status = "empty_reproduces"
    elif incomplete:
        status = "budget_incomplete"
    else:
        status = "diagnosed"
    return {
        "search": search,
        "status": status,
        "original_count": count,
        "full_reproduces": full_reproduces,
        "empty_reproduces": empty_reproduces,
        "witnesses": [list(w) for w in witnesses],
        "witnesses_complete": bool(full_reproduces and (exhaustive or empty_reproduces)),
        "witness_guarantee": "inclusion_minimal" if exhaustive or empty_reproduces else "one_deletion_minimal",
        "full_deletions": full_deletions,
        "clearing_indices": [r["index"] for r in full_deletions if not r["reproduces"]],
        "full_deletions_complete": deletions_complete,
        "exhaustive": exhaustive,
        "calls": len(observed),
        "max_calls": max_calls,
        "budget_exhausted": incomplete and len(observed) == max_calls,
    }


def _reduce_one_at_a_time(current, probe):
    while current:
        for i in range(len(current)):
            trial = current[:i] + current[i + 1:]
            verdict = probe(trial)
            if verdict is None:
                return
            if verdict:
                current = trial
                break
        else:
            return


def _reduce_blocks(full, probe):
    """Drop blocks from the right first, then revisit single deletions after each success."""
    current = full
    block = max(1, len(current) // 2)
    while block:
        for start in reversed(range(0, len(current), block)):
            trial = current[:start] + current[start + block:]
            verdict = probe(trial)
            if verdict is None:
                return
            if verdict:
                current = trial
                block = min(block, max(1, len(current) // 2))
                break
        else:
            block //= 2
