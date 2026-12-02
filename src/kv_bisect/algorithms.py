"""Prefix-preserving right-first bisection, fixed-point polishing, standalone seal, and baselines."""

from __future__ import annotations

from collections import deque
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from .oracle import BaseOracle, FunctionOracle, StepCallback
from .types import BisectResult, SearchMode, StandaloneMode


def _resolve_standalone_flags(oracle: BaseOracle, standalone_seal: bool) -> Tuple[bool, StandaloneMode]:
    if not standalone_seal:
        return False, "none"
    if oracle.has_independent_standalone():
        return True, "recomputed"
    return False, "reused_memo"


def _build_result(
    oracle: BaseOracle,
    method: str,
    witness: Sequence[int],
    *,
    all_witnesses: Optional[List[Tuple[int, ...]]] = None,
    empty_sufficient: bool = False,
    standalone_seal: bool = False,
    seal_repaired: bool = False,
    seal_deletions: int = 0,
    stage1_candidates: int = 0,
    stage2_pruned: int = 0,
) -> BisectResult:
    w_tup = tuple(dict.fromkeys(int(i) for i in witness))
    selected = [oracle.chunks[i] for i in w_tup if 0 <= i < len(oracle.chunks)]
    sa_sealed, sa_mode = _resolve_standalone_flags(oracle, standalone_seal)
    return BisectResult(
        method=method,
        indices=w_tup,
        selected_chunks=selected,
        all_witnesses=all_witnesses if all_witnesses is not None else [w_tup],
        empty_context_sufficient=empty_sufficient,
        standalone_sealed=sa_sealed,
        standalone_mode=sa_mode,
        seal_repaired=seal_repaired,
        seal_deletions=seal_deletions,
        stage1_candidates=stage1_candidates,
        stage2_pruned=stage2_pruned,
        oracle_calls=oracle.stats.oracle_calls,
        standalone_calls=oracle.stats.standalone_calls,
        memo_hits=oracle.stats.memo_hits,
        reused_prefix_tokens=oracle.stats.reused_prefix_tokens,
        newly_prefilled_tokens=oracle.stats.newly_prefilled_tokens,
        trie_newly_prefilled_tokens=oracle.stats.trie_newly_prefilled_tokens,
        pure_prefix_calls=oracle.stats.pure_prefix_calls,
        wall_time_ms=oracle.stats.wall_time_ms,
        server_prompt_tokens=oracle.stats.server_prompt_tokens,
        server_cached_tokens=oracle.stats.server_cached_tokens,
    )


def polish_right_to_left(
    oracle: BaseOracle,
    candidate: Sequence[int],
    *,
    check_empty: bool = True,
) -> Tuple[List[int], int]:
    """Stage 2: Prune redundant chunks right-to-left, restarting on each deletion until 1-minimal."""
    current = list(dict.fromkeys(int(i) for i in candidate))
    pruned = 0
    if not current:
        return current, 0
    if len(current) == 1:
        if check_empty and oracle.certify(()):
            return [], 1
        return current, 0

    changed = True
    while changed and len(current) > 1:
        changed = False
        for pos in range(len(current) - 1, -1, -1):
            reduced = current[:pos] + current[pos + 1 :]
            if oracle.certify(reduced):
                current = reduced
                pruned += 1
                changed = True
                break
    if check_empty and len(current) == 1 and oracle.certify(()):
        return [], pruned + 1
    return current, pruned


def _peel_with_predicate(
    active: Sequence[int],
    pred: Callable[[Tuple[int, ...]], bool],
    mode: SearchMode,
) -> List[int]:
    """Right-first prefix-preserving MSMP extraction over `active` using `pred`."""
    if mode == "dnc":
        def _dnc(prefix_len: int, block: Sequence[int], tail: Tuple[int, ...]) -> List[int]:
            if len(block) == 1:
                return [int(block[0])]
            mid = len(block) // 2
            left_half = block[:mid]
            right_half = block[mid:]
            if pred(tuple(active[: prefix_len + mid]) + tail):
                return _dnc(prefix_len, left_half, tail)
            right_core = _dnc(prefix_len + mid, right_half, tail)
            merged_tail = tuple(right_core) + tail
            if pred(tuple(active[:prefix_len]) + merged_tail):
                return right_core
            left_core = _dnc(prefix_len, left_half, merged_tail)
            return left_core + right_core

        return _dnc(0, active, ())

    if mode not in ("bisection", "galloping", "fwd_exp"):
        raise ValueError(f"Unsupported mode={mode!r}. Choose from 'bisection', 'fwd_exp', 'dnc', 'galloping'.")

    tail: Tuple[int, ...] = ()
    upper = len(active)
    while True:
        if tail and (upper == 0 or pred(tail)):
            break
        low = 0
        high = upper
        if mode == "galloping":
            step = 1
            while True:
                probe_m = max(0, upper - step)
                if probe_m == 0:
                    low = 0
                    break
                if pred(tuple(active[:probe_m]) + tail):
                    high = probe_m
                    step *= 2
                else:
                    low = probe_m
                    break
        elif mode == "fwd_exp":
            probe_m = 1
            while probe_m < upper:
                if pred(tuple(active[:probe_m]) + tail):
                    high = probe_m
                    break
                low = probe_m
                probe_m = min(upper, probe_m * 2)

        while high - low > 1:
            mid = (low + high) // 2
            if pred(tuple(active[:mid]) + tail):
                high = mid
            else:
                low = mid
        tail = (int(active[high - 1]),) + tail
        upper = high - 1
    return list(tail)


def seal_standalone(
    oracle: BaseOracle,
    candidate: Sequence[int],
    active: Optional[Sequence[int]] = None,
    *,
    mode: SearchMode = "bisection",
    prechecked_empty: Optional[bool] = None,
) -> Optional[Tuple[List[int], int, bool]]:
    """Certify standalone empty-gate, standalone sufficiency (`Phi_sa(W) = 1`), and standalone 1-minimality.

    Returns `(sealed_witness, seal_deletions, seal_repaired)`, or `None` when `active` is a proper
    Stage-3 branch (`active != full_seq`) that itself fails standalone verification.
    """
    active_tup = oracle._full_seq if active is None else tuple(dict.fromkeys(int(i) for i in active))
    local_sa_memo: Dict[Tuple[int, ...], bool] = {}
    if prechecked_empty is not None:
        local_sa_memo[()] = bool(prechecked_empty)

    def check_sa(seq: Sequence[int]) -> bool:
        key = tuple(dict.fromkeys(int(i) for i in seq))
        if key not in local_sa_memo:
            local_sa_memo[key] = bool(oracle.verify_standalone(key))
        return local_sa_memo[key]

    if len(active_tup) == 0:
        if check_sa(()):
            return [], 0, False
        if active_tup == oracle._full_seq:
            raise ValueError("Empty context (`num_chunks == 0`) failed standalone verification.")
        return None

    # Stage-0 Standalone Empty Gate: if `()` passes standalone, empty context is unconditionally sufficient!
    if check_sa(()):
        was_nonempty = len(candidate) > 0
        return [], (1 if was_nonempty else 0), was_nonempty

    current = list(dict.fromkeys(int(i) for i in candidate))
    seal_deletions = 0
    seal_repaired = False

    # Step 1: Standalone Sufficiency Gate + O(r_sa log |active|) Dichotomy Recovery
    if not current or not check_sa(current):
        seal_repaired = True
        if not check_sa(active_tup):
            if active_tup == oracle._full_seq:
                raise ValueError(
                    "Full context failed standalone verification (`verify_standalone(full_seq) == False`)."
                )
            return None
        current = _peel_with_predicate(active_tup, check_sa, mode)

    # Step 2: Standalone Fixed-Point 1-Minimality Gate (`check_sa(())` is already False above)
    while len(current) > 1:
        dropped = False
        for pos in range(len(current) - 1, -1, -1):
            reduced = current[:pos] + current[pos + 1 :]
            if check_sa(reduced):
                current = reduced
                seal_deletions += 1
                dropped = True
                break
        if not dropped:
            break

    return current, seal_deletions, seal_repaired


def run_kv_bisect_on_subsequence(
    oracle: BaseOracle,
    active: Sequence[int],
    mode: SearchMode = "bisection",
    standalone_seal: bool = False,
) -> Optional[Tuple[List[int], int, int, int, bool]]:
    """Run Stages 0-2 (plus optional Post-Polish Standalone Seal) on an ordered subsequence `active`."""
    if mode not in ("bisection", "fwd_exp", "dnc", "galloping"):
        raise ValueError(f"Unsupported mode={mode!r}. Choose from 'bisection', 'fwd_exp', 'dnc', 'galloping'.")

    active_tup = tuple(dict.fromkeys(int(i) for i in active))
    if not active_tup:
        if standalone_seal:
            sealed = seal_standalone(oracle, [], active_tup, mode=mode)
            if sealed is None:
                return None
            w_sa, s_del, s_rep = sealed
            return w_sa, 0, s_del, s_del, s_rep
        if active_tup == oracle._full_seq and not oracle.certify(()):
            raise ValueError("Empty context (`num_chunks == 0`) failed verification.")
        return [], 0, 0, 0, False

    # Stage 0: Empty-Context Sufficiency Gate
    # Under `standalone_seal=True`, Stage 0 evaluates `()` directly on the standalone predicate
    # (0 context chunks => 0 chunk-prefix tokens, ensuring `empty_context_sufficient` matches Phi_sa(())).
    if standalone_seal:
        if oracle.verify_standalone(()):
            return [], 0, 0, 0, False
    else:
        if oracle.certify(()):
            return [], 0, 0, 0, False

    # Stage 1: Prefix-preserving right-first search
    core = _peel_with_predicate(active_tup, oracle.evaluate, mode)
    stage1_len = len(core)

    # Stage 2: Right-to-left fixed-point polishing (`()` was already checked in Stage 0)
    polished, pruned = polish_right_to_left(oracle, core, check_empty=False)

    # Post-Polish Standalone Seal
    if standalone_seal:
        sealed_res = seal_standalone(
            oracle,
            polished,
            active_tup,
            mode=mode,
            prechecked_empty=False,
        )
        if sealed_res is None:
            return None
        polished, seal_del, seal_rep = sealed_res
        return polished, stage1_len, pruned + seal_del, seal_del, seal_rep

    return polished, stage1_len, pruned, 0, False


def bisect(
    chunks: Optional[Sequence[str]] = None,
    check_fn: Optional[Callable[[str], bool]] = None,
    *,
    index_check_fn: Optional[Callable[[Tuple[int, ...]], bool]] = None,
    standalone_check_fn: Optional[Callable[[str], bool]] = None,
    standalone_index_check_fn: Optional[Callable[[Tuple[int, ...]], bool]] = None,
    oracle: Optional[BaseOracle] = None,
    mode: SearchMode = "bisection",
    find_all: bool = False,
    max_witnesses: int = 4,
    standalone_seal: bool = False,
    chunk_tokens: Optional[Sequence[int]] = None,
    query_tokens: int = 32,
    on_step: Optional[StepCallback] = None,
) -> BisectResult:
    """Find a certified 1-minimal subset of `chunks` reproducing `check_fn` while reusing KV prefixes.

    Example:
        >>> from kv_bisect import bisect
        >>> res = bisect(chunks, lambda ctx: "Geneva" in call_my_rag(ctx))
        >>> print(res.summary())
    """
    if isinstance(chunks, BaseOracle) and oracle is None and check_fn is None:
        oracle = chunks
        chunks = None
    elif isinstance(check_fn, BaseOracle) and oracle is None:
        oracle = check_fn
        check_fn = None

    if oracle is None:
        if chunks is None:
            raise ValueError("Provide `chunks` (and `check_fn`) or a pre-built `oracle`.")
        oracle = FunctionOracle(
            chunks,
            check_fn,
            index_check_fn=index_check_fn,
            standalone_check_fn=standalone_check_fn,
            standalone_index_check_fn=standalone_index_check_fn,
            chunk_tokens=chunk_tokens,
            query_tokens=query_tokens,
            on_step=on_step,
        )
    else:
        if on_step is not None:
            oracle.on_step = on_step
        oracle.reset_stats()

    if oracle.num_chunks == 0 and not find_all:
        if standalone_seal:
            if not oracle.verify_standalone(()):
                raise ValueError("Empty context (`num_chunks == 0`) failed standalone verification.")
        else:
            if not oracle.certify(()):
                raise ValueError("Empty context (`num_chunks == 0`) failed verification.")
        return _build_result(
            oracle,
            f"kv-bisect ({mode})",
            (),
            empty_sufficient=True,
            standalone_seal=standalone_seal,
        )

    if find_all:
        return enumerate_witnesses(
            oracle,
            max_witnesses=max_witnesses,
            mode=mode,
            standalone_seal=standalone_seal,
        )

    out = run_kv_bisect_on_subsequence(
        oracle,
        tuple(range(oracle.num_chunks)),
        mode=mode,
        standalone_seal=standalone_seal,
    )
    assert out is not None
    witness, s1_len, s2_del, seal_del, seal_rep = out
    return _build_result(
        oracle,
        f"kv-bisect ({mode})",
        witness,
        empty_sufficient=(len(witness) == 0),
        standalone_seal=standalone_seal,
        seal_repaired=seal_rep,
        seal_deletions=seal_del,
        stage1_candidates=s1_len,
        stage2_pruned=s2_del,
    )


def _minimal_hitting_sets(families: Sequence[Tuple[int, ...]]) -> List[Tuple[int, ...]]:
    """Generate minimal hitting sets ordered by `(|H|, -min(H))` to preserve longest left prefixes."""
    candidates: List[Set[int]] = [set()]
    for fam in families:
        next_cands: List[Set[int]] = []
        for h_set in candidates:
            if any(elem in h_set for elem in fam):
                next_cands.append(h_set)
            else:
                for elem in fam:
                    next_cands.append(h_set | {elem})
        next_cands.sort(key=len)
        minimal: List[Set[int]] = []
        for c_set in next_cands:
            if not any(m_set <= c_set for m_set in minimal):
                minimal.append(c_set)
        candidates = minimal

    tuples = [tuple(sorted(s)) for s in candidates if s]
    tuples.sort(key=lambda t: (len(t), -t[0], t))
    return tuples


def enumerate_witnesses(
    oracle: BaseOracle,
    *,
    max_witnesses: int = 4,
    mode: SearchMode = "bisection",
    standalone_seal: bool = False,
) -> BisectResult:
    """Stage 3: Enumerate distinct 1-minimal witnesses via right-biased minimal hitting sets."""
    if isinstance(max_witnesses, bool) or not isinstance(max_witnesses, int) or max_witnesses < 1:
        raise ValueError("max_witnesses must be a positive integer.")
    oracle.reset_stats()
    full_indices = tuple(range(oracle.num_chunks))
    first_out = run_kv_bisect_on_subsequence(
        oracle,
        full_indices,
        mode=mode,
        standalone_seal=standalone_seal,
    )
    assert first_out is not None
    first_w, s1_len, s2_del, total_seal_del, any_seal_rep = first_out
    if not first_w:
        return _build_result(
            oracle,
            f"kv-bisect-hs ({mode})",
            (),
            empty_sufficient=True,
            standalone_seal=standalone_seal,
            seal_repaired=any_seal_rep,
            seal_deletions=total_seal_del,
        )

    discovered: List[Tuple[int, ...]] = [tuple(first_w)]
    failed_cuts: List[Set[int]] = []

    while len(discovered) < max_witnesses:
        candidates = [
            h for h in _minimal_hitting_sets(discovered)
            if not any(f_set <= set(h) for f_set in failed_cuts)
        ]
        if not candidates:
            break
        found_next = False
        for h_cut in candidates:
            h_set = set(h_cut)
            active = tuple(i for i in full_indices if i not in h_set)
            if not active:
                failed_cuts.append(h_set)
                continue
            with oracle.active_branch_scope(active, standalone_seal=standalone_seal) as branch_ok:
                if not branch_ok:
                    failed_cuts.append(h_set)
                    continue
                next_out = run_kv_bisect_on_subsequence(
                    oracle,
                    active,
                    mode=mode,
                    standalone_seal=standalone_seal,
                )
            if next_out is None:
                failed_cuts.append(h_set)
                continue
            w_next, _, _, branch_s_del, branch_s_rep = next_out
            total_seal_del += branch_s_del
            any_seal_rep = any_seal_rep or branch_s_rep
            w_tup = tuple(w_next)
            if w_tup and w_tup not in discovered:
                discovered.append(w_tup)
                found_next = True
                break
            failed_cuts.append(h_set)
        if not found_next:
            break

    return _build_result(
        oracle,
        f"kv-bisect-hs ({mode})",
        discovered[0],
        all_witnesses=discovered,
        standalone_seal=standalone_seal,
        seal_repaired=any_seal_rep,
        seal_deletions=total_seal_del,
        stage1_candidates=s1_len,
        stage2_pruned=s2_del,
    )


# ---------------------------------------------------------------------------
# Pure-Python Reference Baselines (zero external dependencies)
# ---------------------------------------------------------------------------


def _stage0_empty_gate(oracle: BaseOracle, standalone_seal: bool) -> bool:
    if oracle.num_chunks == 0:
        ok = bool(oracle.verify_standalone(())) if standalone_seal else bool(oracle.certify(()))
        if not ok:
            raise ValueError("Empty context (`num_chunks == 0`) failed verification.")
        return True
    return bool(oracle.verify_standalone(())) if standalone_seal else bool(oracle.certify(()))


def _finalize_baseline(
    oracle: BaseOracle,
    method: str,
    candidate: Sequence[int],
    *,
    stage1_candidates: int,
    stage2_pruned: int,
    standalone_seal: bool,
    prechecked_empty: Optional[bool] = None,
) -> BisectResult:
    w_list = list(candidate)
    seal_del = 0
    seal_rep = False
    if standalone_seal and oracle.num_chunks > 0:
        sealed = seal_standalone(
            oracle,
            w_list,
            oracle._full_seq,
            mode="bisection",
            prechecked_empty=prechecked_empty,
        )
        assert sealed is not None
        w_list, seal_del, seal_rep = sealed
    return _build_result(
        oracle,
        method,
        w_list,
        empty_sufficient=(len(w_list) == 0),
        standalone_seal=standalone_seal,
        seal_repaired=seal_rep,
        seal_deletions=seal_del,
        stage1_candidates=stage1_candidates,
        stage2_pruned=stage2_pruned + seal_del,
    )


def full_loo(oracle: BaseOracle) -> BisectResult:
    """Naive single-pass Leave-One-Out (`N` complement probes; fails under backups & retractions)."""
    oracle.reset_stats()
    n = oracle.num_chunks
    if _stage0_empty_gate(oracle, standalone_seal=False):
        return _build_result(oracle, "full-loo", (), empty_sufficient=True)
    kept = [
        i for i in range(n)
        if not oracle.evaluate(tuple(j for j in range(n) if j != i))
    ]
    if not kept:
        kept = list(range(n))
    return _build_result(oracle, "full-loo", kept, stage1_candidates=len(kept))


def iterative_loo(oracle: BaseOracle, *, standalone_seal: bool = False) -> BisectResult:
    """Right-to-left iterative single-chunk deletion to fixed point (`O(N)` calls)."""
    oracle.reset_stats()
    n = oracle.num_chunks
    if _stage0_empty_gate(oracle, standalone_seal=standalone_seal):
        return _build_result(oracle, "iterative-loo", (), empty_sufficient=True, standalone_seal=standalone_seal)
    polished, pruned = polish_right_to_left(oracle, list(range(n)), check_empty=False)
    return _finalize_baseline(
        oracle, "iterative-loo", polished, stage1_candidates=n, stage2_pruned=pruned,
        standalone_seal=standalone_seal, prechecked_empty=False,
    )


def linear_prefix(oracle: BaseOracle, *, standalone_seal: bool = False) -> BisectResult:
    """Left-to-right prefix scan `(1..k)` followed by right-to-left polishing."""
    oracle.reset_stats()
    n = oracle.num_chunks
    if _stage0_empty_gate(oracle, standalone_seal=standalone_seal):
        return _build_result(oracle, "linear-prefix", (), empty_sufficient=True, standalone_seal=standalone_seal)
    prefix_k = n
    for k in range(1, n):
        if oracle.evaluate(tuple(range(k))):
            prefix_k = k
            break
    cand = list(range(prefix_k))
    polished, pruned = polish_right_to_left(oracle, cand, check_empty=False)
    return _finalize_baseline(
        oracle, "linear-prefix", polished, stage1_candidates=prefix_k, stage2_pruned=pruned,
        standalone_seal=standalone_seal, prechecked_empty=False,
    )


def ddmin(oracle: BaseOracle, *, standalone_seal: bool = False) -> BisectResult:
    """Classical granularity-doubling Delta Debugging (Zeller & Hildebrandt, 2002)."""
    oracle.reset_stats()
    if _stage0_empty_gate(oracle, standalone_seal=standalone_seal):
        return _build_result(oracle, "ddmin", (), empty_sufficient=True, standalone_seal=standalone_seal)

    current = list(range(oracle.num_chunks))
    granularity = 2
    while len(current) >= 2:
        n_cur = len(current)
        granularity = min(granularity, n_cur)
        subsets: List[List[int]] = []
        for idx in range(granularity):
            lo = (idx * n_cur) // granularity
            hi = ((idx + 1) * n_cur) // granularity
            subsets.append(current[lo:hi])

        reduced = False
        for part in subsets:
            if part and oracle.evaluate(part):
                current = part
                granularity = 2
                reduced = True
                break
        if reduced:
            continue

        for part in subsets:
            part_set = set(part)
            comp = [x for x in current if x not in part_set]
            if comp and oracle.evaluate(comp):
                current = comp
                granularity = max(granularity - 1, 2)
                reduced = True
                break
        if reduced:
            continue

        if granularity >= n_cur:
            break
        granularity = min(n_cur, granularity * 2)

    polished, pruned = polish_right_to_left(oracle, current, check_empty=False)
    return _finalize_baseline(
        oracle, "ddmin", polished, stage1_candidates=len(current), stage2_pruned=pruned,
        standalone_seal=standalone_seal, prechecked_empty=False,
    )


def fifo_jointcore(oracle: BaseOracle, *, standalone_seal: bool = False) -> BisectResult:
    """Left-first breadth-first block deletion + Stage-2 polishing (busts left KV prefixes)."""
    oracle.reset_stats()
    if _stage0_empty_gate(oracle, standalone_seal=standalone_seal):
        return _build_result(oracle, "fifo-jointcore", (), empty_sufficient=True, standalone_seal=standalone_seal)

    surviving = list(range(oracle.num_chunks))
    worklist: deque[List[int]] = deque([list(surviving)])
    while worklist:
        block = [x for x in worklist.popleft() if x in set(surviving)]
        if not block:
            continue
        b_set = set(block)
        without_block = [x for x in surviving if x not in b_set]
        if without_block and oracle.evaluate(without_block):
            surviving = without_block
        elif len(block) > 1:
            mid = len(block) // 2
            worklist.append(block[:mid])
            worklist.append(block[mid:])

    s1_len = len(surviving)
    polished, pruned = polish_right_to_left(oracle, surviving, check_empty=False)
    return _finalize_baseline(
        oracle, "fifo-jointcore", polished, stage1_candidates=s1_len, stage2_pruned=pruned,
        standalone_seal=standalone_seal, prechecked_empty=False,
    )


def right_dfs_jointcore(oracle: BaseOracle, *, standalone_seal: bool = False) -> BisectResult:
    """Right-first recursive block deletion + Stage-2 polishing (trace-dual to D&C kv-bisect)."""
    oracle.reset_stats()
    active = tuple(range(oracle.num_chunks))
    if _stage0_empty_gate(oracle, standalone_seal=standalone_seal):
        return _build_result(oracle, "right-dfs-jointcore", (), empty_sufficient=True, standalone_seal=standalone_seal)
    core = _peel_with_predicate(active, oracle.evaluate, "dnc")
    polished, pruned = polish_right_to_left(oracle, core, check_empty=False)
    return _finalize_baseline(
        oracle, "right-dfs-jointcore", polished, stage1_candidates=len(core), stage2_pruned=pruned,
        standalone_seal=standalone_seal, prechecked_empty=False,
    )
