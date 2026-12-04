import json
from itertools import combinations

import unittest

from kv_bisect.rag_search import diagnose


class RagSearchTests(unittest.TestCase):
    def test_all_nonmonotone_truth_tables_with_full_failure(self):
        n = 3
        universe = tuple(range(n))
        subsets = [s for k in range(n+1) for s in combinations(universe, k)]
        for flags in range(1 << (len(subsets)-1)):
            reproducing = {s for i, s in enumerate(subsets[:-1]) if flags & (1 << i)} | {universe}
            expected = {s for s in reproducing if not any(set(t) < set(s) for t in reproducing)}
            calls = []

            def observe(s):
                assert isinstance(s, tuple) and s == tuple(sorted(set(s))) and s not in calls
                calls.append(s)
                return s in reproducing

            result = diagnose(n, observe, max_calls=8)
            assert result["exhaustive"] and result["witnesses_complete"]
            assert result["calls"] == len(calls) == len(subsets)
            assert {tuple(x) for x in result["witnesses"]} == expected
            assert result["clearing_indices"] == [
                i for i in universe if tuple(k for k in universe if k != i) not in reproducing
            ]
            assert result["full_deletions_complete"]
            assert result["witness_guarantee"] == "inclusion_minimal"
            assert json.loads(json.dumps(result)) == result


    def test_interchangeable_witnesses_need_not_have_single_clearing_deletion(self):
        result = diagnose(4, lambda s: 0 in s and 1 in s or 2 in s and 3 in s)
        assert result["witnesses"] == [[0, 1], [2, 3]]
        assert result["clearing_indices"] == []
        assert result["status"] == "diagnosed"


    def test_budgeted_nonmonotone_search_never_claims_unchecked_neighbors(self):
        for budget in (1, 2, 3, 4, 7, 12, 27, 64):
            self._check_budget(budget)

    def _check_budget(self, budget):
        n = 14
        calls = {}

        def observe(s):
            assert s not in calls and len(calls) < budget
            calls[s] = (3 in s and (2 not in s or 5 in s)) or (8 in s and 11 in s)
            return calls[s]

        result = diagnose(n, observe, max_calls=budget)
        assert result["calls"] == len(calls) <= budget
        assert not result["exhaustive"] and not result["witnesses_complete"]
        assert result["witness_guarantee"] == "one_deletion_minimal"
        for witness in result["witnesses"]:
            w = tuple(witness)
            assert calls[w]
            assert all(calls[w[:i]+w[i+1:]] is False for i in range(len(w)))
        for entry in result["full_deletions"]:
            assert calls[tuple(k for k in range(n) if k != entry["index"])] is entry["reproduces"]
        if budget == 1:
            assert result["empty_reproduces"] is None
            assert result["witnesses"] == [] and result["budget_exhausted"]
        if budget == 64:
            assert result["status"] == "diagnosed"
            assert result["witnesses"] and result["full_deletions_complete"]


    def test_empty_can_reproduce_even_if_full_does_not(self):
        checked = []

        def observe(s):
            checked.append(s)
            return not s

        result = diagnose(20, observe)
        assert result["status"] == "full_not_reproduced"
        assert result["empty_reproduces"] is True
        assert checked == [tuple(range(20)), ()]
        assert result["witnesses"] == [] and result["clearing_indices"] == []


    def test_empty_witness_does_not_imply_all_other_subsets_reproduce(self):
        r = diagnose(20, lambda s: len(s) in (0, 20), max_calls=3)
        assert r["status"] == "empty_reproduces"
        assert r["witnesses"] == [[]] and r["witnesses_complete"]
        assert r["clearing_indices"] == [0]
        assert r["budget_exhausted"] and not r["full_deletions_complete"]


    def test_empty_input_is_verified_once(self):
        r = diagnose(0, lambda s: s == (), max_calls=1)
        assert r["witnesses"] == [[]] and r["calls"] == 1
        assert r["exhaustive"] and r["full_deletions_complete"]


    def test_checker_failure_propagates_and_invalid_types_are_not_coerced(self):
        def observe(s):
            if s:
                return True
            raise RuntimeError("checker unavailable")

        with self.assertRaisesRegex(RuntimeError, "checker unavailable"):
            diagnose(3, observe)
        for value in (None, 1, "healthy"):
            with self.assertRaisesRegex(TypeError, "bool"):
                diagnose(1, lambda _: value)
        for args in ((True, 3, 1), (4, 0, 4), (4, 3, -1)):
            with self.assertRaises(ValueError):
                diagnose(args[0], observe, args[1], args[2])
