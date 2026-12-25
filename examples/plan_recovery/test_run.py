import unittest

from kepler import audit
from live import check_space
from run import Event, remember, score, workload


def binding(left, right):
    return "key", {"results": [[{"duration_ms": t} for t in group] for group in (left, right)]}


def event(winner, costs=(1., 3.)):
    return Event(0, 1, 0, winner, (2., 7.), costs)


class PlanRecovery(unittest.TestCase):
    def test_live_space_check_counts_reloads_including_returns_not_distinct_counts(self):
        with self.assertRaisesRegex(OSError, "600 bytes"):
            check_space([1, 1, 2, 2, 1], relation_bytes=100, free=599)
        check_space([1, 1, 2, 2, 1], relation_bytes=100, free=600)

    def test_reversals_need_separated_repetitions_in_both_directions(self):
        bindings = [binding([1, 2], [5, 6]), binding([4, 8], [1, 4])]
        self.assertEqual(audit(bindings, [0, 1])["reversing_pairs"], 0)
        bindings.append(binding([4, 8], [1, 2]))
        row = audit(bindings, [0, 1])
        self.assertEqual((row["reversing_pairs"], row["twofold_pairs"]), (1, 0))
        bindings.append(binding([5, 6], [1, 2]))
        self.assertEqual(audit(bindings, [0, 1])["twofold_pairs"], 1)

    def test_timeouts_and_unreplicated_wins_cannot_reverse_a_pair(self):
        censored = binding([7, 8], [1, 2])
        censored[1]["results"][1].append({"timed_out": True})
        row = audit([binding([1, 2], [5, 6]), censored, binding([7], [1, 2]),
                     ("timeout", {"results": {"default_timed_out": True}})], [0, 1])
        self.assertEqual(row["reversing_pairs"], 0)
        self.assertEqual((row["default_timeout"], row["censored_plan_bindings"],
                          row["single_measurement"]), (1, 1, 1))

    def test_lag_counts_unrecovered_intervals_including_the_last(self):
        trace = [event(w) for w in (0, 1, 0, 0, 1, 1, 0, 0, 1)]
        # Ignore first visits. The four returns wait 2 (miss), 0, 1, 1 (miss).
        self.assertEqual(score(trace, "101111100", "0" * len(trace))[5:8], (1., 2, 4))

    def test_shadow_work_is_paid_only_for_the_other_plan(self):
        trace = [event(w) for w in (0, 1, 0)]
        self.assertEqual(score(trace, "011", "101")[:3], (2, 3., 7 / 3))

    def test_cache_uses_only_the_first_paid_pair_and_only_after_the_request(self):
        trace = [event(0), event(1, (4., 2.)), event(1, (6., 1.)), event(0)]
        self.assertEqual(remember(trace, [5, 6, 5, 6]), ("1010", "1100"))

    def test_each_permutation_consumes_the_whole_bank_without_reordering_repeats(self):
        bank = {k: [(k, i) for i in range(128)] for k in (1, 2, 4)}
        for seed in (0, 1):
            trace = workload(bank, seed)
            self.assertEqual(trace, workload(dict(reversed(bank.items())), seed))
            for k in bank:
                self.assertEqual([e for e in trace if e[0] == k], bank[k])
