import unittest
from itertools import product
from pathlib import Path

from examples.payoff.run import Rule, postgres, regret, stump
from examples.plan_recovery.run import read_blocks, workload


class Discovery(unittest.TestCase):
    def test_cut_may_not_separate_tied_readings(self):
        candidates = [Rule(0), Rule(1)] + [Rule(k, (0, 1), cut) for k in (0, 1) for cut in (0, 1)]
        for winners in product((0, 1), repeat=6):
            rows = [((0., i // 2), (w, 1 - w)) for i, w in enumerate(winners)]
            self.assertEqual(regret(stump(rows), rows), min(regret(r, rows) for r in candidates))

    def test_replication_requires_same_coordinates_and_direction_but_not_same_cut(self):
        rule = Rule(0, (1, 2), .2)
        self.assertTrue(rule.agrees(Rule(0, (1, 2), .3)))
        self.assertFalse(rule.agrees(Rule(1, (1, 2), .2)))
        self.assertFalse(rule.agrees(Rule(0, (1, 3), .2)))
        self.assertFalse(rule.agrees(Rule(0)))

    def test_transfer_uses_previous_count_but_next_cost_from_opposite_order(self):
        banks = read_blocks(Path("results") / "plan_recovery_measurements.txt")
        train, test, (_, hidden) = postgres(banks, 0, 0)
        for rows, bank, seed in ((train, banks[0], 0), (test, banks[1], 4)):
            trace = workload(bank, seed)
            counts = {events[0].error: n for n, events in bank.items()}
            self.assertEqual([(x[hidden], costs) for x, costs in rows],
                             [(counts[a.error], b.costs) for a, b in zip(trace, trace[1:])])
