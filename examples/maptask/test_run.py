from collections import Counter
import unittest

import numpy as np

from run import Run, events, features, maps, matched_pairs, predict, rotated, runs


class SpeechReplay(unittest.TestCase):
    def test_gap_requires_an_explicit_boundary_and_an_idle_partner(self):
        own = runs("""<root>
            <tu start="0" end="0.1">one</tu>
            <tu start="0.1001" end="0.2">two</tu>
            <noi/><tu start="0.3" end="0.4">three</tu>
            <sil/><tu start="0.6" end="0.7">four</tu>
        </root>""", Counter())
        other = [Run(3000, 3000, 5000, "x", True), Run(9000, 9000, 9500, "y", True)]
        self.assertEqual(len(own), 3)
        self.assertEqual(list(events(own, other, Counter())), [(own[1], other[0], 1)])
        other[1].start = own[2].start
        self.assertEqual(list(events(own, other, Counter())), [])

    def test_future_start_and_audio_change_label_not_forecast(self):
        own = [Run(t, t, t + 8, "x", True) for t in (0, 20, 40, 60)]
        audio = np.arange(160).reshape(-1, 2)

        def replay(t, audio):
            partner = [Run(t, t, t + 4, "y", True)]
            rows, y = zip(*features(own, partner, audio, 0, Counter()))
            return rows, y, predict(rows, np.array(y))

        rows, before, p = replay(52, audio)
        audio[48:] = 0
        changed, after, q = replay(72, audio)
        self.assertNotEqual(before[2], after[2])
        self.assertEqual(rows[:3], changed[:3])
        for key in "WTPAB":
            np.testing.assert_array_equal(p[key][:3], q[key][:3])

    def test_rank_pairs_do_not_cross_dialogues_or_role_word_keys(self):
        pairs, wins = matched_pairs(["d", "d", "d", "d", "e"], [1, 1, 1, 2, 1],
                                   [0, 1, 1, 0, 0], [0.4, 0.4, 0.6, 0.9, 0.1])
        self.assertEqual(pairs, {"d": 2})
        self.assertEqual(wins, {"d": 1.5})

    def test_map_state_is_causal_and_resets_per_series(self):
        a = [f"a {x * x % 7} {x % 3}" for x in range(30)]
        b = [f"b {x % 5} {x * x % 11}" for x in range(30)]
        def flat(text):
            return np.array([np.r_[scalar, state] for scalar, state in maps("\n".join(text))])

        full = flat(a + b)
        np.testing.assert_array_equal(flat(a[:12]), full[:12])
        np.testing.assert_array_equal(flat(b), full[30:])
        self.assertTrue(np.isnan(full[30, [1, 3, 4, 5, 6, 7, 8, 9]]).all())

    def test_rotation_keeps_cold_start_and_stays_in_series(self):
        rows = [{"s": i} for i in range(7)]
        self.assertEqual(rotated(rows, "s"), [0, 4, 5, 6, 1, 2, 3])
        self.assertEqual(rotated(rows[:1], "s"), [0])
