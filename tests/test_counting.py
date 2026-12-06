from math import isclose
import unittest

from baccarat_lab.conditional import conditional_examples
from baccarat_lab.counting import COUNT_TAGS, TRIGGERS, backtest, side_signals
from baccarat_lab.rules import CARDS_PER_DECK


class CountingTests(unittest.TestCase):
    def test_historical_counts_are_balanced_at_the_start_of_a_shoe(self):
        self.assertEqual(len(COUNT_TAGS), 10)
        self.assertEqual(TRIGGERS, (7, 7, 6, 7, 7, 7, 7, 4, 6, 6))
        for tags in COUNT_TAGS:
            self.assertEqual(sum(multiplicity * tag for multiplicity, tag in zip(CARDS_PER_DECK, tags)), 0)

    def test_true_count_boundary_is_inclusive(self):
        counts = [0] * 10
        counts[7] = 4
        self.assertIn(7, side_signals(counts, 52))
        self.assertNotIn(7, side_signals(counts, 53))
        self.assertEqual(side_signals([0] * 10, 416), ())

    def test_side_and_main_wager_exposure_reconcile(self):
        report = backtest(20, 851)
        count = report["counts"]
        self.assertGreater(count["triggered_coups"], 0)
        self.assertLessEqual(count["side_hits"], count["triggered_coups"])
        self.assertEqual(count["side_wagers"], sum(row["signals"] for row in report["by_tie"]))
        ratios = {row["base_ratio"]: row for row in report["sensitivity"]}
        reference = ratios[0]
        main = report["controls"]["triggered_banker"]
        self.assertEqual(reference["stake_units"], count["side_wagers"])
        self.assertEqual(main["stake_units"], count["triggered_coups"])
        for ratio, row in ratios.items():
            with self.subTest(ratio=ratio):
                self.assertEqual(row["stake_units"], reference["stake_units"] + ratio * main["stake_units"])
                self.assertTrue(isclose(row["net_units"], reference["net_units"] + ratio * main["net_units"],
                                        rel_tol=1e-12, abs_tol=1e-12))
                self.assertLessEqual(row["lower_95"], row["roi"])
                self.assertLessEqual(row["roi"], row["upper_95"])

    def test_backtest_is_reproducible(self):
        report = backtest(12, 91012)
        self.assertEqual(report, backtest(12, 91012))
        self.assertNotEqual(report["counts"], backtest(12, 91013)["counts"])

    def test_default_tracks_the_archived_eight_totals(self):
        result = backtest(8, 92)
        self.assertEqual(result["configuration"]["active_totals"], (7, 6, 0, 8, 9, 5, 4, 2))
        self.assertEqual([row["signals"] for row in result["by_tie"] if not row["active"]], [0, 0])

    def test_visible_burn_retains_determinism(self):
        plain = backtest(8, 177)
        burned = backtest(8, 177, visible_burn=True)
        self.assertEqual(burned, backtest(8, 177, visible_burn=True))
        self.assertLess(burned["counts"]["coups"], plain["counts"]["coups"])
        self.assertIn("additional visible cards", burned["configuration"]["burn_policy"])

    def test_fixed_shoe_examples_show_what_the_signal_estimates(self):
        example = conditional_examples()
        first, second = example["states"]
        self.assertEqual(example["threshold"], 4)
        self.assertEqual(example["total"], 7)
        self.assertEqual((first["shoe"], first["coup"], first["remaining_cards"]), (1, 23, 308))
        self.assertAlmostEqual(first["probability"], 0.02219525830774499)
        self.assertGreater(first["side_net_return"], 0)
        self.assertLess(second["side_net_return"], 0)
        for state in (first, second):
            self.assertGreaterEqual(state["true_count"], example["threshold"])
            self.assertEqual(sum(state["remaining_counts"]), state["remaining_cards"])
            history = state["previous_coup"]
            self.assertLess(52 * history["running_count_before"] / history["remaining_before"], example["threshold"])
            self.assertEqual(sum(example["tags"][card] for card in history["point_values"]),
                             history["running_count_after"] - history["running_count_before"])