from collections import Counter
from itertools import permutations
from math import perm
import unittest

from baccarat_lab.analysis import exact_distribution, simulate, wilson_95
from baccarat_lab.rules import REFERENCE_PAYOUTS, banker_draws, deal, shoe_counts, tie_net_return


# Independent exhaustive reference for eight decks, on the P(416, 6) denominator.
# https://wizardofodds.com/games/baccarat/side-bets/egalite/
REFERENCE_TIES = (
    28_979_901_420_544,
    20_499_217_668_352,
    20_006_606_104_576,
    22_250_510_129_408,
    36_294_133_463_040,
    39_684_046_743_808,
    96_170_001_308_416,
    101_717_538_899_968,
    54_879_416_675_072,
    55_146_054_060_032,
)


class RuleTests(unittest.TestCase):
    def test_order_and_natural_end_the_coup(self):
        coup = deal(iter((4, 9, 4, 9)).__next__)
        self.assertEqual((coup.player, coup.banker), ((4, 4), (9, 9)))
        self.assertEqual(coup.tie_total, 8)

    def test_banker_natural_blocks_a_player_draw(self):
        coup = deal(iter((1, 4, 2, 5)).__next__)
        self.assertEqual(coup.player, (1, 2))
        self.assertEqual(coup.banker_total, 9)
        self.assertIsNone(coup.tie_total)

    def test_banker_draws_when_player_stands(self):
        coup = deal(iter((3, 1, 3, 4, 1)).__next__)
        self.assertEqual((coup.player, coup.banker), ((3, 3), (1, 4, 1)))
        self.assertEqual(coup.tie_total, 6)

    def test_banker_stands_on_three_when_player_draws_eight(self):
        coup = deal(iter((0, 1, 5, 2, 8)).__next__)
        self.assertEqual((coup.player, coup.banker), ((0, 5, 8), (1, 2)))
        self.assertEqual(coup.tie_total, 3)

    def test_complete_banker_table(self):
        tableau = (
            "1111111111", "1111111111", "1111111111", "1111111101",
            "0011111100", "0000111100", "0000001100", "0000000000",
        )
        for banker, row in enumerate(tableau):
            with self.subTest(banker=banker):
                self.assertEqual(tuple(banker_draws(banker, third) for third in range(10)),
                                 tuple(value == "1" for value in row))
                self.assertEqual(banker_draws(banker, None), banker <= 5)

    def test_zero_third_card_is_not_a_standing_player(self):
        coup = deal(iter((1, 1, 2, 3, 0)).__next__)
        self.assertEqual(coup.player, (1, 2, 0))
        self.assertEqual(coup.banker, (1, 3))

    def test_replay_deals_exactly_six_cards(self):
        coup = deal(iter((2, 1, 3, 2, 2, 4)).__next__)
        self.assertEqual((coup.player, coup.banker), ((2, 3, 2), (1, 2, 4)))
        self.assertEqual(coup.tie_total, 7)


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exact = exact_distribution(shoe_counts(8))

    def test_published_eight_deck_reference(self):
        self.assertEqual(self.exact.ties, REFERENCE_TIES)
        self.assertEqual(self.exact.total, perm(416, 6))
        self.assertEqual(self.exact.player, 2_230_518_282_592_256)
        self.assertEqual(self.exact.banker, 2_292_252_566_437_888)

    def test_small_composition_matches_physical_deal_permutations(self):
        small_shoe = (2, 1, 3, 2, 2, 4, 0)
        counts = tuple(small_shoe.count(value) for value in range(10))
        outcomes = Counter()
        for cards in permutations(small_shoe, 6):
            coup = deal(iter(cards).__next__)
            if coup.tie_total is not None:
                outcomes[coup.tie_total] += 1
            else:
                outcomes["player" if coup.player_total > coup.banker_total else "banker"] += 1

        distribution = exact_distribution(counts)
        self.assertEqual(distribution.ties, tuple(outcomes[total] for total in range(10)))
        self.assertEqual(distribution.player, outcomes["player"])
        self.assertEqual(distribution.banker, outcomes["banker"])

    def test_invalid_small_shoe_and_decks(self):
        for counts in ((1,) * 9, (1,) * 5 + (0,) * 5, (-1,) + (2,) * 9):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                exact_distribution(counts)
        for decks in (False, 0, -1):
            with self.subTest(decks=decks), self.assertRaises(ValueError):
                shoe_counts(decks)

    def test_repeatable_seed_and_conservation(self):
        run = simulate(decks=8, hands=1000, seed=1729)
        self.assertEqual(run, simulate(decks=8, hands=1000, seed=1729))
        self.assertNotEqual(run, simulate(decks=8, hands=1000, seed=1730))
        self.assertEqual(run.total, 1000)

    def test_probabilities_and_net_payout(self):
        probabilities = self.exact.probabilities
        self.assertAlmostEqual(sum(probabilities), 0.09515596802364019)
        self.assertAlmostEqual(tie_net_return(1 / 46, 45), 0)
        self.assertTrue(all(tie_net_return(p, payout) < 0 for p, payout in zip(probabilities, REFERENCE_PAYOUTS)))

    def test_removing_one_seven_changes_exact_distribution(self):
        counts = list(shoe_counts(8))
        counts[7] -= 1
        removed = exact_distribution(tuple(counts))
        self.assertEqual(removed.total, perm(415, 6))
        self.assertLess(removed.probabilities[7], self.exact.probabilities[7])

    def test_wilson_interval_at_boundaries(self):
        lower, upper = wilson_95(0, 100)
        self.assertAlmostEqual(lower, 0)
        self.assertAlmostEqual(upper, 0.0369935, places=6)
        lower, upper = wilson_95(100, 100)
        self.assertAlmostEqual(lower, 1 - 0.0369935, places=6)
        self.assertAlmostEqual(upper, 1)
        with self.assertRaises(ValueError):
            wilson_95(11, 10)