"""Weighted enumeration and independently sampled Monte Carlo coups."""

from collections import Counter
from dataclasses import dataclass
from math import perm, sqrt
from random import Random

from .rules import POINT_VALUES, REFERENCE_PAYOUTS, banker_draws, deal, shoe_counts, tie_net_return


@dataclass(frozen=True, slots=True)
class Distribution:
    player: int
    banker: int
    ties: tuple[int, ...]

    @property
    def total(self) -> int:
        return self.player + self.banker + sum(self.ties)

    @property
    def probabilities(self) -> tuple[float, ...]:
        return tuple(count / self.total for count in self.ties)


def exact_distribution(counts: tuple[int, ...]) -> Distribution:
    """Count all ordered deals using card multiplicities and a six-draw denominator."""
    if len(counts) != 10 or any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("Expected ten non-negative integer card counts.")
    cards = sum(counts)
    if cards < 6:
        raise ValueError("At least six cards are required for an exact distribution.")

    remaining = list(counts)
    weights = [0] * 12
    unused_after_four = perm(cards - 4, 2)
    unused_after_five = cards - 5

    def accumulate(player: int, banker: int, weight: int) -> None:
        if player == banker:
            weights[player] += weight
        else:
            weights[10 if player > banker else 11] += weight

    def settle(player: int, banker: int, fourth_weight: int) -> None:
        if max(player, banker) >= 8:
            accumulate(player, banker, fourth_weight * unused_after_four)
        elif player <= 5:
            for third, choices in enumerate(remaining):
                if not choices:
                    continue
                player_total = (player + third) % 10
                fifth_weight = fourth_weight * choices
                if banker_draws(banker, third):
                    remaining[third] -= 1
                    for final, final_choices in enumerate(remaining):
                        if final_choices:
                            accumulate(player_total, (banker + final) % 10, fifth_weight * final_choices)
                    remaining[third] += 1
                else:
                    accumulate(player_total, banker, fifth_weight * unused_after_five)
        elif banker_draws(banker, None):
            for third, choices in enumerate(remaining):
                if choices:
                    accumulate(player, (banker + third) % 10, fourth_weight * choices * unused_after_five)
        else:
            accumulate(player, banker, fourth_weight * unused_after_four)

    for p1, first_choices in enumerate(remaining):
        if not first_choices:
            continue
        remaining[p1] -= 1
        for b1, second_choices in enumerate(remaining):
            if not second_choices:
                continue
            remaining[b1] -= 1
            first_pair_weight = first_choices * second_choices
            for p2, third_choices in enumerate(remaining):
                if not third_choices:
                    continue
                remaining[p2] -= 1
                third_weight = first_pair_weight * third_choices
                player = (p1 + p2) % 10
                for b2, fourth_choices in enumerate(remaining):
                    if not fourth_choices:
                        continue
                    remaining[b2] -= 1
                    settle(player, (b1 + b2) % 10, third_weight * fourth_choices)
                    remaining[b2] += 1
                remaining[p2] += 1
            remaining[b1] += 1
        remaining[p1] += 1

    distribution = Distribution(weights[10], weights[11], tuple(weights[:10]))
    if distribution.total != perm(cards, 6):
        raise RuntimeError("Enumeration did not conserve probability mass.")
    return distribution


def simulate(decks: int, hands: int, seed: int) -> Distribution:
    """Sample each coup from a fresh shoe with six distinct physical-card positions."""
    if type(hands) is not int or hands < 1:
        raise ValueError("Hands must be a positive integer.")
    population = tuple(value for value, copies in enumerate(shoe_counts(decks)) for _ in range(copies))
    rng = Random(seed)
    player, banker = 0, 0
    ties: Counter[int] = Counter()
    for _ in range(hands):
        coup = deal(iter(rng.sample(population, 6)).__next__)
        p, b = coup.player_total, coup.banker_total
        if p == b:
            ties[p] += 1
        elif p > b:
            player += 1
        else:
            banker += 1
    return Distribution(player, banker, tuple(ties[total] for total in POINT_VALUES))


def wilson_95(hits: int, trials: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for one binomial proportion."""
    if not 0 <= hits <= trials or trials <= 0:
        raise ValueError("Hit count must be between zero and a positive trial count.")
    z = 1.959963984540054
    probability = hits / trials
    scale = 1 + z * z / trials
    center = (probability + z * z / (2 * trials)) / scale
    margin = z * sqrt(probability * (1 - probability) / trials + z * z / (4 * trials * trials)) / scale
    return max(0.0, center - margin), min(1.0, center + margin)


def removal_effects(counts: tuple[int, ...], baseline: Distribution) -> list[list[float]]:
    """One-card removal effects in basis points of absolute probability."""
    baseline_probabilities = baseline.probabilities
    effects = []
    for value in POINT_VALUES:
        reduced = list(counts)
        reduced[value] -= 1
        modified = exact_distribution(tuple(reduced))
        effects.append([
            10_000 * (changed - original)
            for changed, original in zip(modified.probabilities, baseline_probabilities)
        ])
    return effects


def build_report(decks: int, hands: int, seeds: tuple[int, ...]) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply at least one seed and avoid duplicate seeds.")
    counts = shoe_counts(decks)
    exact = exact_distribution(counts)
    simulations = [simulate(decks, hands, seed) for seed in seeds]
    samples = sum(run.total for run in simulations)
    hits = [sum(run.ties[total] for run in simulations) for total in POINT_VALUES]
    rows = []
    for total, probability, payout in zip(POINT_VALUES, exact.probabilities, REFERENCE_PAYOUTS):
        lower, upper = wilson_95(hits[total], samples)
        rows.append({
            "total": total,
            "exact_probability": probability,
            "simulated_probability": hits[total] / samples,
            "lower_95": lower,
            "upper_95": upper,
            "net_return": tie_net_return(probability, payout),
            "net_payout": payout,
            "hits": hits[total],
        })

    draw_order = (2, 1, 3, 2, 2, 4)
    example = deal(iter(draw_order).__next__)
    return {
        "configuration": {"decks": decks, "hands_per_seed": hands, "seeds": seeds, "payouts": REFERENCE_PAYOUTS},
        "outcomes": {"player": exact.player / exact.total, "banker": exact.banker / exact.total,
                     "tie": sum(exact.ties) / exact.total},
        "ties": rows,
        "removal_effects_bp": removal_effects(counts, exact),
        "example": {"draw_order": draw_order, "player": example.player, "banker": example.banker,
                    "player_total": example.player_total, "banker_total": example.banker_total,
                    "tie_total": example.tie_total},
        "runs": [{"seed": seed, "hands": run.total, "player": run.player, "banker": run.banker, "ties": run.ties}
                 for seed, run in zip(seeds, simulations)],
    }