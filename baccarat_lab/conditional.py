"""Exact probabilities at two deterministic, observable shoe states."""

from random import Random

from .analysis import exact_distribution
from .counting import COUNT_TAGS, TRIGGERS
from .rules import REFERENCE_PAYOUTS, deal, shoe_counts, tie_net_return

EXAMPLE_SEED = 271828
EXAMPLE_TOTAL = 7
EXAMPLE_CUT = 52


def conditional_examples() -> dict:
    """Take the first trigger from each of the first two qualifying example shoes."""
    total = EXAMPLE_TOTAL
    rng = Random(EXAMPLE_SEED)
    initial_counts = shoe_counts(8)
    full_shoe = [value for value, copies in enumerate(initial_counts) for _ in range(copies)]
    fresh = exact_distribution(initial_counts).probabilities[total]
    payout = REFERENCE_PAYOUTS[total]
    tags = COUNT_TAGS[total]
    threshold = TRIGGERS[total]
    states = []
    for shoe_number in range(1, 257):
        shoe = full_shoe.copy()
        rng.shuffle(shoe)
        counts = list(initial_counts)
        running = 0
        coup_number = 1
        previous = None
        while len(shoe) > EXAMPLE_CUT:
            remaining = len(shoe)
            if running * 52 >= threshold * remaining:
                distribution = exact_distribution(tuple(counts))
                probability = distribution.probabilities[total]
                banker_net = (0.95 * distribution.banker - distribution.player) / distribution.total
                states.append({
                    "shoe": shoe_number,
                    "coup": coup_number,
                    "remaining_cards": remaining,
                    "remaining_counts": counts,
                    "running_count": running,
                    "true_count": running * 52 / remaining,
                    "probability": probability,
                    "side_net_return": tie_net_return(probability, payout),
                    "banker_net_return": banker_net,
                    "combined_net_return_1_to_1": (tie_net_return(probability, payout) + banker_net) / 2,
                    "previous_coup": previous,
                })
                break

            played = []

            def draw() -> int:
                value = shoe.pop()
                played.append(value)
                return value

            deal(draw)
            before = running
            for value in played:
                counts[value] -= 1
                running += tags[value]
            previous = {"point_values": played, "running_count_before": before,
                        "running_count_after": running, "remaining_before": remaining}
            coup_number += 1
        if len(states) == 2:
            break

    if len(states) != 2:
        raise RuntimeError("The fixed example stream did not produce two qualifying shoes.")
    return {
        "seed": EXAMPLE_SEED,
        "cut_cards": EXAMPLE_CUT,
        "total": total,
        "threshold": threshold,
        "net_payout": payout,
        "tags": tags,
        "fresh_probability": fresh,
        "fresh_net_return": tie_net_return(fresh, payout),
        "break_even_probability": 1 / (payout + 1),
        "states": states,
    }