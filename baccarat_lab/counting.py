"""Offline replay of the archived point-count signals on sequential eight-deck shoes."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import fsum, isfinite, sqrt
from random import Random
from statistics import NormalDist

from .rules import POINT_VALUES, REFERENCE_PAYOUTS, deal, shoe_counts


# Original tables in commit 53643af, indexed by tie total, then card point value.
# 10, jack, queen and king have the same tag for every tie total.
COUNT_TAGS = (
    (-3,  2,  2,  2,  2,  1,  1,  0,  1,  1),
    (-1, -6,  2,  2,  2,  2,  1,  1,  0,  0),
    (-1, -1, -6,  2,  2,  2,  2,  1,  2,  0),
    (-1, -1, -1, -6,  2,  2,  3,  3,  0,  2),
    ( 0, -1,  0,  0, -6,  1,  2,  2,  2,  0),
    ( 0,  0, -1, -1,  0, -6,  2,  2,  2,  2),
    ( 1,  0,  0,  0,  0,  0, -7,  1,  1,  1),
    ( 1,  1,  0,  0,  0,  0,  0, -8,  2,  1),
    ( 1,  1,  1,  0,  0,  0,  0,  0, -7,  1),
    ( 1,  1,  1,  1,  0,  0,  0,  0,  1, -8),
)
TRIGGERS = (7, 7, 6, 7, 7, 7, 7, 4, 6, 6)
HISTORICAL_ACTIVE_TOTALS = (7, 6, 0, 8, 9, 5, 4, 2)
DEFAULT_BASE_RATIOS = (0, 1, 2, 5, 10)
DEFAULT_SEED = 20261206
DEFAULT_SHOES = 20_000
DECKS = 8
CARDS_PER_DECK = 52
BANKER_COMMISSION = .05
TICKS_PER_UNIT = 20  # The commission is exactly one tick per unit won.
BANKER_WIN_TICKS = 19
FLAT_TIE_NET_PAYOUT = 9
BACKGROUND_FRACTION = .4
Z_95 = NormalDist().inv_cdf(.975)

_FULL_SHOE = tuple(card for card, count in enumerate(shoe_counts(DECKS)) for _ in range(count))
_TAGS_BY_CARD = tuple(zip(*COUNT_TAGS))
_MIN_COUNTS = tuple(
    tuple((trigger * remaining + CARDS_PER_DECK - 1) // CARDS_PER_DECK for trigger in TRIGGERS)
    for remaining in range(len(_FULL_SHOE) + 1)
)


@dataclass(frozen=True, slots=True)
class _ShoeSummary:
    coups: int
    triggered_coups: int
    signals: tuple[int, ...]
    hits: tuple[int, ...]
    ties: tuple[int, ...]
    banker_ticks: int
    triggered_banker_ticks: int


def side_signals(
    running_counts: Sequence[int], remaining_cards: int, active_totals: Sequence[int] = POINT_VALUES,
) -> tuple[int, ...]:
    """Return the tie totals whose pre-deal true counts reach their archived thresholds."""
    if not isinstance(remaining_cards, int) or isinstance(remaining_cards, bool) or not 0 < remaining_cards <= len(_FULL_SHOE):
        raise ValueError("The number of remaining cards must be between 1 and 416.")
    minimum_counts = _MIN_COUNTS[remaining_cards]
    return tuple(total for total in active_totals if running_counts[total] >= minimum_counts[total])


@lru_cache(maxsize=8192)
def _count_change(card_points: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(map(sum, zip(*(_TAGS_BY_CARD[card] for card in card_points))))


def _simulate_shoe(
    rng: Random, cut_mean: int, cut_sd: float, active_totals: Sequence[int], visible_burn: bool,
) -> _ShoeSummary:
    shoe = list(_FULL_SHOE)
    rng.shuffle(shoe)
    cut = round(max(6, min(len(shoe) - 1, rng.normalvariate(cut_mean, cut_sd))))
    draw = shoe.pop
    counts = [0] * len(POINT_VALUES)
    if visible_burn:
        indicator = draw()
        burned = (indicator,) + tuple(draw() for _ in range(indicator or 10))
        counts = list(_count_change(burned))
    signals = [0] * len(POINT_VALUES)
    hits = [0] * len(POINT_VALUES)
    ties = [0] * len(POINT_VALUES)
    coups = triggered_coups = banker_ticks = triggered_banker_ticks = 0

    while (remaining := len(shoe)) > cut:
        active = side_signals(counts, remaining, active_totals)
        coup = deal(draw)
        player, banker = coup.player_total, coup.banker_total
        banker_result_ticks = BANKER_WIN_TICKS if banker > player else -TICKS_PER_UNIT if player > banker else 0
        banker_ticks += banker_result_ticks
        coups += 1
        if player == banker:
            ties[player] += 1

        if active:
            triggered_coups += 1
            triggered_banker_ticks += banker_result_ticks
            for total in active:
                signals[total] += 1
            if player == banker and player in active:
                hits[player] += 1

        change = _count_change(tuple(sorted(coup.player + coup.banker)))
        counts = [old + delta for old, delta in zip(counts, change)]

    return _ShoeSummary(coups, triggered_coups, tuple(signals), tuple(hits), tuple(ties),
                        banker_ticks, triggered_banker_ticks)


def _roi(samples: list[tuple[float, float]]) -> dict:
    stake = fsum(stakes for stakes, _ in samples)
    net = fsum(net_units for _, net_units in samples)
    ratio = net / stake if stake else None
    lower = upper = None
    if ratio is not None and len(samples) > 1:
        # Linearize the ratio of sums using the residual net minus ROI times stake.
        residual_squares = fsum((profit - ratio * wager) ** 2 for wager, profit in samples)
        se = sqrt(residual_squares * len(samples) / (len(samples) - 1)) / stake
        lower = ratio - Z_95 * se
        upper = ratio + Z_95 * se
    return {"stake_units": stake, "net_units": net, "roi": ratio,
            "lower_95": lower, "upper_95": upper}


def backtest(
    shoes: int = DEFAULT_SHOES,
    seed: int = DEFAULT_SEED,
    base_ratios: Sequence[float] = DEFAULT_BASE_RATIOS,
    *,
    cut_mean: int = 52,
    cut_sd: float = 3,
    active_totals: Sequence[int] = HISTORICAL_ACTIVE_TOTALS,
    visible_burn: bool = False,
) -> dict:
    """Backtest fixed unit stakes and compare base stakes on the same simulated coups."""
    if not isinstance(shoes, int) or isinstance(shoes, bool) or shoes < 1:
        raise ValueError("Shoes must be a positive integer.")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("Seed must be an integer.")
    if not isinstance(cut_mean, int) or isinstance(cut_mean, bool) or not 6 <= cut_mean < len(_FULL_SHOE):
        raise ValueError("Mean cut must be an integer from 6 to 415 cards.")
    if not isinstance(cut_sd, (int, float)) or isinstance(cut_sd, bool) or not isfinite(cut_sd) or cut_sd < 0:
        raise ValueError("Cut standard deviation must be finite and nonnegative.")
    if not base_ratios or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                              or not isfinite(value) or value < 0 for value in base_ratios):
        raise ValueError("Supply at least one finite, nonnegative base ratio.")
    if (not active_totals or any(type(total) is not int or total not in POINT_VALUES for total in active_totals)
            or len(set(active_totals)) != len(active_totals)):
        raise ValueError("Supply distinct active tie totals from 0 to 9.")

    base_ratios = tuple(int(value) if value == int(value) else value for value in base_ratios)
    rng = Random(seed)
    records = [_simulate_shoe(rng, cut_mean, cut_sd, active_totals, visible_burn) for _ in range(shoes)]
    coups = sum(row.coups for row in records)
    triggered_coups = sum(row.triggered_coups for row in records)
    gross_payouts = tuple(payout + 1 for payout in REFERENCE_PAYOUTS)
    rows_by_tie = []
    for total, (trigger, payout, gross) in enumerate(zip(TRIGGERS, REFERENCE_PAYOUTS, gross_payouts)):
        exposed = sum(row.signals[total] for row in records)
        hits = sum(row.hits[total] for row in records)
        samples = [(row.signals[total], gross * row.hits[total] - row.signals[total]) for row in records]
        rows_by_tie.append({"total": total, "threshold": trigger, "net_payout": payout,
                            "active": total in active_totals,
                            "signals": exposed, "hits": hits, "trigger_frequency": exposed / coups,
                            "hit_probability": hits / exposed if exposed else None, **_roi(samples)})

    side_totals = []
    for row in records:
        stakes = sum(row.signals)
        net = sum(gross * hits for gross, hits in zip(gross_payouts, row.hits)) - stakes
        side_totals.append((stakes, net))

    sensitivity = []
    for ratio in base_ratios:
        samples = [
            (stakes + ratio * row.triggered_coups, net + ratio * row.triggered_banker_ticks / TICKS_PER_UNIT)
            for (stakes, net), row in zip(side_totals, records)
        ]
        sensitivity.append({"base_ratio": ratio, **_roi(samples)})

    flat_sides = [
        (len(POINT_VALUES) * row.coups,
         sum(gross * ties for gross, ties in zip(gross_payouts, row.ties)) - len(POINT_VALUES) * row.coups)
        for row in records
    ]
    flat_active_sides = [
        (len(active_totals) * row.coups,
         sum(gross_payouts[total] * row.ties[total] for total in active_totals) - len(active_totals) * row.coups)
        for row in records
    ]
    with_background = [
        (stakes + row.triggered_coups + BACKGROUND_FRACTION * (row.coups - row.triggered_coups),
         net + (row.triggered_banker_ticks + BACKGROUND_FRACTION * (
             row.banker_ticks - row.triggered_banker_ticks)) / TICKS_PER_UNIT)
        for (stakes, net), row in zip(side_totals, records)
    ]
    return {
        "configuration": {
            "decks": DECKS, "shoes": shoes, "seed": seed, "cut_mean": cut_mean, "cut_sd": cut_sd,
            "cut_policy": "One rounded normal reserve per shoe, clamped to 6–415 cards. Stop before the next coup.",
            "burn_policy": ("Observe the first card and burn that many additional visible cards (zero means ten)."
                            if visible_burn else "No burn."),
            "payouts": REFERENCE_PAYOUTS, "thresholds": TRIGGERS,
            "active_totals": tuple(active_totals),
            "banker_commission": BANKER_COMMISSION, "base_ratios": tuple(base_ratios),
            "side_policy": "One unit per archived true-count signal among the active totals before the coup.",
            "main_policy": "A single fixed Banker stake on each coup with one or more signals. A tie pushes.",
            "interval": "Normal 95% ratio interval with shoewise clustering; includes shoes without wagers.",
        },
        "counts": {"coups": coups, "triggered_coups": triggered_coups,
                   "trigger_frequency": triggered_coups / coups,
                   "side_wagers": sum(stakes for stakes, _ in side_totals),
                   "side_hits": sum(row["hits"] for row in rows_by_tie)},
        "sensitivity": sensitivity,
        "by_tie": rows_by_tie,
        "background_exposure": {
            "base_ratio": 1, "untriggered_fraction": BACKGROUND_FRACTION,
            "method": "Expected additional one-unit Banker exposure on 40% of untriggered coups; no extra draws.",
            **_roi(with_background),
        },
        "controls": {
            "flat_all_ties": _roi(flat_sides),
            "flat_active_ties": _roi(flat_active_sides),
            "flat_any_tie_9_to_1": _roi([(
                row.coups, (FLAT_TIE_NET_PAYOUT + 1) * sum(row.ties) - row.coups
            ) for row in records]),
            "flat_banker": _roi([(row.coups, row.banker_ticks / TICKS_PER_UNIT) for row in records]),
            "triggered_banker": _roi([(
                row.triggered_coups, row.triggered_banker_ticks / TICKS_PER_UNIT
            ) for row in records]),
        },
    }
