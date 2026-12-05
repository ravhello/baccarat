"""Card values, fixed drawing rules, and the published reference paytable."""

from collections.abc import Callable
from dataclasses import dataclass

POINT_VALUES = tuple(range(10))
CARDS_PER_DECK = (16, 4, 4, 4, 4, 4, 4, 4, 4, 4)

# Hippodrome and Les Ambassadeurs UR Way Égalité, in net units to one.
REFERENCE_PAYOUTS = (150, 215, 225, 200, 120, 110, 45, 45, 80, 80)
BANKER_DRAWS = (
    frozenset(range(10)),
    frozenset(range(10)),
    frozenset(range(10)),
    frozenset({0, 1, 2, 3, 4, 5, 6, 7, 9}),
    frozenset({2, 3, 4, 5, 6, 7}),
    frozenset({4, 5, 6, 7}),
    frozenset({6, 7}),
    frozenset(),
    frozenset(),
    frozenset(),
)


@dataclass(frozen=True, slots=True)
class Coup:
    player: tuple[int, ...]
    banker: tuple[int, ...]

    @property
    def player_total(self) -> int:
        return sum(self.player) % 10

    @property
    def banker_total(self) -> int:
        return sum(self.banker) % 10

    @property
    def tie_total(self) -> int | None:
        player = self.player_total
        return player if player == self.banker_total else None


def shoe_counts(decks: int) -> tuple[int, ...]:
    if not isinstance(decks, int) or isinstance(decks, bool) or decks < 1:
        raise ValueError("Decks must be a positive integer.")
    return tuple(decks * count for count in CARDS_PER_DECK)


def banker_draws(total: int, player_third: int | None) -> bool:
    """Resolve the Banker's decision after confirming there is no natural."""
    return total <= 5 if player_third is None else player_third in BANKER_DRAWS[total]


def deal(draw: Callable[[], int]) -> Coup:
    """Deal one coup from a callable yielding successive card point values."""
    p1, b1, p2, b2 = draw(), draw(), draw(), draw()
    player = (p1, p2)
    banker = (b1, b2)
    p = (p1 + p2) % 10
    b = (b1 + b2) % 10
    if max(p, b) >= 8:
        return Coup(player, banker)

    third = draw() if p <= 5 else None
    if third is not None:
        player += (third,)
    if banker_draws(b, third):
        banker += (draw(),)
    return Coup(player, banker)


def tie_net_return(probability: float, payout: int) -> float:
    """Mean net units per unit staked for one specific-total tie."""
    return (payout + 1) * probability - 1