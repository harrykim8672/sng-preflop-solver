"""Setup schema: who is at the table, how many chips they have, what the places pay.

Conventions used everywhere in the package
------------------------------------------
* Players are indexed in preflop acting order. The last two are always the
  small blind and the big blind:
      4 players: CO, BTN, SB, BB
      3 players: BTN, SB, BB
      2 players: SB (button), BB
* Chips are integers in units of 1/100 of a big blind (``UNIT`` per bb), so
  tree arithmetic is exact.
* Payouts are points by finishing place, best place first. With fewer than
  four players left, the remaining players compete for the top places.
"""

from __future__ import annotations

from dataclasses import dataclass, field

UNIT = 100  # chip units per big blind

SEAT_NAMES = {
    4: ("CO", "BTN", "SB", "BB"),
    3: ("BTN", "SB", "BB"),
    2: ("SB", "BB"),
}

DEFAULT_PAYOUTS = (50.0, 30.0, 20.0, 0.0)


def to_units(bb: float) -> int:
    """Convert big blinds to integer chip units."""
    return int(round(bb * UNIT))


@dataclass(frozen=True)
class Setup:
    """One table situation to solve.

    stacks_bb : stacks in big blinds, in acting order (see module docstring).
    payouts   : points by place, best first. Only the first ``n`` are used.
    template  : which betting options the tree offers ("auto" picks by depth).
    chip_ev   : if True, players maximise chips instead of points. Used only
                to calibrate the postflop model against chip-EV references.
    """

    stacks_bb: tuple[float, ...]
    payouts: tuple[float, ...] = DEFAULT_PAYOUTS
    sb_bb: float = 0.5
    template: str = "auto"
    chip_ev: bool = False
    name: str = field(default="", compare=False)

    def __post_init__(self):
        n = len(self.stacks_bb)
        if n not in SEAT_NAMES:
            raise ValueError(f"need 2-4 players, got {n}")
        if any(s <= 0 for s in self.stacks_bb):
            raise ValueError("every stack must be positive")
        if len(self.payouts) < n:
            raise ValueError("need at least one payout per player")
        object.__setattr__(self, "stacks_bb", tuple(float(s) for s in self.stacks_bb))
        object.__setattr__(self, "payouts", tuple(float(p) for p in self.payouts))

    @property
    def n(self) -> int:
        return len(self.stacks_bb)

    @property
    def seats(self) -> tuple[str, ...]:
        return SEAT_NAMES[self.n]

    @property
    def stacks(self) -> tuple[int, ...]:
        """Stacks in chip units."""
        return tuple(to_units(s) for s in self.stacks_bb)

    @property
    def sb(self) -> int:
        return to_units(self.sb_bb)

    @property
    def bb(self) -> int:
        return UNIT

    @property
    def sb_seat(self) -> int:
        return self.n - 2

    @property
    def bb_seat(self) -> int:
        return self.n - 1

    def label(self) -> str:
        parts = [f"{seat} {stack:g}" for seat, stack in zip(self.seats, self.stacks_bb)]
        return " / ".join(parts)
