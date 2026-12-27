"""A stand-in for postflop play.

The solver stops at the flop. When two players see a flop with chips behind,
the simplest assumption is that the hand is checked down, so each player wins
the pot as often as their raw equity says. That flatters hands that play badly
after the flop (weak offsuit hands, out of position) and short-changes hands
that play well (suited, connected, in position).

This model adjusts each player's share of the pot by an *equity realisation*
factor R:

    share_first  =  e * R_first / (e * R_first + (1 - e) * R_second)

where e is the first player's raw equity. log R is a sum of a position term
and hand-quality terms, scaled by how much play is left (the stack-to-pot
ratio): with no chips behind R is 1 and the model reduces to a check-down.

Only heads-up flops are adjusted. Pots with three or more players stay
checked down.

The default numbers are judgment, not a fit. ``solver.calibrate`` fits them to
reference chip-EV frequencies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import cards

# Stack-to-pot ratios at which adjusted tables are prepared; an end point uses the nearest.
SPR_BUCKETS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def spr_bucket(spr: float) -> int:
    logs = np.log(np.asarray(SPR_BUCKETS))
    return int(np.abs(logs - np.log(max(spr, 1e-6))).argmin())


def variant_id(first_has_position: bool, spr: float) -> int:
    """Index of the adjusted table for a heads-up flop (0 is the raw table)."""
    return 1 + 2 * spr_bucket(spr) + (1 if first_has_position else 0)


N_VARIANTS = 1 + 2 * len(SPR_BUCKETS)


def _hand_features():
    """Per hand class: suited, connectedness, high-card strength, pair strength."""
    suited = np.zeros(169)
    connected = np.zeros(169)
    high = np.zeros(169)
    pair = np.zeros(169)
    is_pair = np.zeros(169)
    for idx in range(169):
        row, col = divmod(idx, 13)
        hi, lo = 12 - min(row, col), 12 - max(row, col)      # rank values, 12 = ace
        if row == col:
            is_pair[idx] = 1.0
            pair[idx] = hi / 12.0 - 0.5
            continue
        suited[idx] = 1.0 if row < col else 0.0
        gap = hi - lo - 1
        connected[idx] = {0: 1.0, 1: 0.6, 2: 0.3}.get(gap, 0.0)
        if hi == 12 and lo <= 3:                             # wheel aces connect a little
            connected[idx] = max(connected[idx], 0.3)
        high[idx] = (hi + lo) / 24.0 - 0.5
    return suited, connected, high, pair, is_pair


_SUITED, _CONNECTED, _HIGH, _PAIR, _IS_PAIR = _hand_features()


@dataclass(frozen=True)
class PostflopModel:
    """Parameters of the equity-realisation model (all in log units at deep stacks)."""

    position: float = 0.30      # in position versus out of position
    suited: float = 0.12        # suited versus offsuit
    connected: float = 0.10     # connectors versus gapped hands
    high: float = 0.30          # strong high cards versus weak ones
    pair: float = 0.30          # big pairs versus small pairs
    offsuit_base: float = -0.06  # unpaired hands overall (pairs are the reference)
    spr_half: float = 3.0       # stack-to-pot ratio at which half of the effect applies

    def depth_scale(self, spr: float) -> float:
        return spr / (spr + self.spr_half)

    def log_r(self, in_position: bool, spr: float) -> np.ndarray:
        """[169] log of the realisation factor for each hand class."""
        quality = (
            self.suited * (_SUITED - 0.5 * (1 - _IS_PAIR))
            + self.connected * _CONNECTED
            + self.high * _HIGH
            + self.pair * _PAIR
            + self.offsuit_base * (1 - _IS_PAIR)
        )
        return self.depth_scale(spr) * (quality + (0.5 if in_position else -0.5) * self.position)

    def adjusted(self, e2: np.ndarray, first_has_position: bool, spr: float) -> np.ndarray:
        """Outcome table [169, 169, 3] (first wins, tie, second wins) after the adjustment."""
        equity = e2[:, :, 0] + 0.5 * e2[:, :, 1]
        r_first = np.exp(self.log_r(first_has_position, spr))[:, None]
        r_second = np.exp(self.log_r(not first_has_position, spr))[None, :]
        a, b = equity * r_first, (1.0 - equity) * r_second
        share = a / np.maximum(a + b, 1e-12)
        return np.stack([share, np.zeros_like(share), 1.0 - share], axis=2).astype(np.float32)

    def tables(self, e2: np.ndarray) -> np.ndarray:
        """All variants [N_VARIANTS, 169, 169, 3]; variant 0 is the raw table."""
        out = [e2.astype(np.float32)]
        for spr in SPR_BUCKETS:
            for first_has_position in (False, True):
                out.append(self.adjusted(e2, first_has_position, spr))
        return np.stack(out)

    def realisation(self, in_position: bool, spr: float) -> np.ndarray:
        """[169] R itself, for inspection and charts."""
        return np.exp(self.log_r(in_position, spr))


CHECK_DOWN = PostflopModel(position=0.0, suited=0.0, connected=0.0, high=0.0, pair=0.0, offsuit_base=0.0)
DEFAULT_MODEL = PostflopModel()
