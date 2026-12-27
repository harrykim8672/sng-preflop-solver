"""Independent Chip Model (Malmuth-Harville) and end-of-hand point values.

``icm`` turns chip stacks into expected points: the chance a player finishes
first is their share of the chips; given who finished first, the chance of
finishing second is their share of the remaining chips, and so on.

``post_hand_values`` is what the solver uses at every end point of the tree.
It handles players who busted on the hand: they take the lowest places still
open, ordered by the stack they started the hand with (bigger stack = higher
place; equal stacks share the points).
"""

from __future__ import annotations

from itertools import permutations

import numpy as np


def icm(stacks, payouts) -> np.ndarray:
    """Expected points for each player.

    stacks  : array [..., k] of positive stacks.
    payouts : points by place, best first; the first k are used.
    Returns an array of the same shape as ``stacks``.
    """
    stacks = np.asarray(stacks, dtype=np.float64)
    k = stacks.shape[-1]
    pay = np.asarray(payouts, dtype=np.float64)[:k]
    if pay.shape[0] < k:
        raise ValueError("need at least one payout per player")
    if np.any(stacks <= 0):
        raise ValueError("icm() needs positive stacks; use post_hand_values for busts")

    out = np.zeros_like(stacks)
    if k == 1:
        out[..., 0] = pay[0]
        return out

    total = stacks.sum(axis=-1)
    for order in permutations(range(k)):
        # Probability that players finish exactly in this order.
        prob = np.ones(stacks.shape[:-1])
        remaining = total.copy()
        for player in order[:-1]:  # the last place is forced
            prob = prob * stacks[..., player] / remaining
            remaining = remaining - stacks[..., player]
        for place, player in enumerate(order):
            if pay[place] != 0.0:
                out[..., player] += prob * pay[place]
    return out


def post_hand_values(start_stacks, end_stacks, payouts) -> np.ndarray:
    """Points for each player after a hand, including players who busted.

    start_stacks : [n] stacks at the start of the hand (all positive).
    end_stacks   : [..., n] stacks after the hand (zero = busted).
    payouts      : points by place, best first; the first n are used.
    Returns [..., n].
    """
    start = np.asarray(start_stacks, dtype=np.float64)
    end = np.asarray(end_stacks, dtype=np.float64)
    n = start.shape[-1]
    pay = np.asarray(payouts, dtype=np.float64)[:n]
    flat = end.reshape(-1, n)
    out = np.zeros_like(flat)

    alive = flat > 0
    # Group rows by which players survived, so each group is one vectorised call.
    codes = (alive * (1 << np.arange(n))).sum(axis=1)
    for code in np.unique(codes):
        rows = np.nonzero(codes == code)[0]
        survivors = [p for p in range(n) if code >> p & 1]
        busted = [p for p in range(n) if not code >> p & 1]
        k = len(survivors)
        if k == 0:
            raise ValueError("at least one player must have chips after the hand")
        out[np.ix_(rows, survivors)] = icm(flat[np.ix_(rows, survivors)], pay[:k])
        # Busted players take places k+1 .. n by starting stack, ties share.
        for p in busted:
            bigger = sum(1 for q in busted if start[q] > start[p])
            equal = sum(1 for q in busted if start[q] == start[p])
            out[rows, p] = pay[k + bigger : k + bigger + equal].mean()
    return out.reshape(end.shape)


def risk_premium(stacks, payouts, hero: int, villain: int) -> dict:
    """How much extra equity ``hero`` needs to play for stacks against ``villain``.

    Compares winning and losing an all-in for the smaller of the two stacks
    (no dead money). Returns the bubble factor (points lost / points gained)
    and the break-even equity, which is 50% in a chip-EV game.
    """
    stacks = np.asarray(stacks, dtype=np.float64)
    eff = min(stacks[hero], stacks[villain])
    now = icm(stacks, payouts)[hero]
    win = stacks.copy()
    win[hero] += eff
    win[villain] -= eff
    lose = stacks.copy()
    lose[hero] -= eff
    lose[villain] += eff
    v_win = post_hand_values(stacks, win, payouts)[hero]
    v_lose = post_hand_values(stacks, lose, payouts)[hero]
    gain, loss = v_win - now, now - v_lose
    bubble = loss / gain if gain > 0 else float("inf")
    return {
        "bubble_factor": bubble,
        "equity_needed": bubble / (1.0 + bubble) if np.isfinite(bubble) else 1.0,
        "points_now": now,
        "points_win": v_win,
        "points_lose": v_lose,
    }
