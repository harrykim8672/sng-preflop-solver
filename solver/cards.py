"""Cards, the 169 starting-hand classes, and card-removal weights.

Cards are integers 0..51: ``card = rank * 4 + suit`` with rank 0 = deuce ...
12 = ace. A hand class is one of the 169 strategically distinct starting
hands. Classes are laid out like a standard range chart: a 13x13 grid with
aces first, pairs on the diagonal, suited hands above it and offsuit hands
below it. ``class index = row * 13 + column``.
"""

from __future__ import annotations

import numpy as np

RANK_CHARS = "23456789TJQKA"   # rank value 0..12
GRID_RANKS = "AKQJT98765432"   # grid position 0..12
N_CLASSES = 169
N_COMBOS = 1326
MAX_CLASS_COMBOS = 12


def class_of(c1: int, c2: int) -> int:
    """Hand-class index of two hole cards."""
    r1, r2 = c1 // 4, c2 // 4
    hi, lo = max(r1, r2), min(r1, r2)
    g_hi, g_lo = 12 - hi, 12 - lo           # grid positions, g_hi <= g_lo
    if hi == lo:
        return g_hi * 13 + g_hi
    if c1 % 4 == c2 % 4:
        return g_hi * 13 + g_lo             # suited: above the diagonal
    return g_lo * 13 + g_hi                 # offsuit: below the diagonal


def _class_name(idx: int) -> str:
    row, col = divmod(idx, 13)
    if row == col:
        return GRID_RANKS[row] * 2
    if row < col:
        return GRID_RANKS[row] + GRID_RANKS[col] + "s"
    return GRID_RANKS[col] + GRID_RANKS[row] + "o"


CLASS_NAMES = [_class_name(i) for i in range(N_CLASSES)]
CLASS_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}


def card_name(c: int) -> str:
    return RANK_CHARS[c // 4] + "shdc"[c % 4]


def _build():
    combos = np.array([(a, b) for a in range(52) for b in range(a + 1, 52)], dtype=np.int64)
    combo_class = np.array([class_of(a, b) for a, b in combos], dtype=np.int64)
    ncombos = np.bincount(combo_class, minlength=N_CLASSES)

    class_combos = np.full((N_CLASSES, MAX_CLASS_COMBOS, 2), -1, dtype=np.int64)
    class_combo_ids = np.full((N_CLASSES, MAX_CLASS_COMBOS), -1, dtype=np.int64)
    fill = np.zeros(N_CLASSES, dtype=np.int64)
    for cid, (cls, pair) in enumerate(zip(combo_class, combos)):
        class_combos[cls, fill[cls]] = pair
        class_combo_ids[cls, fill[cls]] = cid
        fill[cls] += 1

    # Two combos conflict when they share a card.
    a = combos[:, None, :, None]
    b = combos[None, :, None, :]
    conflict = (a == b).any(axis=(2, 3))

    member = np.zeros((N_COMBOS, N_CLASSES))
    member[np.arange(N_COMBOS), combo_class] = 1.0
    # W2[h, h'] = number of ways to hold class h and class h' at the same time.
    w2 = member.T @ (~conflict).astype(np.float64) @ member
    return combos, combo_class, ncombos, class_combos, class_combo_ids, conflict, w2


(COMBOS, COMBO_CLASS, NCOMBOS, CLASS_COMBOS, CLASS_COMBO_IDS, COMBO_CONFLICT, W2) = _build()

# Chance of being dealt each class.
PRIOR = NCOMBOS / float(N_COMBOS)
# PCOND2[h, h'] = chance one given opponent holds class h' when I hold class h.
PCOND2 = W2 / (NCOMBOS[:, None] * 1225.0)
# P2JOINT[h, h'] = chance two given players hold classes h and h'.
P2JOINT = W2 / (1326.0 * 1225.0)


def ok_pair_table() -> np.ndarray:
    """OKP[h, a, h', b]: combo a of class h and combo b of class h' both exist
    and share no card. Shape [169, 12, 169, 12], boolean."""
    ids = CLASS_COMBO_IDS
    valid = ids >= 0
    safe = np.where(valid, ids, 0)
    ok = ~COMBO_CONFLICT[safe[:, :, None, None], safe[None, None, :, :]]
    return ok & valid[:, :, None, None] & valid[None, None, :, :]


def grid_text(values, fmt="{:>4.0f}", scale=100.0) -> str:
    """Render a [169] vector as a 13x13 text chart (for the command line)."""
    values = np.asarray(values, dtype=np.float64).reshape(13, 13)
    lines = ["     " + " ".join(f"{r:>4}" for r in GRID_RANKS)]
    for row in range(13):
        cells = " ".join(fmt.format(values[row, col] * scale) for col in range(13))
        lines.append(f"{GRID_RANKS[row]:>4} {cells}")
    return "\n".join(lines)
