"""Vectorised 7-card hand evaluator.

``evaluate7`` takes a batch of 7-card hands and returns one integer score per
hand; a higher score is a better poker hand and equal scores are a tie.

score = category * 13**5 + tiebreak
    8 straight flush, 7 four of a kind, 6 full house, 5 flush, 4 straight,
    3 three of a kind, 2 two pair, 1 pair, 0 high card.

Everything is table lookups and arithmetic on whole batches, so the same code
runs on CPU and GPU.
"""

from __future__ import annotations

import numpy as np
import torch

CAT_BASE = 13 ** 5
_N_MASK = 1 << 13


def _build_tables():
    straight_high = np.full(_N_MASK, -1, dtype=np.int64)
    topk = np.zeros((6, _N_MASK), dtype=np.int64)       # topk[k, mask]: top k ranks as base-13 digits
    topk_mask = np.zeros((6, _N_MASK), dtype=np.int64)  # mask holding only the top k set bits
    wheel = (1 << 12) | 0b1111
    for mask in range(_N_MASK):
        bits = [r for r in range(12, -1, -1) if mask >> r & 1]
        for k in range(1, 6):
            value, kept = 0, 0
            for r in bits[:k]:
                value = value * 13 + r
                kept |= 1 << r
            topk[k, mask] = value
            topk_mask[k, mask] = kept
        for high in range(12, 3, -1):
            run = 0b11111 << (high - 4)
            if mask & run == run:
                straight_high[mask] = high
                break
        else:
            if mask & wheel == wheel:
                straight_high[mask] = 3  # five-high straight
    return straight_high, topk, topk_mask


_STRAIGHT_HIGH_NP, _TOPK_NP, _TOPK_MASK_NP = _build_tables()
_TABLE_CACHE: dict = {}


def _tables(device):
    key = str(device)
    if key not in _TABLE_CACHE:
        _TABLE_CACHE[key] = (
            torch.as_tensor(_STRAIGHT_HIGH_NP, device=device),
            torch.as_tensor(_TOPK_NP, device=device),
            torch.as_tensor(_TOPK_MASK_NP, device=device),
            (1 << torch.arange(13, device=device)).to(torch.int64),
        )
    return _TABLE_CACHE[key]


def evaluate7(cards: torch.Tensor) -> torch.Tensor:
    """Score 7-card hands. ``cards`` is an integer tensor [..., 7]; returns [...]."""
    shape = cards.shape[:-1]
    cards = cards.reshape(-1, 7).to(torch.int64)
    device = cards.device
    straight_high, topk, topk_mask, pow2 = _tables(device)
    n = cards.shape[0]

    rank = cards // 4
    suit = cards % 4
    bit = pow2[rank]

    counts = torch.zeros((n, 13), dtype=torch.int64, device=device)
    counts.scatter_add_(1, rank, torch.ones_like(rank))
    suit_counts = torch.zeros((n, 4), dtype=torch.int64, device=device)
    suit_counts.scatter_add_(1, suit, torch.ones_like(suit))

    mask_all = ((counts > 0) * pow2).sum(1)
    m1 = ((counts == 1) * pow2).sum(1)
    m2 = ((counts == 2) * pow2).sum(1)
    m3 = ((counts == 3) * pow2).sum(1)
    m4 = ((counts == 4) * pow2).sum(1)

    flush_count, flush_suit = suit_counts.max(1)
    has_flush = flush_count >= 5
    # Ranks present in the most common suit. Built from counts (not by adding bits) so that
    # a malformed hand with a repeated card can never index outside the tables.
    in_suit = torch.zeros((n, 13), dtype=torch.int64, device=device)
    in_suit.scatter_add_(1, rank, (suit == flush_suit[:, None]).to(torch.int64))
    flush_mask = ((in_suit > 0) * pow2).sum(1)
    flush_mask = torch.where(has_flush, flush_mask, torch.zeros_like(flush_mask))

    sf_high = straight_high[flush_mask]
    st_high = straight_high[mask_all]

    top1 = topk[1]
    # Four of a kind: quad rank, then best other card.
    quad = top1[m4]
    quad_tb = quad * 13 + top1[mask_all & ~pow2[quad]]
    # Full house: best trips, then best pair among the other trips and pairs.
    trip = top1[m3]
    rest = (m3 & ~pow2[trip]) | m2
    full_tb = trip * 13 + top1[rest]
    has_full = (m3 != 0) & (rest != 0)
    # Three of a kind: trips, then two best single cards.
    trips_tb = trip * 169 + topk[2][m1]
    # Two pair: two best pairs, then best other card (may come from a third pair).
    two_pair = (m2 & (m2 - 1)) != 0
    pair_bits = topk_mask[2][m2]
    two_tb = topk[2][m2] * 13 + top1[mask_all & ~pair_bits]
    # One pair: pair, then three best single cards.
    pair_tb = top1[m2] * 2197 + topk[3][m1]
    high_tb = topk[5][mask_all]
    flush_tb = topk[5][flush_mask]

    score = high_tb
    score = torch.where(m2 != 0, 1 * CAT_BASE + pair_tb, score)
    score = torch.where(two_pair, 2 * CAT_BASE + two_tb, score)
    score = torch.where(m3 != 0, 3 * CAT_BASE + trips_tb, score)
    score = torch.where(st_high >= 0, 4 * CAT_BASE + st_high, score)
    score = torch.where(has_flush, 5 * CAT_BASE + flush_tb, score)
    score = torch.where(has_full, 6 * CAT_BASE + full_tb, score)
    score = torch.where(m4 != 0, 7 * CAT_BASE + quad_tb, score)
    score = torch.where(sf_high >= 0, 8 * CAT_BASE + sf_high, score)
    return score.reshape(shape)


def sample_boards(used: torch.Tensor, n_cards: int = 5, generator=None) -> torch.Tensor:
    """Deal ``n_cards`` board cards for each row, avoiding that row's used cards.

    used : integer tensor [B, k] of cards already dealt (hole cards).
    Returns [B, n_cards]. Rows are independent and uniform over the free cards.
    """
    keys = torch.rand((used.shape[0], 52), device=used.device, generator=generator)
    keys.scatter_(1, used.clamp(min=0), -1.0)
    return keys.topk(n_cards, dim=1).indices


# --- slow reference implementation, used only by the tests ------------------

def reference_score5(cards) -> int:
    """Score a 5-card hand with plain Python (same encoding as evaluate7)."""
    ranks = sorted((c // 4 for c in cards), reverse=True)
    suits = [c % 4 for c in cards]
    counts = {r: ranks.count(r) for r in set(ranks)}
    by_count = sorted(counts, key=lambda r: (counts[r], r), reverse=True)
    flush = len(set(suits)) == 1
    distinct = sorted(set(ranks), reverse=True)
    straight = -1
    if len(distinct) == 5:
        if distinct[0] - distinct[4] == 4:
            straight = distinct[0]
        elif distinct == [12, 3, 2, 1, 0]:
            straight = 3

    def digits(values):
        out = 0
        for v in values:
            out = out * 13 + v
        return out

    shape = sorted(counts.values(), reverse=True)
    if flush and straight >= 0:
        return 8 * CAT_BASE + straight
    if shape == [4, 1]:
        return 7 * CAT_BASE + digits(by_count)
    if shape == [3, 2]:
        return 6 * CAT_BASE + digits(by_count)
    if flush:
        return 5 * CAT_BASE + digits(ranks)
    if straight >= 0:
        return 4 * CAT_BASE + straight
    if shape == [3, 1, 1]:
        return 3 * CAT_BASE + digits(by_count)
    if shape == [2, 2, 1]:
        return 2 * CAT_BASE + digits(by_count)
    if shape == [2, 1, 1, 1]:
        return 1 * CAT_BASE + digits(by_count)
    return digits(ranks)


def reference_score7(cards) -> int:
    """Best 5-card score out of 7 cards, by brute force."""
    from itertools import combinations

    return max(reference_score5(five) for five in combinations(cards, 5))
