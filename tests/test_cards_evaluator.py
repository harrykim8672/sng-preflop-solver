import numpy as np
import pytest
import torch

from solver import cards
from solver.evaluator import CAT_BASE, evaluate7, reference_score7, sample_boards


def c(text: str) -> int:
    return cards.RANK_CHARS.index(text[0]) * 4 + "shdc".index(text[1])


def hand(text: str):
    return [c(t) for t in text.split()]


def test_class_layout():
    assert len(set(cards.CLASS_NAMES)) == 169
    assert cards.CLASS_NAMES[0] == "AA"
    assert cards.CLASS_NAMES[1] == "AKs"
    assert cards.CLASS_NAMES[13] == "AKo"
    assert cards.CLASS_NAMES[168] == "22"
    assert cards.class_of(c("As"), c("Ks")) == cards.CLASS_INDEX["AKs"]
    assert cards.class_of(c("Kd"), c("As")) == cards.CLASS_INDEX["AKo"]
    assert cards.class_of(c("7h"), c("7c")) == cards.CLASS_INDEX["77"]


def test_combo_counts():
    assert cards.NCOMBOS.sum() == 1326
    assert cards.NCOMBOS[cards.CLASS_INDEX["AA"]] == 6
    assert cards.NCOMBOS[cards.CLASS_INDEX["AKs"]] == 4
    assert cards.NCOMBOS[cards.CLASS_INDEX["AKo"]] == 12
    assert cards.PRIOR.sum() == pytest.approx(1.0)


def test_card_removal_weights():
    aa, kk, aks = (cards.CLASS_INDEX[n] for n in ("AA", "KK", "AKs"))
    assert cards.W2[aa, aa] == 6        # each AA combo leaves exactly one other
    assert cards.W2[aa, kk] == 36
    assert cards.W2[aa, aks] == 6 * 2   # two aces left, suit fixes the king
    assert np.allclose(cards.W2, cards.W2.T)
    assert np.allclose(cards.PCOND2.sum(axis=1), 1.0)
    assert cards.P2JOINT.sum() == pytest.approx(1.0)
    # Holding an ace makes it less likely the opponent holds aces.
    assert cards.PCOND2[aks, aa] < cards.PRIOR[aa]


def test_ok_pair_table_matches_weights():
    ok = cards.ok_pair_table()
    assert ok.shape == (169, 12, 169, 12)
    assert np.array_equal(ok.sum(axis=(1, 3)), cards.W2.astype(int))


@pytest.mark.parametrize(
    "text, category",
    [
        ("As Ks Qs Js Ts 2d 3c", 8),
        ("5s 4s 3s 2s As Kd Kc", 8),   # steel wheel
        ("9s 9h 9d 9c Ks Kd 2c", 7),
        ("9s 9h 9d Kc Ks Kd 2c", 6),   # two sets of trips
        ("9s 9h 9d Kc Ks 4d 2c", 6),
        ("As 9s 7s 4s 2s Kd Kc", 5),
        ("5s 4d 3c 2h Ad Kd Kc", 4),   # wheel
        ("9s 9h 9d Kc Qs 4d 2c", 3),
        ("9s 9h Kd Kc Qs Qd 2c", 2),   # three pairs
        ("9s 9h Kd Jc Qs 4d 2c", 1),
        ("9s 7h Kd Jc Qs 4d 2c", 0),
    ],
)
def test_categories(text, category):
    score = int(evaluate7(torch.tensor([hand(text)]))[0])
    assert score // CAT_BASE == category
    assert score == reference_score7(hand(text))


def test_matches_brute_force_on_random_hands():
    rng = np.random.default_rng(7)
    deals = np.array([rng.choice(52, size=7, replace=False) for _ in range(4000)])
    fast = evaluate7(torch.as_tensor(deals)).tolist()
    slow = [reference_score7(list(d)) for d in deals]
    assert fast == slow


def test_matches_brute_force_on_made_hands():
    # Random hands are mostly weak; force more flushes, straights and boats.
    rng = np.random.default_rng(11)
    deals = []
    while len(deals) < 1500:
        suit = rng.integers(4)
        flushy = rng.choice(13, size=5, replace=False) * 4 + suit
        rank = rng.integers(13)
        paired = np.array([rank * 4 + s for s in rng.choice(4, size=3, replace=False)])
        base = flushy if rng.random() < 0.5 else paired
        rest = rng.choice(np.setdiff1d(np.arange(52), base), size=7 - len(base), replace=False)
        deals.append(np.concatenate([base, rest]))
    deals = np.array(deals)
    fast = evaluate7(torch.as_tensor(deals)).tolist()
    slow = [reference_score7(list(d)) for d in deals]
    assert fast == slow


def test_sample_boards_avoid_used_cards():
    gen = torch.Generator().manual_seed(3)
    used = torch.tensor([[0, 1, 2, 3], [48, 49, 50, 51]]).repeat(500, 1)
    boards = sample_boards(used, generator=gen)
    assert boards.shape == (1000, 5)
    assert not (boards[:, :, None] == used[:, None, :]).any()
    sorted_boards = boards.sort(dim=1).values
    assert (sorted_boards[:, 1:] != sorted_boards[:, :-1]).all()
