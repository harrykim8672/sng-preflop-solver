import numpy as np
import pytest
import torch

from solver import cards, equity
from solver.config import Setup
from solver.postflop_model import CHECK_DOWN, DEFAULT_MODEL, N_VARIANTS, SPR_BUCKETS, spr_bucket, variant_id
from solver.terminal import terminal_tables
from solver.tree import JAMFOLD, RAISE, build_tree

IX = cards.CLASS_INDEX
have_e2 = (equity.TABLE_DIR / equity.E2_FILE).exists()


def test_spr_buckets_and_variants():
    assert spr_bucket(0.01) == 0 and spr_bucket(1000) == len(SPR_BUCKETS) - 1
    assert SPR_BUCKETS[spr_bucket(3.1)] == 4.0
    ids = {variant_id(pos, spr) for pos in (False, True) for spr in SPR_BUCKETS}
    assert ids == set(range(1, N_VARIANTS))


def test_realisation_orders_hands_sensibly():
    r_ip = DEFAULT_MODEL.realisation(True, 8.0)
    r_oop = DEFAULT_MODEL.realisation(False, 8.0)
    assert np.all(r_ip > r_oop)                                   # position always helps
    assert r_ip[IX["AKs"]] > r_ip[IX["AKo"]]                      # suited beats offsuit
    assert r_ip[IX["JTs"]] > r_ip[IX["J6s"]]                      # connected beats gapped
    assert r_oop[IX["AA"]] > r_oop[IX["22"]]                      # big pairs realise more
    assert r_oop[IX["72o"]] < r_oop[IX["KQo"]]
    # With no chips behind there is nothing left to realise.
    assert DEFAULT_MODEL.realisation(True, 1e-9) == pytest.approx(np.ones(169), abs=1e-6)


def test_adjusted_table_is_a_probability_split():
    rng = np.random.default_rng(0)
    win = rng.uniform(0.2, 0.7, size=(169, 169))
    tie = rng.uniform(0.0, 0.05, size=(169, 169))
    e2 = np.stack([win, tie, 1 - win - tie], axis=2)
    out = DEFAULT_MODEL.adjusted(e2, True, 4.0)
    assert out.sum(axis=2) == pytest.approx(np.ones((169, 169)), abs=1e-5)
    assert (out >= 0).all()
    # The player in position gets more than raw equity on average, the other less.
    raw = win + tie / 2
    assert out[:, :, 0].mean() > raw.mean()
    assert DEFAULT_MODEL.adjusted(e2, False, 4.0)[:, :, 0].mean() < raw.mean()
    # A check-down model changes nothing but the tie split.
    same = CHECK_DOWN.adjusted(e2, True, 4.0)
    assert same[:, :, 0] == pytest.approx(raw, abs=1e-6)


def test_all_in_showdowns_use_the_raw_table():
    tables = terminal_tables(build_tree(Setup((10, 10, 10, 10)), JAMFOLD))
    assert (tables.variant == 0).all()


def test_flops_are_marked_with_position_and_depth():
    tree = build_tree(Setup((25, 25)), RAISE)
    tables = terminal_tables(tree)
    by_node = dict(zip(tables.nodes[2].tolist(), tables.variant.tolist()))
    # SB (the button heads-up) limps, BB checks: pot 2, 24 behind, SB (first in seat order) has position.
    assert by_node[tree.find("call", "check")] == variant_id(True, 12.0)
    # SB raises to 2.5, BB calls: pot 5, 22.5 behind.
    assert by_node[tree.find("raise", "call")] == variant_id(True, 4.5)
    # All the chips go in: no flop play left.
    assert by_node[tree.find("raise", "allin", "allin")] == 0


@pytest.mark.skipif(not have_e2, reason="equity tables not built")
def test_model_makes_the_big_blind_fold_more_heads_up():
    from solver.cfr import Solver, Tables
    from solver.solve import action_frequencies

    torch.set_grad_enabled(False)
    tree = build_tree(Setup((25, 25)), RAISE)
    node = tree.find("raise")                                      # BB facing a raise, out of position
    folds = []
    for model in (None, DEFAULT_MODEL):
        sol = Solver(tree, Tables("cpu", model=model)).solve(max_iters=400, target=0.002, check_every=100)
        folds.append(action_frequencies(sol, node)[0])
    assert folds[1] > folds[0] + 0.10
