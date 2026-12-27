"""End-to-end solver checks. Need the equity tables (``python -m solver.equity``)."""

import numpy as np
import pytest
import torch

from solver import cards, equity
from solver.cfr import Solver, Tables
from solver.config import Setup
from solver.simulate import best_response_gain, simulate_ev
from solver.solve import action_frequencies
from solver.tree import JAMFOLD, PUSHFOLD, build_tree

have_tables = (equity.TABLE_DIR / equity.E2_FILE).exists() and (equity.TABLE_DIR / equity.J3_FILE).exists()
pytestmark = pytest.mark.skipif(not have_tables, reason="equity tables not built")

torch.set_grad_enabled(False)
IX = cards.CLASS_INDEX


@pytest.fixture(scope="module")
def tables():
    return Tables("cpu")


def solve(setup, template, tables, **kw):
    kw.setdefault("max_iters", 600)
    # These checks are about the single-hand solver, so they use plain ICM end points.
    return Solver(build_tree(setup, template), tables).solve(**kw)


def test_heads_up_matches_known_nash_chart(tables):
    # Published heads-up shove/fold equilibrium at 10bb: SB shoves ~58%, BB calls ~37%.
    sol = solve(Setup((10, 10)), JAMFOLD, tables)
    tree = sol.tree
    shove = action_frequencies(sol, 0)[1]
    call = action_frequencies(sol, tree.find("allin"))[1]
    assert 0.565 < shove < 0.605
    assert 0.355 < call < 0.395
    assert sol.max_exploitability < 0.005
    assert sol.ev.sum() == pytest.approx(80.0, abs=1e-3)
    # Sanity on individual hands.
    root = sol.strategy[0]
    assert root[IX["AA"], 1] > 0.999 and root[IX["A2o"], 1] > 0.999
    assert root[IX["72o"], 1] < 0.001
    facing = sol.strategy[tree.decision_index[tree.find("allin")]]
    assert facing[IX["AA"], 1] > 0.999 and facing[IX["32o"], 1] < 0.001


def test_heads_up_ranges_tighten_with_depth(tables):
    shoves = []
    for depth in (4, 8, 15):
        sol = solve(Setup((depth, depth)), JAMFOLD, tables)
        shoves.append(action_frequencies(sol, 0)[1])
    assert shoves[0] > shoves[1] > shoves[2]


@pytest.mark.parametrize(
    "stacks, template",
    [((8, 12, 20), JAMFOLD), ((10, 10, 10, 10), JAMFOLD), ((6, 14, 25, 40), PUSHFOLD)],
    ids=["3 players", "4 players equal", "4 players uneven"],
)
def test_solution_agrees_with_real_card_simulation(tables, stacks, template):
    sol = solve(Setup(stacks), template, tables)
    pool = sum(sol.tree.setup.payouts[: len(stacks)])
    assert sol.max_exploitability < 0.005
    # The solver treats opponents' hands as independent of each other given hero's hand,
    # so its books are slightly off: the points it hands out differ from the pool by ~0.1.
    assert sol.ev.sum() == pytest.approx(pool, abs=0.15)
    mean, sem = simulate_ev(sol, n_deals=300_000, seed=1)
    assert mean.sum() == pytest.approx(pool, abs=1e-3)   # real deals always pay out the whole pool
    assert np.all(np.abs(mean - sol.ev) < 0.1 + 4 * sem), (mean, sol.ev, sem)


def test_icm_makes_calling_tighter_than_chip_ev(tables):
    icm_sol = solve(Setup((10, 10, 10, 10)), JAMFOLD, tables)
    chip_sol = solve(Setup((10, 10, 10, 10), chip_ev=True), JAMFOLD, tables)
    node = icm_sol.tree.find("allin", "fold", "fold")      # BB facing a CO shove
    icm_call = action_frequencies(icm_sol, node)[1]
    chip_call = action_frequencies(chip_sol, chip_sol.tree.find("allin", "fold", "fold"))[1]
    assert icm_call < chip_call - 0.03


def test_nobody_gains_by_deviating_with_real_cards(tables):
    sol = solve(Setup((10, 10, 10, 10)), JAMFOLD, tables)
    for player in range(4):
        gain, sem, _ = best_response_gain(sol, player, n_fit=300_000, n_test=300_000, seed=player)
        assert gain < 0.02 + 3 * sem, (player, gain, sem)


def test_counter_strategy_check_detects_a_bad_strategy(tables):
    # Break the solution on purpose: the cutoff folds everything, aces included.
    # (On this bubble that only costs the cutoff about 0.06 points in total.)
    sol = solve(Setup((10, 10, 10, 10)), JAMFOLD, tables)
    sol.strategy[0, :, 0] = 1.0
    sol.strategy[0, :, 1] = 0.0
    gain, sem, changed = best_response_gain(sol, 0, n_fit=400_000, n_test=400_000, seed=3)
    assert changed >= 20           # the counter-strategy starts shoving a real range
    assert gain > 0.01 and gain > 3 * sem
