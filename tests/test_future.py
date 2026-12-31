import numpy as np
import pytest

from solver.config import Setup
from solver.future import ValueGrid, lookahead_tables, next_hand_order, saved_grid
from solver.icm import icm
from solver.terminal import terminal_tables
from solver.tree import PUSHFOLD, build_tree


def test_seats_rotate_one_place():
    # Four players, nobody busts: CO becomes BB, BTN becomes CO, SB becomes BTN, BB becomes SB.
    # Result lists this hand's players in next hand's acting order (CO, BTN, SB, BB).
    assert next_hand_order(4, [True] * 4) == [1, 2, 3, 0]
    assert next_hand_order(3, [True] * 3) == [1, 2, 0]      # BTN, SB, BB <- old SB, BB, BTN
    assert next_hand_order(2, [True] * 2) == [1, 0]


def test_seats_after_a_bust():
    # The big blind busts: old SB takes the button, old CO posts the small blind, old BTN the big blind.
    assert next_hand_order(4, [True, True, True, False]) == [2, 0, 1]
    # The small blind busts: old BB takes the button.
    assert next_hand_order(4, [True, True, False, True]) == [3, 0, 1]
    # Three players, small blind busts: old BB has the button (small blind heads-up), old BTN is big blind.
    assert next_hand_order(3, [True, False, True]) == [2, 0]
    # Two busts at once leave heads-up.
    assert next_hand_order(4, [True, False, False, True]) == [3, 0]
    assert next_hand_order(4, [False, False, True, False]) is None
    assert next_hand_order(2, [True, False]) is None


def test_grid_interpolates_on_a_log_scale():
    grid = ValueGrid([2, 8, 32])
    rng = np.random.default_rng(0)
    grid.delta[2] = rng.normal(size=grid.delta[2].shape)
    # Exact at grid points.
    assert grid.correction(2, [8, 32]) == pytest.approx(grid.delta[2][1, 2])
    # Halfway on the log scale between 2 and 8 is 4.
    mid = grid.correction(2, [4, 8])
    assert mid == pytest.approx(0.5 * (grid.delta[2][0, 1] + grid.delta[2][1, 1]))
    # Outside the grid the nearest edge is used.
    assert grid.correction(2, [0.5, 100]) == pytest.approx(grid.delta[2][0, 2])
    # When every stack is deeper than the grid, the correction shrinks in proportion.
    assert grid.correction(2, [64, 128]) == pytest.approx(0.5 * grid.delta[2][2, 2])
    assert grid.correction(2, [320, 320]) == pytest.approx(0.1 * grid.delta[2][2, 2])
    # Batches keep their shape.
    assert grid.correction(2, np.array([[[2, 2], [8, 8]], [[32, 2], [4, 4]]])).shape == (2, 2, 2)


def test_grid_value_is_icm_plus_correction():
    grid = ValueGrid([2, 8, 32])
    assert grid.value(3, [8, 8, 8]) == pytest.approx(icm([8, 8, 8], grid.payouts))
    grid.delta[3][1, 1, 1] = [1.0, 0.5, -1.5]
    assert grid.value(3, [8, 8, 8]) == pytest.approx(np.array([100 / 3] * 3) + [1.0, 0.5, -1.5])


def test_grid_round_trips_through_a_file(tmp_path):
    grid = ValueGrid([2, 8, 32], depth=5)
    grid.delta[4][0, 1, 2, 1] = [0.1, 0.2, -0.1, -0.2]
    grid.save(tmp_path / "grid.npz")
    back = ValueGrid.load(tmp_path / "grid.npz")
    assert back.depth == 5 and list(back.axes) == [2, 8, 32]
    assert back.delta[4][0, 1, 2, 1] == pytest.approx([0.1, 0.2, -0.1, -0.2])


def test_saved_grid_tells_a_run_where_to_continue(tmp_path):
    path = tmp_path / "grid.npz"
    assert saved_grid(path, [2, 8, 32], sweeps=16, stop=0.02, log=None) == (None, False)      # nothing saved

    grid = ValueGrid([2, 8, 32], depth=5)
    grid.save(path)
    assert not list(tmp_path.glob("*.partial*"))                     # written whole: no leftover
    back, finished = saved_grid(path, [2, 8, 32], sweeps=16, stop=0.02, log=None)
    assert back.depth == 5 and not finished                          # sweeps left to run
    assert saved_grid(path, [2, 8, 32], sweeps=4, stop=0.02, log=None)[1]                      # all sweeps done
    assert saved_grid(path, [2, 8, 40], sweeps=16, stop=0.02, log=None) == (None, False)      # other stack values

    grid.last_change = 0.01                                          # the sweeps settled early
    grid.save(path)
    back, finished = saved_grid(path, [2, 8, 32], sweeps=16, stop=0.02, log=None)
    assert back.last_change == pytest.approx(0.01) and finished
    assert not saved_grid(path, [2, 8, 32], sweeps=16, stop=0.005, log=None)[1]                # a stricter stop goes on

    # A grid saved before the change was recorded still loads, as not settled.
    np.savez(path, axes=grid.axes, payouts=np.array(grid.payouts), depth=5,
             **{f"delta{n}": d for n, d in grid.delta.items()})
    back, finished = saved_grid(path, [2, 8, 32], sweeps=16, stop=0.02, log=None)
    assert back.depth == 5 and back.last_change == float("inf") and not finished

    # A file that a stop cut off mid-write is reported and not used.
    whole = path.read_bytes()
    path.write_bytes(whole[: len(whole) // 2])
    lines = []
    assert saved_grid(path, [2, 8, 32], sweeps=16, stop=0.02, log=lines.append) == (None, False)
    assert "could not be read" in lines[0]


def test_lookahead_with_empty_grid_is_plain_icm():
    tree = build_tree(Setup((6, 10, 8, 12)), PUSHFOLD)
    plain = terminal_tables(tree)
    for grid in (None, ValueGrid([2, 8, 32])):
        ahead = lookahead_tables(tree, grid)
        for k in plain.values:
            assert ahead.values[k] == pytest.approx(plain.values[k])


def test_lookahead_adds_the_next_seat_correction():
    # Mark the next hand's big blind as worth 1 point less and its button 1 point more.
    grid = ValueGrid([2, 8, 32])
    grid.delta[4][..., 3] = -1.0
    grid.delta[4][..., 1] = +1.0
    setup = Setup((10, 10, 10, 10))
    tree = build_tree(setup, PUSHFOLD)
    plain = terminal_tables(tree)
    ahead = lookahead_tables(tree, grid)
    walk = list(plain.nodes[1]).index(tree.find("fold", "fold", "fold"))   # everyone folds to the BB
    diff = ahead.values[1][walk, 0] - plain.values[1][walk, 0]
    # Next hand: this hand's CO is the BB (-1), this hand's SB has the button (+1).
    assert diff == pytest.approx([-1.0, 0.0, 1.0, 0.0])
    # A showdown that busts a player moves on to the three-player grid, which is empty here.
    node = tree.find("allin", "fold", "fold", "allin")
    i = list(plain.nodes[2]).index(node)
    assert ahead.values[2][i, 0] == pytest.approx(plain.values[2][i, 0])     # CO wins, BB busts
    assert ahead.values[2][i, 1] != pytest.approx(plain.values[2][i, 1])     # tie: all four play on
