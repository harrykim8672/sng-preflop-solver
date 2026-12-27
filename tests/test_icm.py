import numpy as np
import pytest

from solver.icm import icm, post_hand_values, risk_premium

PAY = (50.0, 30.0, 20.0, 0.0)


def test_equal_stacks_split_the_pool():
    assert icm([100, 100, 100, 100], PAY) == pytest.approx([25.0] * 4)


def test_points_always_add_up_to_the_pool():
    rng = np.random.default_rng(0)
    stacks = rng.uniform(1, 300, size=(200, 4))
    assert icm(stacks, PAY).sum(axis=1) == pytest.approx(np.full(200, 100.0))
    assert icm(stacks[:, :3], PAY).sum(axis=1) == pytest.approx(np.full(200, 100.0))
    assert icm(stacks[:, :2], PAY).sum(axis=1) == pytest.approx(np.full(200, 80.0))


def test_doubled_stack_hand_worked():
    # One player busts; the survivor of the all-in holds half the chips.
    # 0.5*50 + (1/3)*30 + (1/6)*20 = 38.33
    values = icm([200, 100, 100], PAY)
    assert values[0] == pytest.approx(38.3333, abs=1e-4)
    assert values[1] == pytest.approx(30.8333, abs=1e-4)


def test_heads_up_is_linear_in_chips():
    for share in (0.1, 0.37, 0.5, 0.9):
        values = icm([400 * share, 400 * (1 - share)], PAY)
        assert values[0] == pytest.approx(30 + 20 * share)


def test_more_chips_is_never_worse():
    base = icm([80, 120, 60, 140], PAY)
    more = icm([90, 120, 60, 130], PAY)
    assert more[0] > base[0]
    assert more[3] < base[3]


def test_single_bust_takes_last_place():
    start = [100, 100, 100, 100]
    values = post_hand_values(start, [0, 200, 100, 100], PAY)
    assert values[0] == 0.0
    assert values[1] == pytest.approx(38.3333, abs=1e-4)
    assert values.sum() == pytest.approx(100.0)


def test_simultaneous_busts_ordered_by_starting_stack():
    start = [10, 20, 100, 270]
    values = post_hand_values(start, [0, 0, 130, 270], PAY)
    assert values[1] == 20.0   # started with more chips: third place
    assert values[0] == 0.0    # fourth place
    assert values[2] == pytest.approx(30 + 20 * 130 / 400)
    assert values.sum() == pytest.approx(100.0)


def test_simultaneous_busts_with_equal_stacks_share():
    values = post_hand_values([50, 50, 100, 200], [0, 0, 200, 200], PAY)
    assert values[0] == values[1] == 10.0


def test_three_busts_at_once():
    values = post_hand_values([30, 20, 10, 340], [0, 0, 0, 400], PAY)
    assert list(values) == [30.0, 20.0, 0.0, 50.0]


def test_three_players_left_use_top_three_places():
    values = post_hand_values([100, 100, 200], [0, 200, 200], PAY)
    assert values[0] == 20.0
    assert values[1] == values[2] == pytest.approx(40.0)


def test_batched_rows_match_single_rows():
    start = [60, 90, 110, 140]
    ends = np.array([[0, 150, 110, 140], [120, 30, 110, 140], [0, 0, 260, 140], [60, 90, 110, 140]])
    batch = post_hand_values(start, ends, PAY)
    for row, end in zip(batch, ends):
        assert row == pytest.approx(post_hand_values(start, end, PAY))


def test_risk_premium_at_equal_stacks():
    result = risk_premium([100, 100, 100, 100], PAY, hero=0, villain=1)
    assert result["equity_needed"] == pytest.approx(0.652, abs=1e-3)
    assert result["bubble_factor"] == pytest.approx(1.875, abs=1e-3)
