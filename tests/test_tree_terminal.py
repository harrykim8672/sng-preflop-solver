import numpy as np
import pytest

from solver.config import UNIT, Setup
from solver.equity import orderings
from solver.terminal import distribute_pot, showdown_orders, terminal_tables
from solver.tree import JAMFOLD, PUSHFOLD, build_tree

SETUPS = [
    Setup((10, 10)),
    Setup((3, 25)),
    Setup((8, 12, 20)),
    Setup((10, 10, 10, 10)),
    Setup((6, 14, 25, 40)),
    Setup((40, 25, 14, 6)),
    Setup((2, 30, 7, 15)),
    Setup((0.8, 20, 0.3, 0.6)),   # blinds posted all-in
    Setup((12, 0.4, 9, 5)),
]


def test_orderings_counts():
    assert [len(orderings(k)) for k in (2, 3, 4)] == [3, 13, 75]
    assert showdown_orders(2) == [(0, 1), (0, 0), (1, 0)]


def test_distribute_pot_simple_and_side_pots():
    # Heads-up: winner takes everything, tie splits.
    assert list(distribute_pot([10, 10], [0, 1], (0, 1))) == [20, 0]
    assert list(distribute_pot([10, 10], [0, 1], (0, 0))) == [10, 10]
    # Short stack wins the main pot; the bigger stacks contest the side pot.
    won = distribute_pot([5, 20, 20], [0, 1, 2], (0, 1, 2))
    assert list(won) == [15, 30, 0]
    # Uncalled part of a bet comes back.
    won = distribute_pot([5, 20, 1], [0, 1], (0, 1))
    assert list(won) == [11, 15, 0]
    # Folded players' chips are dead money for the winner.
    won = distribute_pot([10, 10, 3, 1], [0, 1], (1, 0))
    assert list(won) == [0, 24, 0, 0]
    # Three-way tie for a main pot with odd dead money.
    won = distribute_pot([6, 6, 6, 1], [0, 1, 2], (0, 0, 0))
    assert won == pytest.approx([19 / 3] * 3 + [0])


@pytest.mark.parametrize("setup", SETUPS, ids=lambda s: s.label())
@pytest.mark.parametrize("template", [JAMFOLD, PUSHFOLD], ids=lambda t: t.name)
def test_tree_is_consistent(setup, template):
    tree = build_tree(setup, template)
    stacks = np.array(setup.stacks)
    assert tree.actor[0] >= 0 or tree.n_nodes == 1
    for node in range(tree.n_nodes):
        # Nobody ever puts in more than they have.
        assert (tree.contrib[node] <= stacks).all()
        assert (tree.contrib[node] >= 0).all()
        if tree.actor[node] >= 0:
            player = tree.actor[node]
            assert not tree.folded[node, player] and not tree.allin[node, player]
            kinds = [a.kind for a in tree.actions[node]]
            assert len(kinds) >= 2 and len(set(kinds)) == len(kinds)
            for i, action in enumerate(tree.actions[node]):
                child = tree.children[node, i]
                assert tree.parent[child] == node and tree.parent_action[child] == i
                assert tree.depth[child] == tree.depth[node] + 1
                if action.kind == "fold":
                    assert tree.folded[child, player]
                else:
                    assert tree.contrib[child, player] == action.to
        else:
            assert (~tree.folded[node]).sum() >= 1


@pytest.mark.parametrize("setup", SETUPS, ids=lambda s: s.label())
def test_chips_and_points_are_conserved(setup):
    tree = build_tree(setup, PUSHFOLD)
    tables = terminal_tables(tree)
    pool = sum(setup.payouts[: setup.n])
    seen = 0
    for k, values in tables.values.items():
        assert values.shape[1] == len(showdown_orders(k))
        assert values.sum(axis=2) == pytest.approx(np.full(values.shape[:2], pool))
        assert (values >= -1e-9).all()
        seen += len(tables.nodes[k])
    assert seen == len(tree.terminal_nodes)


def test_chip_ev_values_are_stacks_in_bb():
    setup = Setup((10, 20, 30, 40), chip_ev=True)
    tables = terminal_tables(build_tree(setup, PUSHFOLD))
    for values in tables.values.values():
        assert values.sum(axis=2) == pytest.approx(np.full(values.shape[:2], 100.0))


def test_walk_and_blind_steal_values():
    setup = Setup((10, 10))
    tree = build_tree(setup, JAMFOLD)
    tables = terminal_tables(tree)
    by_node = {int(node): tables.values[1][i, 0] for i, node in enumerate(tables.nodes[1])}
    # SB folds: BB wins the small blind. Heads-up points are 30 + 20 * chip share.
    assert by_node[tree.find("fold")] == pytest.approx([30 + 20 * 9.5 / 20, 30 + 20 * 10.5 / 20])
    # SB shoves, BB folds: SB wins the big blind.
    assert by_node[tree.find("allin", "fold")] == pytest.approx([30 + 20 * 11 / 20, 30 + 20 * 9 / 20])


def test_showdown_values_heads_up():
    setup = Setup((10, 10))
    tree = build_tree(setup, JAMFOLD)
    tables = terminal_tables(tree)
    values = tables.values[2][0]          # first wins, tie, second wins
    assert values[0] == pytest.approx([50, 30])
    assert values[1] == pytest.approx([40, 40])
    assert values[2] == pytest.approx([30, 50])


def test_short_all_in_does_not_reopen_betting():
    # CO shoves 30; BTN re-shoves 31 (a raise of 1, less than a full raise);
    # CO is all-in so nothing reopens, and the blinds may only call or fold.
    setup = Setup((30, 31, 60, 60))
    tree = build_tree(setup, PUSHFOLD)
    node = tree.find("allin", "allin")
    assert tree.setup.seats[tree.actor[node]] == "SB"
    assert [a.kind for a in tree.actions[node]] == ["fold", "call", "allin"]
    # SB calls 31; BB may still raise because BB has not acted yet.
    after_call = tree.find("allin", "allin", "call")
    assert [a.kind for a in tree.actions[after_call]] == ["fold", "call", "allin"]
    # BB shoves over; SB already acted and faces a full raise, so SB can respond.
    sb_again = tree.find("allin", "allin", "call", "allin")
    assert tree.setup.seats[tree.actor[sb_again]] == "SB"
    assert [a.kind for a in tree.actions[sb_again]] == ["fold", "allin"]


def test_uncalled_chips_come_back_when_covering_stack_shoves():
    setup = Setup((40, 6, 6, 6))
    tree = build_tree(setup, JAMFOLD)
    node = tree.find("allin", "fold", "fold", "allin")    # CO 40 vs BB 6 (BB's call is all-in)
    tables = terminal_tables(tree)
    i = list(tables.nodes[2]).index(node)
    lose = tables.values[2][i, 2]                         # BB wins the showdown
    # CO loses only 6: stacks become CO 34, BTN 6, SB 5.5, BB 12.5.
    from solver.icm import icm
    assert lose == pytest.approx(icm([34, 6, 5.5, 12.5], setup.payouts))
