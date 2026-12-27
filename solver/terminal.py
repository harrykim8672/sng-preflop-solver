"""Point values at the end points of the tree.

For every end point and every possible showdown result, work out who gets
which chips (main pot and side pots, uncalled bets returned), and convert the
resulting stacks to points with ICM.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import UNIT
from .equity import orderings
from .icm import post_hand_values
from .postflop_model import variant_id
from .tree import Tree, has_position

# Finishing orders used for two-player showdowns, in the channel order of the
# E2 table: first player wins, tie, second player wins.
ORDERS_2 = [(0, 1), (0, 0), (1, 0)]


def showdown_orders(k: int) -> list[tuple[int, ...]]:
    """Finishing orders for k players at showdown, in the order the tables use."""
    if k == 1:
        return [(0,)]
    if k == 2:
        return ORDERS_2
    return orderings(k)


def distribute_pot(contrib, in_hand, ranks) -> np.ndarray:
    """Chips won by each player.

    contrib : chips each player put in (all players, including folded ones).
    in_hand : indices of the players who reached showdown.
    ranks   : ranks[i] = how many showdown players beat in_hand[i] (0 = best).
    Returns an array of winnings per player; it sums to the total contributed.
    """
    contrib = np.asarray(contrib, dtype=np.float64)
    won = np.zeros_like(contrib)
    rank_of = dict(zip(in_hand, ranks))
    levels = sorted(set(contrib[contrib > 0]))
    low = 0.0
    for high in levels:
        layer = (np.minimum(contrib, high) - np.minimum(contrib, low)).sum()
        eligible = [p for p in in_hand if contrib[p] >= high]
        if eligible:
            best = min(rank_of[p] for p in eligible)
            winners = [p for p in eligible if rank_of[p] == best]
            for p in winners:
                won[p] += layer / len(winners)
        else:
            # Chips nobody still in the hand can claim: cannot happen under the
            # betting rules, but keep chip conservation if it ever does.
            best = min(rank_of[p] for p in in_hand)
            winners = [p for p in in_hand if rank_of[p] == best]
            for p in winners:
                won[p] += layer / len(winners)
        low = high
    return won


@dataclass
class TerminalTables:
    """End points grouped by how many players reach showdown.

    For a group with k players in the hand:
      nodes   [Z]        node ids
      players [Z, k]     who is in, in seat order
      values  [Z, O, n]  points for every player under each finishing order
                         (O = 1, 3, 13, 75 for k = 1, 2, 3, 4)
    """

    nodes: dict[int, np.ndarray]
    players: dict[int, np.ndarray]
    values: dict[int, np.ndarray]
    ends: dict[int, np.ndarray] | None = None   # [Z, O, n] stacks after the hand, chip units
    variant: np.ndarray | None = None           # [Z2] outcome-table variant for two-player end points
                                                # (0 = all-in showdown, >0 = heads-up flop, see postflop_model)


def end_stacks(tree: Tree, node: int, ranks) -> np.ndarray:
    """Stacks (chip units) after the hand ends at ``node`` with the given showdown ranks."""
    stacks = np.asarray(tree.setup.stacks, dtype=np.float64)
    contrib = tree.contrib[node]
    in_hand = [p for p in range(tree.n_players) if not tree.folded[node, p]]
    return stacks - contrib + distribute_pot(contrib, in_hand, ranks)


def terminal_tables(tree: Tree) -> TerminalTables:
    setup = tree.setup
    n = tree.n_players
    stacks = np.asarray(setup.stacks, dtype=np.float64)
    nodes: dict[int, list] = {}
    players: dict[int, list] = {}
    values: dict[int, list] = {}
    all_ends: dict[int, list] = {}
    variants: list[int] = []
    for node in tree.terminal_nodes:
        in_hand = [p for p in range(n) if not tree.folded[node, p]]
        k = len(in_hand)
        if k == 2:
            a, b = in_hand
            behind = [stacks[q] - tree.contrib[node, q] for q in (a, b)]
            if min(behind) > 0:        # both have chips left: a flop with play still to come
                spr = min(behind) / tree.contrib[node].sum()
                variants.append(variant_id(has_position(a, b, n), spr))
            else:
                variants.append(0)
        ends = np.array([end_stacks(tree, node, ranks) for ranks in showdown_orders(k)])
        if setup.chip_ev:
            points = ends / UNIT                      # big blinds
        else:
            points = post_hand_values(stacks, ends, setup.payouts)
        nodes.setdefault(k, []).append(node)
        players.setdefault(k, []).append(in_hand)
        values.setdefault(k, []).append(points)
        all_ends.setdefault(k, []).append(ends)
    return TerminalTables(
        nodes={k: np.array(v, dtype=np.int64) for k, v in nodes.items()},
        players={k: np.array(v, dtype=np.int64) for k, v in players.items()},
        values={k: np.array(v, dtype=np.float64) for k, v in values.items()},
        ends={k: np.array(v, dtype=np.float64) for k, v in all_ends.items()},
        variant=np.array(variants, dtype=np.int64),
    )


def merge_terminal_tables(tables: list[TerminalTables], node_offsets) -> TerminalTables:
    """Combine the end points of several trees into one set (node ids shifted per tree)."""
    nodes: dict[int, list] = {}
    players: dict[int, list] = {}
    values: dict[int, list] = {}
    for table, offset in zip(tables, node_offsets):
        for k in table.nodes:
            nodes.setdefault(k, []).append(table.nodes[k] + offset)
            players.setdefault(k, []).append(table.players[k])
            values.setdefault(k, []).append(table.values[k])
    variant = [t.variant if t.variant is not None else np.zeros(len(t.nodes.get(2, [])), dtype=np.int64) for t in tables]
    return TerminalTables(
        nodes={k: np.concatenate(v) for k, v in nodes.items()},
        players={k: np.concatenate(v) for k, v in players.items()},
        values={k: np.concatenate(v) for k, v in values.items()},
        variant=np.concatenate(variant) if variant else None,
    )
