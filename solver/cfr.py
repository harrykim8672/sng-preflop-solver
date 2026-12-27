"""Counterfactual regret minimisation on whole 169-hand vectors.

Every quantity is a tensor over the 169 hand classes, so one iteration is a
handful of large tensor operations (CPU or GPU). Several setups with the same
number of players can be solved side by side in one batch (a "forest").

How card removal is handled
---------------------------
For the player whose value is being computed ("hero"):
* each opponent's range is weighted by the exact chance of them holding each
  class given hero's class (pairwise card removal);
* opponents' hands are treated as independent of each other given hero's hand
  when computing how often a line is reached, which keeps the probabilities of
  all lines adding up to exactly one for every hero hand;
* at a three-way showdown the split of outcomes uses the exact joint
  three-player table;
* four-way showdowns are estimated by dealing real cards from the current
  ranges (they are rare, and refreshed every few iterations).

Algorithm: Discounted CFR (alpha 1.5, beta 0, gamma 2) with simultaneous
updates; the reported strategy is the weighted average over iterations.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import cards, equity
from .equity import order_ids, order_permutation, orderings
from .evaluator import evaluate7, sample_boards
from .postflop_model import CHECK_DOWN, DEFAULT_MODEL, PostflopModel
from .terminal import TerminalTables, merge_terminal_tables, terminal_tables
from .tree import Forest, Tree, merge_trees

N = cards.N_CLASSES


class Tables:
    """Outcome tables on a device, shared by every solve."""

    def __init__(self, device="cpu", e2: np.ndarray | None = None, j3: np.ndarray | None = None, dtype=torch.float32,
                 model: PostflopModel | None = DEFAULT_MODEL):
        """``model`` adjusts heads-up pots that see a flop (None = score them as a check-down)."""
        self.device = torch.device(device)
        self.dtype = dtype
        self.e2 = equity.load_e2() if e2 is None else e2
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype, device=self.device)
        self.prior = t(cards.PRIOR)
        self.pc2 = t(cards.PCOND2)                                   # [h, h'] chance opp holds h' given hero h
        self.set_model(model)
        self._j3_np = j3
        self._j3m = None
        # Tables for dealing real cards (four-way showdowns).
        self.class_combos = torch.as_tensor(cards.CLASS_COMBOS, device=self.device)
        self.ncombos = torch.as_tensor(cards.NCOMBOS, device=self.device)
        self.combo_valid = self.class_combos[:, :, 0] >= 0                         # [169, 12]
        self.combo_c1 = self.class_combos[:, :, 0].clamp(min=0).reshape(-1)        # [2028]
        self.combo_c2 = self.class_combos[:, :, 1].clamp(min=0).reshape(-1)

    def set_model(self, model: PostflopModel | None) -> None:
        """(Re)build the two-player outcome tables: variant 0 is the raw all-in table, the
        others are heads-up flops by position and stack-to-pot ratio."""
        self.model = model
        variants = (model or CHECK_DOWN).tables(self.e2)                       # [V, h, h', 3]
        split = np.moveaxis(variants, 3, 1)                                    # [V, 3, h, h']
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=self.dtype, device=self.device)
        # Outcome chances given one player's hand, with that player's card removal.
        # Channels are always (first wins, tie, second wins) for the pair in seat order.
        self.pe = t(cards.PCOND2[None, None] * split)                           # rows: first player's hand
        self.pe2 = t(cards.PCOND2[None, None] * np.swapaxes(split, 2, 3))       # rows: second player's hand
        self.pj = t(cards.P2JOINT[None, None] * split)                          # joint, for onlookers

    @property
    def j3t(self) -> torch.Tensor:
        """Three-player table as a matrix: rows (class, class) of the two opponents,
        columns (hero class, finishing order). Loaded on first use."""
        if self._j3m is None:
            if self._j3_np is None:
                m = equity.load_j3t()
            else:
                m = np.ascontiguousarray(np.transpose(self._j3_np, (1, 2, 0, 3))).reshape(N * N, N * 13)
            self._j3m = torch.as_tensor(np.asarray(m), dtype=self.dtype, device=self.device)
            self._j3_np = None
            del m
            if self.device.type == "mps":
                torch.mps.empty_cache()
        return self._j3m


@dataclass
class Solution:
    tree: Tree
    strategy: np.ndarray          # [D, 169, A] average strategy (rows sum to 1 over legal actions)
    ev: np.ndarray                # [n] expected points per player
    node_values: np.ndarray       # [n, N_nodes, 169] value by hand at every node (reach-weighted, see Solver)
    own_reach: np.ndarray         # [n, N_nodes, 169] chance a player's own choices lead to the node, by hand
    opp_mass: np.ndarray          # [n, N_nodes, 169] chance the other players' choices lead there, given the hand
    exploitability: np.ndarray    # [n] points each player could gain by best-responding
    iterations: int
    seconds: float
    history: list = field(default_factory=list)
    term: TerminalTables | None = None   # end-point values used (None = plain ICM)
    lookahead: bool = False              # whether those values count the following hands

    @property
    def max_exploitability(self) -> float:
        return float(self.exploitability.max())

    def range_at(self, node: int, player: int | None = None) -> np.ndarray:
        """[169] how likely the player holds each class when play reaches ``node`` (sums to 1)."""
        player = int(self.tree.actor[node]) if player is None else player
        weight = cards.PRIOR * self.own_reach[player, node] * self.opp_mass[player, node]
        total = weight.sum()
        return weight / total if total > 0 else weight

    def node_probability(self, node: int) -> float:
        """Chance the hand reaches ``node``."""
        player = int(self.tree.actor[node]) if self.tree.actor[node] >= 0 else 0
        return float((cards.PRIOR * self.own_reach[player, node] * self.opp_mass[player, node]).sum())

    def line_points(self, node: int) -> np.ndarray:
        """[n] each player's expected points given that play has reached ``node``
        (NaN for a player who cannot be here, e.g. a line nobody ever takes)."""
        out = np.full(self.tree.n_players, np.nan)
        for i in range(self.tree.n_players):
            weight = cards.PRIOR * self.own_reach[i, node]
            reach = (weight * self.opp_mass[i, node]).sum()
            if reach > 1e-12:
                out[i] = (weight * self.node_values[i, node]).sum() / reach
        return out

    def action_ev(self, node: int) -> np.ndarray:
        """[169, A] the acting player's expected points for each action with each hand,
        given that play has reached this decision. NaN where the hand cannot be here."""
        tree = self.tree
        player = int(tree.actor[node])
        n_act = len(tree.actions[node])
        kids = tree.children[node, :n_act]
        value = self.node_values[player, kids].T                 # [169, A]
        mass = self.opp_mass[player, node][:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(mass > 1e-12, value / mass, np.nan)


class Solver:
    """Solves one tree, or several trees with the same player count in one batch.

    term        end-point values to use instead of plain ICM: one TerminalTables per tree
                (or a single one when a single tree is given).
    eu3_every   recompute the outcome split of three-way showdowns every this many
                iterations (how often they are reached is always up to date). 1 = always.
    eu4_every   the same for four-way showdowns, which are sampled.
    """

    def __init__(self, trees, tables: Tables, seed: int = 0, eu4_samples: int = 256, eu4_every: int = 10,
                 eu3_every: int = 1, term=None, matmul_rows: int = 512, eu4_final_samples: int = 4096):
        self.single = isinstance(trees, Tree)
        tree_list = [trees] if self.single else list(trees)
        self.forest: Forest = merge_trees(tree_list)
        forest = self.forest
        self.tb = tables
        dev, dt = tables.device, tables.dtype
        self.n = forest.n_players
        self.D = len(forest.decision_nodes)
        self.A = forest.max_actions
        if term is None:
            term_list = [terminal_tables(t) for t in tree_list]
        else:
            term_list = [term] if isinstance(term, TerminalTables) else list(term)
        self.term_list = term_list
        self.lookahead = False
        self.term: TerminalTables = merge_terminal_tables(term_list, forest.node_offset[:-1])
        L = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.int64, device=dev)

        # --- tree structure -------------------------------------------------
        self.roots = L(forest.roots)
        self.dec_nodes = L(forest.decision_nodes)
        self.dec_actor = L(forest.actor[forest.decision_nodes])
        children = forest.children[forest.decision_nodes]             # [D, A]
        self.act_mask = torch.as_tensor(children >= 0, device=dev)
        self.dec_children = L(np.where(children >= 0, children, 0))
        self.term_nodes = L(forest.terminal_nodes)

        max_depth = int(forest.depth.max())
        self.levels_fwd = []      # per depth >= 1: (nodes, parents, parent actor, parent row, parent action)
        for d in range(1, max_depth + 1):
            nodes = np.nonzero(forest.depth == d)[0]
            parents = forest.parent[nodes]
            self.levels_fwd.append((
                L(nodes), L(parents), L(forest.actor[parents]),
                L(forest.decision_index[parents]), L(forest.parent_action[nodes]),
            ))
        self.levels_bwd = []      # per depth, deepest first: decision rows at that depth
        for d in range(max_depth - 1, -1, -1):
            rows = np.nonzero(forest.depth[forest.decision_nodes] == d)[0]
            if len(rows):
                self.levels_bwd.append(L(rows))

        # --- end points -----------------------------------------------------
        tindex = forest.terminal_index
        self.groups = {}
        for k, nodes in self.term.nodes.items():
            players = self.term.players[k]
            in_hand = np.zeros((len(nodes), self.n), dtype=bool)
            np.put_along_axis(in_hand, players, True, axis=1)
            self.groups[k] = {
                "z": L(tindex[nodes]),            # index into the end-point axis
                "players": L(players),
                "in_hand": torch.as_tensor(in_hand, device=dev),
                "values": torch.as_tensor(self.term.values[k], dtype=dt, device=dev),   # [Z, O, n]
            }
            if k == 2:
                variant = self.term.variant if self.term.variant is not None else np.zeros(len(nodes), dtype=np.int64)
                # Rows of the two-player group that share an outcome table.
                self.groups[k]["by_variant"] = [(int(v), L(np.nonzero(variant == v)[0])) for v in np.unique(variant)]
        # Order relabelling for three-way showdowns, hero in slot j of the players.
        self.map3 = [L(order_permutation(3, p)) for p in ((0, 1, 2), (1, 0, 2), (1, 2, 0))]
        self.others3 = [(1, 2), (0, 2), (0, 1)]

        # --- state ----------------------------------------------------------
        self.regret = torch.zeros((self.D, N, self.A), dtype=dt, device=dev)
        self.strat_sum = torch.zeros((self.D, N, self.A), dtype=dt, device=dev)
        self.t = 0
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.eu4_samples, self.eu4_every, self.eu3_every = eu4_samples, eu4_every, eu3_every
        self.matmul_rows = matmul_rows
        self.eu3 = None           # cached (per-hero outcome values, onlooker order split)
        self.eu4 = None           # [4, Z4, 169, orders] running estimate of finishing-order chances
        self.eu4_count = 0        # refreshes that went into the running estimate
        self.eu4_final_samples = eu4_final_samples

    # --- end-point values ----------------------------------------------------

    def set_terminal_tables(self, term_list, lookahead: bool = True) -> None:
        """Replace the end-point values (same trees, same order), e.g. with look-ahead values."""
        term_list = [term_list] if isinstance(term_list, TerminalTables) else list(term_list)
        self.term_list = term_list
        self.lookahead = lookahead
        merged = merge_terminal_tables(term_list, self.forest.node_offset[:-1])
        for k, g in self.groups.items():
            g["values"] = torch.as_tensor(merged.values[k], dtype=self.tb.dtype, device=self.tb.device)
        self.term = merged
        self.eu3 = None
        # The four-way estimate holds finishing-order chances, not points, so it stays valid.

    def release_cache(self) -> None:
        """Hand temporary GPU buffers back to the system. Batches differ in size, and the
        Apple GPU allocator otherwise keeps a cached buffer for every size it has seen."""
        self.eu3 = None
        if self.tb.device.type == "mps":
            torch.mps.empty_cache()
        elif self.tb.device.type == "cuda":
            torch.cuda.empty_cache()

    def restart(self, t0: int = 30) -> None:
        """Keep what has been learned (regrets) but start a fresh average, e.g. after
        the end-point values changed a little."""
        self.t = t0
        self.strat_sum.zero_()

    # --- strategies ----------------------------------------------------------

    def _uniform(self) -> torch.Tensor:
        return (self.act_mask / self.act_mask.sum(dim=1, keepdim=True))[:, None, :]

    def current_strategy(self) -> torch.Tensor:
        """Regret matching: play in proportion to positive regret."""
        pos = self.regret.clamp(min=0) * self.act_mask[:, None, :]
        total = pos.sum(dim=2, keepdim=True)
        return torch.where(total > 0, pos / total.clamp(min=1e-30), self._uniform().expand_as(pos))

    def average_strategy(self) -> torch.Tensor:
        total = self.strat_sum.sum(dim=2, keepdim=True)
        return torch.where(total > 0, self.strat_sum / total.clamp(min=1e-30), self._uniform().expand_as(self.strat_sum))

    # --- passes over the tree ------------------------------------------------

    def reach(self, strategy: torch.Tensor) -> torch.Tensor:
        """R[k, node, h]: chance player k, holding class h, takes their actions on the way to node."""
        R = torch.ones((self.n, self.forest.n_nodes, N), dtype=self.tb.dtype, device=self.tb.device)
        for nodes, parents, actor, row, action in self.levels_fwd:
            R[:, nodes] = R[:, parents]
            R[actor, nodes] = R[actor, parents] * strategy[row, :, action]
        return R

    def terminal_values(self, R: torch.Tensor, refresh: bool = True, fresh_eu3: bool = False,
                        precise: bool = False) -> torch.Tensor:
        """T[i, z, h]: for player i holding h, (chance the others play to end point z) x (i's points there).

        ``precise`` re-deals the four-way showdowns for exactly these ranges with many more
        samples, instead of using the running estimate kept during the iterations."""
        n, tb = self.n, self.tb
        Rz = R[:, self.term_nodes]                       # [n, Z, 169]
        F = Rz @ tb.pc2.T                                # chance each opponent plays this line, given hero's class
        T = torch.zeros_like(F)
        # Product of F over every player except i.
        excl = torch.stack([
            torch.stack([F[k] for k in range(n) if k != i]).prod(dim=0) for i in range(n)
        ])

        for k, g in self.groups.items():
            z, players, vals = g["z"], g["players"], g["values"]
            Zk = z.shape[0]
            rows = torch.arange(Zk, device=tb.device)

            if k == 1:
                for i in range(n):
                    T[i, z] = excl[i, z] * vals[:, 0, i : i + 1]
                continue

            # Product of F over the players who folded.
            folded_prod = torch.ones((Zk, N), dtype=tb.dtype, device=tb.device)
            for q in range(n):
                folded_prod = folded_prod * torch.where(g["in_hand"][:, q : q + 1], torch.ones_like(folded_prod), F[q, z])
            reach_in = [Rz[players[:, s], z] for s in range(k)]        # ranges of the players in the hand

            if k == 2:
                a, b = players[:, 0], players[:, 1]
                ra, rb = reach_in
                ma = torch.empty((3, Zk, N), dtype=tb.dtype, device=tb.device)   # outcome split from a's side
                mb = torch.empty((3, Zk, N), dtype=tb.dtype, device=tb.device)   # from b's side
                pc = torch.empty((Zk, 3), dtype=tb.dtype, device=tb.device)      # as seen by onlookers
                for v, sel in g["by_variant"]:
                    pe, pe2, pj = tb.pe[v], tb.pe2[v], tb.pj[v]
                    for c in range(3):
                        ma[c, sel] = rb[sel] @ pe[c].T        # chance of outcome c given a's hand
                        mb[c, sel] = ra[sel] @ pe2[c].T       # chance of outcome c given b's hand
                        pc[sel, c] = ((ra[sel] @ pj[c]) * rb[sel]).sum(dim=1)
                ua = vals[rows, :, a]                                  # [Z, 3]
                ub = vals[rows, :, b]
                Ta = folded_prod * (ua.T[:, :, None] * ma).sum(dim=0)
                Tb = folded_prod * (ub.T[:, :, None] * mb).sum(dim=0)
                pc = pc / pc.sum(dim=1, keepdim=True).clamp(min=1e-30)
                for i in range(n):
                    T[i, z] = excl[i, z] * (pc * vals[:, :, i]).sum(dim=1, keepdim=True)
                T[a, z] = Ta
                T[b, z] = Tb
                continue

            if k == 3:
                if self.eu3 is None or fresh_eu3 or (refresh and self.t % self.eu3_every == 0):
                    self.eu3 = self._showdown3(reach_in, players, vals)
                hero_eu, order_prob = self.eu3
                for i in range(n):   # onlookers (only exist with four players)
                    T[i, z] = excl[i, z] * (order_prob * vals[:, :, i]).sum(dim=1, keepdim=True)
                for j in range(3):
                    x, y = self.others3[j]
                    T[players[:, j], z] = folded_prod * F[players[:, x], z] * F[players[:, y], z] * hero_eu[j]
                continue

            if k == 4:
                if precise:
                    dist = self._estimate_eu4(reach_in, self.eu4_final_samples)
                else:
                    if self.eu4 is None or (refresh and self.t % self.eu4_every == 0):
                        self._refresh_eu4(reach_in)
                    dist = self.eu4.to(tb.dtype)
                for i in range(n):
                    T[i, z] = excl[i, z] * (dist[i] * vals[:, None, :, i]).sum(dim=2)
        return T

    def _showdown3(self, reach_in, players, vals):
        """Outcome split at three-way showdowns: each contestant's expected points by hand,
        and the finishing-order chances seen by an onlooker."""
        tb = self.tb
        Zk = vals.shape[0]
        rows = torch.arange(Zk, device=tb.device)
        hero_eu = []
        order_prob = None
        for j in range(3):
            x, y = self.others3[j]
            Q = torch.empty((Zk, N * 13), dtype=tb.dtype, device=tb.device)
            # The table is large: multiply in slices to bound memory.
            for start in range(0, Zk, self.matmul_rows):
                stop = min(Zk, start + self.matmul_rows)
                pair = (reach_in[x][start:stop, :, None] * reach_in[y][start:stop, None, :]).reshape(stop - start, N * N)
                Q[start:stop] = pair @ tb.j3t
            Q = Q.reshape(Zk, N, 13)                                # joint weight by hero class and order
            u = vals[rows, :, players[:, j]][:, self.map3[j]]       # [Z, 13] hero's points, table order
            den = Q.sum(dim=2)
            eu = (Q * u[:, None, :]).sum(dim=2) / den.clamp(min=1e-30)
            hero_eu.append(torch.where(den > 0, eu, torch.zeros_like(eu)))
            if j == 0:
                order_prob = (reach_in[0][:, :, None] * Q).sum(dim=1)      # [Z, 13]
                order_prob = order_prob / order_prob.sum(dim=1, keepdim=True).clamp(min=1e-30)
        return hero_eu, order_prob

    def _refresh_eu4(self, reach_in):
        """Fold a new sample of the four-way showdowns into the running estimate.

        Refresh j gets weight j, so the estimate follows the ranges as they settle and
        its sampling noise keeps shrinking instead of staying at the level of one refresh.
        Stored at half precision: it is a sampled estimate, and batches hold many of them."""
        est = self._estimate_eu4(reach_in, self.eu4_samples)
        self.eu4_count += 1
        if self.eu4 is not None:
            old = self.eu4.to(self.tb.dtype)
            est = old + (est - old) * (2.0 / (self.eu4_count + 1.0))
        self.eu4 = est.to(torch.float16)

    def _estimate_eu4(self, reach_in, samples: int):
        """Estimate the finishing order at four-way showdowns by dealing real cards.

        For each hero: deal the three opponents hands in proportion to how often they
        get here, deal a board, then score every hero class with one of its combos
        that is still in the deck (weighted by how many such combos there are).
        Returns [4, Z4, 169, orders]: for each hero and hand, the chance of each
        finishing order."""
        tb = self.tb
        Z4, S = reach_in[0].shape[0], samples
        K = len(orderings(4))
        est = torch.zeros((4, Z4, N, K), dtype=tb.dtype, device=tb.device)
        all_classes = torch.arange(N, device=tb.device)
        per_chunk = max(1, 2048 // S)
        for hero in range(4):
            opps = [p for p in range(4) if p != hero]
            for z0 in range(0, Z4, per_chunk):
                z1 = min(Z4, z0 + per_chunk)
                m = z1 - z0
                B = m * S
                hole = []
                for p in opps:
                    w = (reach_in[p][z0:z1] * tb.prior).clamp(min=0)
                    total = w.sum(dim=1, keepdim=True)
                    w = torch.where(total > 0, w / total.clamp(min=1e-30), tb.prior.expand_as(w))
                    cls = torch.multinomial(w, S, replacement=True, generator=self.gen)        # [m, S]
                    draw = (torch.rand((m, S), device=tb.device, generator=self.gen) * tb.ncombos[cls]).long()
                    pick = torch.minimum(draw, tb.ncombos[cls] - 1)
                    hole.append(tb.class_combos[cls, pick])                                    # [m, S, 2]
                opp_cards = torch.cat(hole, dim=2).reshape(B, 6)
                srt = opp_cards.sort(dim=1).values
                clash = (srt[:, 1:] == srt[:, :-1]).any(dim=1)                                 # opponents sharing a card
                board = sample_boards(opp_cards, generator=self.gen)                           # [B, 5]
                used = torch.cat([opp_cards, board], dim=1)
                used_mask = torch.zeros((B, 52), dtype=torch.bool, device=tb.device)
                used_mask.scatter_(1, used, torch.ones_like(used, dtype=torch.bool))
                taken = used_mask[:, tb.combo_c1] | used_mask[:, tb.combo_c2]                  # [B, 2028]
                free = (~taken).reshape(B, N, 12) & tb.combo_valid[None]
                n_free = free.sum(dim=2)                                                       # live combos per class
                keys = torch.rand((B, N, 12), device=tb.device, generator=self.gen) * free
                pick = keys.argmax(dim=2)                                                      # a random live combo
                hero_cards = tb.class_combos[all_classes[None, :], pick].clamp(min=0)          # [B, 169, 2]
                hero_score = evaluate7(torch.cat([hero_cards, board[:, None, :].expand(B, N, 5)], dim=2))
                opp_score = torch.stack(
                    [evaluate7(torch.cat([opp_cards[:, 2 * q : 2 * q + 2], board], dim=1)) for q in range(3)], dim=1
                )
                scores = torch.zeros((B, N, 4), dtype=torch.int64, device=tb.device)
                scores[:, :, hero] = hero_score
                for q, p in enumerate(opps):
                    scores[:, :, p] = opp_score[:, q : q + 1]
                order = order_ids(scores.reshape(B * N, 4)).reshape(m, S, N).permute(0, 2, 1)   # [m, 169, S]
                weight = (n_free * (~clash)[:, None]).to(tb.dtype).reshape(m, S, N).permute(0, 2, 1)
                counts = torch.zeros((m, N, K), dtype=tb.dtype, device=tb.device)
                counts.scatter_add_(2, order, weight)
                total = counts.sum(dim=2, keepdim=True)
                est[hero, z0:z1] = torch.where(total > 0, counts / total.clamp(min=1e-30), torch.full_like(counts, 1.0 / K))
        return est

    def values(self, strategy: torch.Tensor, T: torch.Tensor, best_response: int | None = None):
        """Back up end-point values. Returns V[i, node, h] and, per decision, the acting player's
        value for each action.

        V is "counterfactual": it includes the chance that the *other* players play to the node
        but not the acting player's own choices on the way. At the root it is simply the expected
        points for each hand.
        """
        n = self.n
        V = torch.zeros((n, self.forest.n_nodes, N), dtype=self.tb.dtype, device=self.tb.device)
        V[:, self.term_nodes] = T
        action_values = torch.zeros((self.D, N, self.A), dtype=self.tb.dtype, device=self.tb.device)
        for rows in self.levels_bwd:
            nodes = self.dec_nodes[rows]
            actor = self.dec_actor[rows]
            kids = self.dec_children[rows]                       # [d, A]
            mask = self.act_mask[rows]                           # [d, A]
            child = V[:, kids] * mask[None, :, :, None]          # [n, d, A, 169]
            total = child.sum(dim=2)                             # others' view: sum over the actor's actions
            idx = torch.arange(len(rows), device=self.tb.device)
            own = child[actor, idx].permute(0, 2, 1)             # [d, 169, A] the actor's value per action
            action_values[rows] = own
            mixed = (own * strategy[rows]).sum(dim=2)
            if best_response is None:
                own_value = mixed
            else:
                best = torch.where(mask[:, None, :], own, torch.full_like(own, -1e30)).max(dim=2).values
                own_value = torch.where((actor == best_response)[:, None], best, mixed)
            V[:, nodes] = total
            V[actor, nodes] = own_value
        return V, action_values

    # --- iterations ----------------------------------------------------------

    def iterate(self, alpha: float = 1.5, beta: float = 0.0, gamma: float = 2.0):
        self.t += 1
        t = float(self.t)
        strategy = self.current_strategy()
        R = self.reach(strategy)
        T = self.terminal_values(R)
        V, action_values = self.values(strategy, T)
        node_value = V[self.dec_actor, self.dec_nodes]                       # [D, 169]
        instant = (action_values - node_value[:, :, None]) * self.act_mask[:, None, :]

        pos_scale = t ** alpha / (t ** alpha + 1.0)
        neg_scale = t ** beta / (t ** beta + 1.0)
        self.regret = torch.where(self.regret > 0, self.regret * pos_scale, self.regret * neg_scale) + instant
        own_reach = R[self.dec_actor, self.dec_nodes]                        # [D, 169]
        self.strat_sum = self.strat_sum * (t / (t + 1.0)) ** gamma + own_reach[:, :, None] * strategy

    def evaluate(self, strategy: torch.Tensor, precise: bool = False):
        """Expected points and best-response gain under ``strategy``.

        Returns ev [n, trees], gain [n, trees], V and R. ``precise`` re-deals four-way
        showdowns with many samples for this strategy (slower; used for final results)."""
        R = self.reach(strategy)
        T = self.terminal_values(R, refresh=False, fresh_eu3=True, precise=precise)
        V, _ = self.values(strategy, T)
        ev = (V[:, self.roots] * self.tb.prior).sum(dim=2)
        gains = []
        for i in range(self.n):
            Vb, _ = self.values(strategy, T, best_response=i)
            gains.append((Vb[i, self.roots] * self.tb.prior).sum(dim=1) - ev[i])
        return ev, torch.stack(gains), V, R

    def opponent_mass(self, R: torch.Tensor) -> torch.Tensor:
        """[n, node, h]: chance the other players play to each node, given hero holds h."""
        F = R @ self.tb.pc2.T
        return torch.stack([
            torch.stack([F[k] for k in range(self.n) if k != i]).prod(dim=0) for i in range(self.n)
        ])

    def run(self, max_iters: int = 2000, target: float = 0.0005, check_every: int = 50, min_iters: int = 200,
            log=None) -> list:
        """Iterate until every player's best-response gain is below ``target`` points in every tree.

        ``max_iters`` and ``min_iters`` count from the current iteration number. Returns the
        convergence history [(iteration, worst gain, seconds)]."""
        started = time.time()
        history = []
        first, last = self.t + min_iters, self.t + max_iters
        while self.t < last:
            self.iterate()
            if self.t % check_every == 0 or self.t == last:
                _, gain, _, _ = self.evaluate(self.average_strategy())
                worst = float(gain.max())
                history.append((self.t, worst, time.time() - started))
                if log:
                    log(f"  iter {self.t:5d}  max gain {worst:.5f}  ({time.time() - started:.1f}s)")
                if worst < target and self.t >= first:
                    break
        return history

    def solutions(self, seconds: float = 0.0, history=None) -> list[Solution]:
        """One Solution per tree, from the current average strategy."""
        strategy = self.average_strategy()
        ev, gain, V, R = self.evaluate(strategy, precise=True)
        mass = self.opponent_mass(R)
        strategy_np = strategy.cpu().numpy()
        ev_np, gain_np = ev.cpu().numpy().astype(np.float64), gain.cpu().numpy().astype(np.float64)
        V_np, R_np, mass_np = V.cpu().numpy(), R.cpu().numpy(), mass.cpu().numpy()
        forest = self.forest
        out = []
        for t, tree in enumerate(forest.trees):
            n0, n1 = forest.node_offset[t], forest.node_offset[t + 1]
            d0, d1 = forest.decision_offset[t], forest.decision_offset[t + 1]
            out.append(Solution(
                tree=tree,
                strategy=strategy_np[d0:d1, :, : tree.max_actions].copy(),
                ev=ev_np[:, t].copy(),
                node_values=V_np[:, n0:n1].copy(),
                own_reach=R_np[:, n0:n1].copy(),
                opp_mass=mass_np[:, n0:n1].copy(),
                exploitability=gain_np[:, t].copy(),
                iterations=self.t,
                seconds=seconds,
                history=list(history or []),
                term=self.term_list[t],
                lookahead=self.lookahead,
            ))
        return out

    def solve(self, max_iters: int = 2000, target: float = 0.0005, check_every: int = 50, min_iters: int = 200,
              log=None):
        """Run to convergence and return the Solution (single tree) or a list of Solutions."""
        started = time.time()
        history = self.run(max_iters=max_iters, target=target, check_every=check_every, min_iters=min_iters, log=log)
        solutions = self.solutions(seconds=time.time() - started, history=history)
        return solutions[0] if self.single else solutions
