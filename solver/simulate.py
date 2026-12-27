"""Independent check of a solution by dealing real cards.

The solver works on hand classes with precomputed tables and a few
approximations (see ``cfr.py``). This module shares none of that: it deals
actual hole cards and boards, follows the solved strategies, ranks the real
hands at showdown and scores points. Agreement between the two is the main
evidence that the solver's numbers can be trusted.

``simulate_ev``          expected points per player under the solved strategies.
``best_response_gain``   how much a player can really gain by deviating: a
                         counter-strategy is fitted on one set of deals and
                         scored on a fresh set, so the result is an honest
                         lower bound on true exploitability.
"""

from __future__ import annotations

import numpy as np
import torch

from . import cards
from .cfr import Solution
from .equity import order_ids
from .evaluator import evaluate7
from .terminal import terminal_tables

_CLASS_OF = np.zeros((52, 52), dtype=np.int64)
for _a in range(52):
    for _b in range(52):
        if _a != _b:
            _CLASS_OF[_a, _b] = cards.class_of(_a, _b)

# order_ids lists two-player results as (tie, first wins, second wins);
# the value tables use (first wins, tie, second wins).
_ORD2_TO_CHANNEL = np.array([1, 0, 2], dtype=np.int64)


class _Deals:
    """A batch of real deals with everything needed to score a tree."""

    def __init__(self, solution: Solution, n_deals: int, gen: torch.Generator, device):
        tree = solution.tree
        n = tree.n_players
        deck = torch.rand((n_deals, 52), generator=gen, device=device).argsort(dim=1)
        hole = deck[:, : 2 * n].reshape(n_deals, n, 2)
        board = deck[:, 2 * n : 2 * n + 5]
        class_of = torch.as_tensor(_CLASS_OF, device=device)
        self.cls = class_of[hole[:, :, 0], hole[:, :, 1]]                          # [B, n]
        seven = torch.cat([hole, board[:, None, :].expand(n_deals, n, 5)], dim=2)
        self.score = evaluate7(seven)                                               # [B, n]
        self.n_deals = n_deals

        # Points at every end point for every deal: [B, Z, n]
        tables = solution.term if solution.term is not None else terminal_tables(tree)
        Z = len(tree.terminal_nodes)
        self.points = torch.zeros((n_deals, Z, n), dtype=torch.float64, device=device)
        for k, nodes in tables.nodes.items():
            z = torch.as_tensor(tree.terminal_index[nodes], device=device)
            values = torch.as_tensor(tables.values[k], device=device)              # [Zk, O, n]
            if k == 1:
                self.points[:, z] = values[:, 0][None]
                continue
            players = torch.as_tensor(tables.players[k], device=device)            # [Zk, k]
            scores = self.score[:, players]                                         # [B, Zk, k]
            order = order_ids(scores.reshape(-1, k)).reshape(n_deals, -1)
            if k == 2:
                order = torch.as_tensor(_ORD2_TO_CHANNEL, device=device)[order]
            self.points[:, z] = values[torch.arange(len(nodes), device=device)[None, :], order]


def _levels(tree):
    max_depth = int(tree.depth.max())
    forward = [np.nonzero(tree.depth == d)[0] for d in range(1, max_depth + 1)]
    backward = [
        tree.decision_nodes[tree.depth[tree.decision_nodes] == d] for d in range(max_depth - 1, -1, -1)
    ]
    return forward, [b for b in backward if len(b)]


def _action_probs(solution: Solution, deals: _Deals, node: int, device) -> torch.Tensor:
    """[B, A] chance of each action at ``node`` for the class the acting player holds in each deal."""
    tree = solution.tree
    strategy = torch.as_tensor(solution.strategy[tree.decision_index[node]], dtype=torch.float64, device=device)
    return strategy[deals.cls[:, tree.actor[node]]]


def _reach(solution: Solution, deals: _Deals, device, skip_player: int | None = None) -> torch.Tensor:
    """[B, N] chance play reaches each node in each deal (optionally ignoring one player's choices)."""
    tree = solution.tree
    reach = torch.ones((deals.n_deals, tree.n_nodes), dtype=torch.float64, device=device)
    forward, _ = _levels(tree)
    for nodes in forward:
        for node in nodes:
            parent, action = tree.parent[node], tree.parent_action[node]
            if tree.actor[parent] == skip_player:
                reach[:, node] = reach[:, parent]
            else:
                reach[:, node] = reach[:, parent] * _action_probs(solution, deals, parent, device)[:, action]
    return reach


def _chunk_size(tree, requested: int) -> int:
    """Keep the per-chunk points array (deals x end points x players) to a modest size."""
    cells = max(1, len(tree.terminal_nodes) * tree.n_players)
    return max(1_000, min(requested, 12_000_000 // cells))


def simulate_ev(solution: Solution, n_deals: int = 200_000, seed: int = 0, device="cpu", chunk: int = 50_000):
    """Expected points per player by dealing real cards. Returns (mean [n], standard error [n])."""
    tree = solution.tree
    chunk = _chunk_size(tree, chunk)
    gen = torch.Generator(device=device).manual_seed(seed)
    term_nodes = torch.as_tensor(tree.terminal_nodes, device=device)
    samples = []
    done = 0
    while done < n_deals:
        b = min(chunk, n_deals - done)
        deals = _Deals(solution, b, gen, device)
        reach = _reach(solution, deals, device)[:, term_nodes]                      # [B, Z]
        samples.append((reach[:, :, None] * deals.points).sum(dim=1))               # [B, n]
        done += b
    per_deal = torch.cat(samples)
    mean = per_deal.mean(dim=0).cpu().numpy()
    sem = (per_deal.std(dim=0) / np.sqrt(len(per_deal))).cpu().numpy()
    return mean, sem


def _backup(solution: Solution, deals: _Deals, player: int, device, policy: dict) -> torch.Tensor:
    """W[b, node]: hero's points in deal b from ``node`` on.

    Opponents follow the solution. At hero's decisions, hero follows ``policy``
    (node -> [169] action index, -1 meaning "play the solution with this hand")
    where given and the solution elsewhere.
    """
    tree = solution.tree
    W = torch.zeros((deals.n_deals, tree.n_nodes), dtype=torch.float64, device=device)
    W[:, torch.as_tensor(tree.terminal_nodes, device=device)] = deals.points[:, :, player]
    hero_cls = deals.cls[:, player]
    rows = torch.arange(deals.n_deals, device=device)
    _, backward = _levels(tree)
    for nodes in backward:
        for node in nodes:
            node = int(node)
            n_act = len(tree.actions[node])
            child = W[:, torch.as_tensor(tree.children[node, :n_act], device=device)]   # [B, A]
            mixed = (child * _action_probs(solution, deals, node, device)[:, :n_act]).sum(dim=1)
            if tree.actor[node] == player and node in policy:
                choice = policy[node][hero_cls]
                picked = child[rows, choice.clamp(min=0)]
                W[:, node] = torch.where(choice >= 0, picked, mixed)
            else:
                W[:, node] = mixed
    return W


def fit_counter_strategy(solution: Solution, player: int, n_fit: int = 400_000, seed: int = 0,
                         device="cpu", chunk: int = 100_000, min_z: float = 0.0) -> dict:
    """Counter-strategy for ``player`` against the solution, fitted on real deals.

    For every decision and hand, switch to the action that did best on the fit
    deals. With ``min_z`` > 0, switch only when its advantage over the
    solution's own play is at least that many standard errors, and keep playing
    the solution otherwise. Hero's decisions are fixed deepest first; each pass
    replays the same deals.
    """
    tree = solution.tree
    chunk = _chunk_size(tree, chunk)
    hero_nodes = [int(v) for v in tree.decision_nodes if tree.actor[v] == player]
    depths = sorted({int(tree.depth[v]) for v in hero_nodes}, reverse=True)
    n_chunks = -(-n_fit // chunk)
    policy: dict = {}
    for depth in depths:
        level = [v for v in hero_nodes if tree.depth[v] == depth]
        zeros = lambda v: torch.zeros((cards.N_CLASSES, len(tree.actions[v])), dtype=torch.float64, device=device)
        s1 = {v: zeros(v) for v in level}       # sum of (action - solution) advantage
        s2 = {v: zeros(v) for v in level}       # sum of squares
        count = torch.zeros(cards.N_CLASSES, dtype=torch.float64, device=device)
        for c in range(n_chunks):
            gen = torch.Generator(device=device).manual_seed(seed * 1_000_003 + c)
            deals = _Deals(solution, chunk, gen, device)
            opp_reach = _reach(solution, deals, device, skip_player=player)
            W = _backup(solution, deals, player, device, policy)
            hero_cls = deals.cls[:, player]
            count.index_add_(0, hero_cls, torch.ones(chunk, dtype=torch.float64, device=device))
            for v in level:
                n_act = len(tree.actions[v])
                kids = torch.as_tensor(tree.children[v, :n_act], device=device)
                child = W[:, kids]
                mixed = (child * _action_probs(solution, deals, v, device)[:, :n_act]).sum(dim=1, keepdim=True)
                adv = opp_reach[:, v : v + 1] * (child - mixed)
                s1[v].index_add_(0, hero_cls, adv)
                s2[v].index_add_(0, hero_cls, adv * adv)
        n = count.clamp(min=2)[:, None]
        for v in level:
            mean = s1[v] / n
            var = (s2[v] / n - mean * mean).clamp(min=0)
            z = mean / (var / n).sqrt().clamp(min=1e-12)
            best = mean.argmax(dim=1)
            clear = (z.gather(1, best[:, None]).squeeze(1) >= min_z) & (count > 0)
            policy[v] = torch.where(clear, best, torch.full_like(best, -1))
    return policy


def best_response_gain(solution: Solution, player: int, n_fit: int = 400_000, n_test: int = 400_000,
                       seed: int = 0, device="cpu", chunk: int = 100_000, min_z: float = 0.0):
    """Points ``player`` gains by switching to a fitted counter-strategy, measured on fresh deals.

    Returns (gain, standard error, changed) where ``changed`` counts hand-decisions
    at which the counter-strategy does something the solution rarely does.

    How to read it: the counter-strategy is fitted on one set of real deals and
    scored on another, so the gain is an honest lower bound on what a perfect
    opponent could gain. Fitting noise makes it pick slightly wrong actions on
    close decisions, which costs a little; with more fit deals that cost shrinks
    and real weaknesses of about (8 points / sqrt(deals per hand)) or more per
    decision are picked up.
    """
    tree = solution.tree
    chunk = _chunk_size(tree, chunk)
    policy = fit_counter_strategy(solution, player, n_fit=n_fit, seed=seed, device=device, chunk=chunk, min_z=min_z)
    changed = 0
    for node, choice in policy.items():
        row = torch.as_tensor(solution.strategy[tree.decision_index[node]], device=device)
        prob = row.gather(1, choice.clamp(min=0)[:, None]).squeeze(1)
        changed += int(((choice >= 0) & (prob < 0.5)).sum())
    gen = torch.Generator(device=device).manual_seed(seed * 1_000_003 + 999_983)
    diffs = []
    done = 0
    while done < n_test:
        b = min(chunk, n_test - done)
        deals = _Deals(solution, b, gen, device)
        base = _backup(solution, deals, player, device, {})[:, 0]
        counter = _backup(solution, deals, player, device, policy)[:, 0]
        diffs.append(counter - base)
        done += b
    diff = torch.cat(diffs)
    return float(diff.mean()), float(diff.std() / np.sqrt(len(diff))), changed
