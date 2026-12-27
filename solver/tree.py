"""Preflop betting tree.

``build_tree`` plays out every betting sequence a template allows and records
it as flat arrays the solver can work on in bulk.

Rules implemented
-----------------
* Blinds are posted before anyone acts; a player who cannot cover a blind is
  all-in for what they have. The amount to call is still a full big blind.
* A raise that is smaller than the previous raise (a short all-in) does not
  reopen the betting for players who have already acted: they may only call
  or fold.
* A player facing only all-in opponents never has to put in more than the
  largest of those all-ins.
* The hand ends when one player is left (everyone else folded) or when
  nobody has a decision left. In the second case the remaining players go to
  showdown; chips that could not be matched are returned by the side-pot
  calculation in ``terminal.py``.

A *template* decides which options are offered at each decision. This module
ships the two short-stack templates; the deeper templates are added on top of
the same engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import UNIT, Setup


@dataclass(frozen=True)
class Action:
    kind: str   # "fold", "check", "call", "raise", "allin"
    to: int     # the player's total chips in the pot after the action

    def label(self) -> str:
        amount = f"{self.to / UNIT:g}"
        return {
            "fold": "Fold",
            "check": "Check",
            "call": f"Call {amount}",
            "raise": f"Raise {amount}",
            "allin": f"All-in {amount}",
        }[self.kind]

    def short(self) -> str:
        amount = f"{self.to / UNIT:g}"
        return {"fold": "F", "check": "X", "call": "C", "raise": f"R{amount}", "allin": "A"}[self.kind]


@dataclass(frozen=True)
class Template:
    """Which betting options the tree offers.

    Sizes that depend on depth are given as ((max effective stack in bb, size), ...):
    the first row whose limit is at least the player's effective stack applies.
    A player's effective stack is the most they can lose: the smaller of their own
    stack and the biggest stack still in the hand.

    open_sizes       raise-to (bb) for the first raiser.
    sb_open_sizes    the same for the small blind when folded to (None = open_sizes).
    bb_iso_sizes     the big blind's raise-to (bb) over limps (None = open_sizes).
    threebet_ip / threebet_oop   3-bet size as a multiple of the raise faced, for a
                     player who will have position on the raiser after the flop / who
                     will not. 0 = no sized 3-bet.
    fourbet          4-bet size as a multiple of the 3-bet faced. 0 = none.
                     Beyond a 4-bet the only raise is all-in.
    limp_sb / limp_other   whether calling the big blind unraised is offered.
    flat_call        whether a player may call a raise without moving all-in.
    allin_max_bb     allin_max_bb[k] is the biggest stack for which moving all-in is
                     offered as the (k+1)-th raise (open, 3-bet, 4-bet, ...). Past the
                     end of the tuple all-in is always offered.
    shove_only_below_bb   with an effective stack below this, the only raise is all-in.
    allin_fraction   a sized raise that commits more than this share of the raiser's
                     stack is replaced by all-in.
    """

    name: str
    open_sizes: tuple[tuple[float, float], ...] = ()
    sb_open_sizes: tuple[tuple[float, float], ...] | None = None
    bb_iso_sizes: tuple[tuple[float, float], ...] | None = None
    threebet_ip: float = 0.0
    threebet_oop: float = 0.0
    fourbet: float = 0.0
    limp_sb: bool = False
    limp_other: bool = False
    flat_call: bool = True
    allin_max_bb: tuple[float, ...] = ()
    shove_only_below_bb: float = 0.0
    allin_fraction: float = 0.4

    @staticmethod
    def _pick(rows, eff_bb: float) -> float | None:
        for limit, size in rows:
            if eff_bb <= limit:
                return size
        return None

    def allin_offered(self, level: int, stack_bb: float, eff_bb: float) -> bool:
        if eff_bb < self.shove_only_below_bb:
            return True
        return level >= len(self.allin_max_bb) or stack_bb <= self.allin_max_bb[level]

    def sized_raises(self, state: "State", player: int, setup: Setup, eff_bb: float) -> list[int]:
        """Raise-to amounts (chip units) this template offers, before legality checks."""
        if eff_bb < self.shove_only_below_bb:
            return []
        level = state.n_raises
        if level == 0:
            rows = self.open_sizes
            if player == setup.sb_seat and self.sb_open_sizes is not None:
                rows = self.sb_open_sizes
            # Players who limped in ahead (the small blind completing counts).
            limpers = sum(
                1 for q in range(setup.n)
                if q != player and q != setup.bb_seat and not state.folded[q] and state.contrib[q] >= setup.bb
            )
            if player == setup.bb_seat and self.bb_iso_sizes is not None:
                rows = self.bb_iso_sizes
                limpers = max(0, limpers - 1)       # the iso size already assumes one limper
            size = self._pick(rows, eff_bb)
            return [] if size is None else [int(round((size + limpers) * UNIT))]
        if level == 1:
            raiser = max(range(setup.n), key=lambda q: (state.contrib[q], -q) if not state.folded[q] else (-1, 0))
            mult = self.threebet_ip if has_position(player, raiser, setup.n) else self.threebet_oop
        elif level == 2:
            mult = self.fourbet
        else:
            mult = 0.0
        return [int(round(mult * state.bet))] if mult > 0 else []


def has_position(player: int, other: int, n: int) -> bool:
    """Whether ``player`` acts after ``other`` once the flop is dealt.

    Postflop the small blind acts first, then the big blind, then the rest in
    preflop order; the button acts last (heads-up the small blind is the button).
    """
    if n == 2:
        return player == 0
    order = {q: (q - (n - 2)) % n for q in range(n)}     # SB -> 0, BB -> 1, then CO.., BTN last
    return order[player] > order[other]


INF = float("inf")

# Short-stack templates.
PUSHFOLD = Template("pushfold")                    # fold / all-in; call or re-shove over a shove
JAMFOLD = Template("jamfold", flat_call=False)     # every non-fold action is all-in (classic Nash model)

# Full preflop tree: small opens, small-blind limps, 3-bets, 4-bets, all-in when stacks allow.
RAISE = Template(
    "raise",
    open_sizes=((25, 2.0), (60, 2.2), (INF, 2.5)),
    sb_open_sizes=((25, 2.5), (INF, 3.0)),
    bb_iso_sizes=((25, 3.0), (INF, 3.5)),
    threebet_ip=3.0,
    threebet_oop=3.8,
    fourbet=2.3,
    limp_sb=True,
    allin_max_bb=(20, 40, 80),
    shove_only_below_bb=8.0,
)

TEMPLATES = {t.name: t for t in (PUSHFOLD, JAMFOLD, RAISE)}
SHOVE_FOLD_BELOW_BB = 8.0


def pick_template(setup: Setup) -> Template:
    """Template for ``setup.template``; "auto" chooses by stack depth.

    The most any player can lose is the second-biggest stack. When that is small the
    shove/fold tree is the right model; otherwise the full preflop tree is used.

    The boundary is where the full tree starts offering a 2bb open. Below it the two
    trees give the same values (within 0.07 points). From 8bb up they drift apart:
    with equal stacks the full tree folds about 10 percentage points more hands first
    in, and values differ by 0.13 points at 8bb and 0.34 at 12bb.
    """
    if setup.template != "auto":
        return TEMPLATES[setup.template]
    at_risk = sorted(setup.stacks_bb)[-2]
    return PUSHFOLD if at_risk < SHOVE_FOLD_BELOW_BB else RAISE


@dataclass
class State:
    contrib: list[int]
    folded: list[bool]
    allin: list[bool]
    pending: list[bool]    # still has to act in this betting round
    reopened: list[bool]   # may raise (has not acted since the last full raise)
    bet: int               # amount everyone has to match
    last_raise: int        # size of the last full raise (the minimum next raise)
    n_raises: int          # number of full raises so far

    def copy(self) -> "State":
        return State(
            list(self.contrib), list(self.folded), list(self.allin), list(self.pending),
            list(self.reopened), self.bet, self.last_raise, self.n_raises,
        )


@dataclass
class Tree:
    setup: Setup
    template: Template
    actor: np.ndarray            # [N] acting player, -1 at end points
    parent: np.ndarray           # [N]
    parent_action: np.ndarray    # [N] index of the action that led here
    depth: np.ndarray            # [N]
    children: np.ndarray         # [N, A] child node per action, -1 where unused
    actions: list[list[Action]]  # per node
    contrib: np.ndarray          # [N, n] chips each player has put in
    folded: np.ndarray           # [N, n] bool
    allin: np.ndarray            # [N, n] bool
    decision_nodes: np.ndarray = field(default=None)   # [D] node ids
    terminal_nodes: np.ndarray = field(default=None)   # [Z] node ids
    decision_index: np.ndarray = field(default=None)   # [N] row in strategy tensors, -1 if end point
    terminal_index: np.ndarray = field(default=None)   # [N]

    @property
    def n_nodes(self) -> int:
        return len(self.actor)

    @property
    def n_players(self) -> int:
        return self.setup.n

    @property
    def max_actions(self) -> int:
        return self.children.shape[1]

    def path(self, node: int) -> list[tuple[int, Action]]:
        """The (player, action) sequence from the root to ``node``."""
        steps = []
        while self.parent[node] >= 0:
            parent = self.parent[node]
            steps.append((int(self.actor[parent]), self.actions[parent][self.parent_action[node]]))
            node = parent
        return steps[::-1]

    def path_label(self, node: int) -> str:
        seats = self.setup.seats
        steps = [f"{seats[p]} {a.label()}" for p, a in self.path(node)]
        return " > ".join(steps) if steps else "(start)"

    def find(self, *kinds: str) -> int:
        """Follow action kinds from the root, e.g. ``tree.find("allin", "fold", "call")``."""
        node = 0
        for kind in kinds:
            matches = [i for i, a in enumerate(self.actions[node]) if a.kind == kind]
            if len(matches) != 1:
                raise KeyError(f"no unique '{kind}' at {self.path_label(node)}")
            node = int(self.children[node, matches[0]])
        return node


def _call_target(state: State, player: int, n: int) -> int:
    """Total contribution ``player`` has to reach to stay in."""
    others = [q for q in range(n) if q != player and not state.folded[q]]
    if any(not state.allin[q] for q in others):
        return state.bet
    return max(state.contrib[q] for q in others)


def legal_actions(state: State, player: int, setup: Setup, template: Template) -> list[Action]:
    n, stack = setup.n, setup.stacks[player]
    have = state.contrib[player]
    left = stack - have
    target = _call_target(state, player, n)
    call_amount = max(0, min(left, target - have))
    can_respond = any(q != player and not state.folded[q] and not state.allin[q] for q in range(n))
    may_raise = state.reopened[player] and left > call_amount and can_respond
    others = [setup.stacks[q] for q in range(n) if q != player and not state.folded[q]]
    eff_bb = min(stack, max(others)) / UNIT if others else stack / UNIT

    actions: list[Action] = []
    if call_amount > 0:
        actions.append(Action("fold", have))

    if call_amount == 0:
        actions.append(Action("check", have))
    elif call_amount == left:
        actions.append(Action("allin", stack))            # calling puts the player all-in
    else:
        unraised = state.n_raises == 0 and state.bet == setup.bb and target == setup.bb
        if unraised:
            limp_ok = template.limp_sb if player == setup.sb_seat else template.limp_other
            if limp_ok:
                actions.append(Action("call", have + call_amount))
        elif template.flat_call or not may_raise:
            actions.append(Action("call", have + call_amount))

    if may_raise:
        min_to = state.bet + state.last_raise
        tos: set[int] = set()
        want_allin = template.allin_offered(state.n_raises, stack / UNIT, eff_bb)
        for to in template.sized_raises(state, player, setup, eff_bb):
            to = max(to, min_to)
            if to >= stack or to > template.allin_fraction * stack:
                want_allin = True
            else:
                tos.add(to)
        if not tos:
            want_allin = True       # never leave a player who may raise without any raise
        for to in sorted(tos):
            actions.append(Action("raise", to))
        if want_allin and not any(a.kind == "allin" for a in actions):
            actions.append(Action("allin", stack))
    return actions


def apply_action(state: State, player: int, action: Action, setup: Setup) -> State:
    s = state.copy()
    n, stack = setup.n, setup.stacks[player]
    s.pending[player] = False
    s.reopened[player] = False
    if action.kind == "fold":
        s.folded[player] = True
        return s
    if action.kind == "check":
        return s
    s.contrib[player] = action.to
    s.allin[player] = action.to >= stack
    if action.to > s.bet:                                  # a raise (possibly a short all-in)
        increase = action.to - s.bet
        full = increase >= s.last_raise
        s.bet = action.to
        if full:
            s.last_raise = increase
            s.n_raises += 1
        for q in range(n):
            if q != player and not s.folded[q] and not s.allin[q]:
                s.pending[q] = True
                if full:
                    s.reopened[q] = True
    return s


def build_tree(setup: Setup, template: Template | None = None) -> Tree:
    template = template or pick_template(setup)
    n, stacks = setup.n, setup.stacks

    contrib = [0] * n
    contrib[setup.sb_seat] = min(stacks[setup.sb_seat], setup.sb)
    contrib[setup.bb_seat] = min(stacks[setup.bb_seat], setup.bb)
    allin = [contrib[p] >= stacks[p] for p in range(n)]
    root_state = State(
        contrib=contrib, folded=[False] * n, allin=allin, pending=[not a for a in allin],
        reopened=[True] * n, bet=setup.bb, last_raise=setup.bb, n_raises=0,
    )

    actor, parent, parent_action, depth = [], [], [], []
    node_actions: list[list[Action]] = []
    node_children: list[list[int]] = []
    node_state: list[State] = []

    def next_decision(state: State, start: int):
        """Advance to the next player with a real choice. Returns (state, player, actions)
        or (state, -1, []) when the hand is over."""
        if sum(not f for f in state.folded) == 1:
            return state, -1, []
        for step in range(n):
            q = (start + step) % n
            if state.folded[q] or state.allin[q] or not state.pending[q]:
                continue
            options = legal_actions(state, q, setup, template)
            if len(options) >= 2:
                return state, q, options
            # Zero or one option: nothing to decide, so resolve it and look again.
            state = apply_action(state, q, options[0], setup) if options else state.copy()
            state.pending[q] = False
            return next_decision(state, (q + 1) % n)
        return state, -1, []

    def add(state: State, start: int, par: int, par_action: int, d: int) -> int:
        state, player, options = next_decision(state, start)
        node = len(actor)
        actor.append(player)
        parent.append(par)
        parent_action.append(par_action)
        depth.append(d)
        node_actions.append(options)
        node_children.append([])
        node_state.append(state)
        for i, action in enumerate(options):
            child = add(apply_action(state, player, action, setup), (player + 1) % n, node, i, d + 1)
            node_children[node].append(child)
        return node

    add(root_state, 0, -1, -1, 0)

    n_nodes = len(actor)
    max_actions = max((len(a) for a in node_actions), default=0)
    children = np.full((n_nodes, max(max_actions, 1)), -1, dtype=np.int64)
    for node, kids in enumerate(node_children):
        children[node, : len(kids)] = kids
    actor_arr = np.array(actor, dtype=np.int64)
    decision_nodes = np.nonzero(actor_arr >= 0)[0]
    terminal_nodes = np.nonzero(actor_arr < 0)[0]
    decision_index = np.full(n_nodes, -1, dtype=np.int64)
    decision_index[decision_nodes] = np.arange(len(decision_nodes))
    terminal_index = np.full(n_nodes, -1, dtype=np.int64)
    terminal_index[terminal_nodes] = np.arange(len(terminal_nodes))

    return Tree(
        setup=setup,
        template=template,
        actor=actor_arr,
        parent=np.array(parent, dtype=np.int64),
        parent_action=np.array(parent_action, dtype=np.int64),
        depth=np.array(depth, dtype=np.int64),
        children=children,
        actions=node_actions,
        contrib=np.array([s.contrib for s in node_state], dtype=np.int64),
        folded=np.array([s.folded for s in node_state], dtype=bool),
        allin=np.array([s.allin for s in node_state], dtype=bool),
        decision_nodes=decision_nodes,
        terminal_nodes=terminal_nodes,
        decision_index=decision_index,
        terminal_index=terminal_index,
    )


@dataclass
class Forest:
    """Several trees with the same number of players, laid side by side so they can be
    solved in one batch. Node ids of tree t are shifted by ``node_offset[t]``."""

    trees: list[Tree]
    actor: np.ndarray
    parent: np.ndarray
    parent_action: np.ndarray
    depth: np.ndarray
    children: np.ndarray
    decision_nodes: np.ndarray
    terminal_nodes: np.ndarray
    decision_index: np.ndarray
    terminal_index: np.ndarray
    node_offset: np.ndarray      # [T + 1]
    decision_offset: np.ndarray  # [T + 1]

    @property
    def n_nodes(self) -> int:
        return len(self.actor)

    @property
    def n_players(self) -> int:
        return self.trees[0].n_players

    @property
    def max_actions(self) -> int:
        return self.children.shape[1]

    @property
    def roots(self) -> np.ndarray:
        return self.node_offset[:-1]


def merge_trees(trees: list[Tree]) -> Forest:
    if len({t.n_players for t in trees}) != 1:
        raise ValueError("all trees in a forest need the same number of players")
    node_offset = np.concatenate([[0], np.cumsum([t.n_nodes for t in trees])]).astype(np.int64)
    decision_offset = np.concatenate([[0], np.cumsum([len(t.decision_nodes) for t in trees])]).astype(np.int64)
    width = max(t.max_actions for t in trees)
    children = np.full((node_offset[-1], width), -1, dtype=np.int64)
    parent = np.empty(node_offset[-1], dtype=np.int64)
    for t, off in zip(trees, node_offset[:-1]):
        block = t.children.copy()
        block[block >= 0] += off
        children[off : off + t.n_nodes, : t.max_actions] = block
        parent[off : off + t.n_nodes] = np.where(t.parent >= 0, t.parent + off, -1)
    actor = np.concatenate([t.actor for t in trees])
    decision_nodes = np.nonzero(actor >= 0)[0]
    terminal_nodes = np.nonzero(actor < 0)[0]
    decision_index = np.full(len(actor), -1, dtype=np.int64)
    decision_index[decision_nodes] = np.arange(len(decision_nodes))
    terminal_index = np.full(len(actor), -1, dtype=np.int64)
    terminal_index[terminal_nodes] = np.arange(len(terminal_nodes))
    return Forest(
        trees=trees,
        actor=actor,
        parent=parent,
        parent_action=np.concatenate([t.parent_action for t in trees]),
        depth=np.concatenate([t.depth for t in trees]),
        children=children,
        decision_nodes=decision_nodes,
        terminal_nodes=terminal_nodes,
        decision_index=decision_index,
        terminal_index=terminal_index,
        node_offset=node_offset,
        decision_offset=decision_offset,
    )


def describe(tree: Tree) -> str:
    """One line per node, for debugging small trees."""
    lines = []
    for node in range(tree.n_nodes):
        if tree.actor[node] >= 0:
            options = ", ".join(a.label() for a in tree.actions[node])
            lines.append(f"{node:4d}  {tree.path_label(node)}  ->  {tree.setup.seats[tree.actor[node]]}: {options}")
        else:
            left = [tree.setup.seats[p] for p in range(tree.n_players) if not tree.folded[node, p]]
            pot = tree.contrib[node].sum() / UNIT
            lines.append(f"{node:4d}  {tree.path_label(node)}  =>  end, in: {'/'.join(left)}, pot {pot:g}")
    return "\n".join(lines)
