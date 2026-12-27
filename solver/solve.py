"""Solve one table setup and print or save the result.

    python -m solver.solve --stacks 12,8,15,5
    python -m solver.solve --stacks 10,10,10 --template jamfold --charts

Stacks are in big blinds, in acting order: CO,BTN,SB,BB (4 players),
BTN,SB,BB (3 players) or SB,BB (2 players).
"""

from __future__ import annotations

import argparse
import functools

import numpy as np
import torch

from . import cards
from .cfr import Solution, Solver, Tables
from .equity import default_device
from .future import default_grid, lookahead_tables
from .config import DEFAULT_PAYOUTS, Setup
from .icm import icm
from .tree import TEMPLATES, build_tree, pick_template


@functools.lru_cache(maxsize=2)
def default_tables(device: str = "cpu") -> Tables:
    """Outcome tables on ``device``, with the fitted postflop model if one has been saved."""
    from .calibrate import load_model

    return Tables(device=device, model=load_model())


def solve_setup(setup: Setup, tables: Tables | None = None, template=None, max_iters: int = 2000,
                target: float = 0.0005, check_every: int = 50, seed: int = 0, log=None, grid="auto") -> Solution:
    """Solve one setup.

    ``grid`` supplies look-ahead values for the hands that follow: "auto" uses the
    saved grid if one has been built, None solves this hand with plain ICM.
    """
    tables = tables or default_tables()
    tree = build_tree(setup, template or pick_template(setup))
    if len(tree.decision_nodes) == 0:
        raise ValueError("nobody has a decision in this setup (everyone is all-in from the blinds)")
    if grid == "auto":
        grid = default_grid()
    solver = Solver(tree, tables, seed=seed)
    if grid is not None and not setup.chip_ev:
        solver.set_terminal_tables(lookahead_tables(tree, grid, base=solver.term_list[0]))
    return solver.solve(max_iters=max_iters, target=target, check_every=check_every, log=log)


def action_frequencies(solution: Solution, node: int) -> np.ndarray:
    """Share of the acting player's range that takes each action at this decision."""
    row = solution.tree.decision_index[node]
    weight = solution.range_at(node)
    return (weight[:, None] * solution.strategy[row]).sum(axis=0)


def format_summary(solution: Solution) -> str:
    setup = solution.tree.setup
    now = icm(np.array(setup.stacks_bb), setup.payouts) if not setup.chip_ev else np.array(setup.stacks_bb)
    unit = "bb" if setup.chip_ev else "pts"
    values = "look-ahead values" if solution.lookahead else "plain ICM (this hand only)"
    lines = [
        f"Setup: {setup.label()}   template: {solution.tree.template.name}   end points: {values}",
        f"Solved in {solution.iterations} iterations, {solution.seconds:.1f}s; "
        f"largest possible gain from deviating: {solution.max_exploitability:.4f} {unit}",
        "",
        f"{'seat':<5}{'stack':>8}{'now':>9}{'this hand':>11}{'change':>9}{'can gain':>10}",
    ]
    for p, seat in enumerate(setup.seats):
        lines.append(
            f"{seat:<5}{setup.stacks_bb[p]:>8g}{now[p]:>9.3f}{solution.ev[p]:>11.3f}"
            f"{solution.ev[p] - now[p]:>+9.3f}{solution.exploitability[p]:>10.4f}"
        )
    lines.append(f"{'':<5}{'':>8}{now.sum():>9.3f}{solution.ev.sum():>11.3f}")
    return "\n".join(lines)


def format_node(solution: Solution, node: int, chart: bool = True) -> str:
    tree = solution.tree
    row = tree.decision_index[node]
    seat = tree.setup.seats[tree.actor[node]]
    freq = action_frequencies(solution, node)
    parts = [f"{a.label()} {100 * freq[i]:.1f}%" for i, a in enumerate(tree.actions[node])]
    lines = [f"[{tree.path_label(node)}]  {seat} to act:  " + "   ".join(parts)]
    if chart:
        for i, action in enumerate(tree.actions[node]):
            if action.kind == "fold":
                continue
            lines.append(f"  {action.label()} (% of the time, by hand)")
            lines.append(cards.grid_text(solution.strategy[row, :, i]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Solve one preflop setup.")
    parser.add_argument("--stacks", required=True, help="stacks in bb, in acting order, e.g. 12,8,15,5")
    parser.add_argument("--template", default="auto", choices=["auto", *TEMPLATES])
    parser.add_argument("--payouts", default=",".join(f"{p:g}" for p in DEFAULT_PAYOUTS))
    parser.add_argument("--chip-ev", action="store_true", help="maximise chips instead of points")
    parser.add_argument("--no-lookahead", action="store_true", help="value end points with plain ICM (ignore later hands)")
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--target", type=float, default=0.0005, help="stop when nobody can gain more than this")
    parser.add_argument("--device", default=default_device(), help="cpu, mps (Apple GPU) or cuda")
    parser.add_argument("--charts", action="store_true", help="print a 13x13 chart for every decision")
    parser.add_argument("--max-nodes", type=int, default=12, help="how many decisions to print")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    setup = Setup(
        stacks_bb=tuple(float(s) for s in args.stacks.split(",")),
        payouts=tuple(float(p) for p in args.payouts.split(",")),
        template=args.template,
        chip_ev=args.chip_ev,
    )
    torch.set_grad_enabled(False)
    solution = solve_setup(
        setup, tables=default_tables(args.device), max_iters=args.iters, target=args.target,
        log=None if args.quiet else print, grid=None if args.no_lookahead else "auto",
    )
    print()
    print(format_summary(solution))
    print()
    for node in solution.tree.decision_nodes[: args.max_nodes]:
        print(format_node(solution, int(node), chart=args.charts))
        print()
    return solution


if __name__ == "__main__":
    main()
