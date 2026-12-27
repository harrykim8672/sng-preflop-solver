"""Fit the postflop model to reference frequencies.

The postflop model (``postflop_model.py``) has a handful of parameters. This
tool solves a few chip-EV setups with a candidate set of parameters, compares
chosen action frequencies with reference values, and searches for the
parameters that match best.

    python -m solver.calibrate --targets tables/calibration_targets.json --report   # how far off are we?
    python -m solver.calibrate --targets tables/calibration_targets.json --fit      # search

Targets file:

    {"targets": [
        {"stacks": [100, 100, 100, 100], "line": [], "action": "raise", "freq": 0.28, "note": "CO opens"},
        {"stacks": [100, 100, 100, 100], "line": ["fold", "fold", "raise"], "action": "fold", "freq": 0.38}
    ]}

``line`` lists the action kinds taken from the start of the hand ("fold",
"call", "check", "raise", "allin"); ``action`` is the kind whose frequency is
compared at the decision that follows. All setups are solved for chips, not
points, because that is what published references show.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from .cfr import Solver, Tables
from .config import Setup
from .equity import TABLE_DIR, default_device
from .postflop_model import DEFAULT_MODEL, PostflopModel
from .solve import action_frequencies
from .tree import RAISE, build_tree

FIT_FIELDS = ("position", "suited", "connected", "high", "pair", "offsuit_base")
MODEL_FILE = "postflop_model.json"


def load_targets(path) -> list[dict]:
    targets = json.loads(Path(path).read_text())["targets"]
    for t in targets:
        t.setdefault("weight", 1.0)
        t["stacks"] = tuple(float(s) for s in t["stacks"])
    return targets


def measure(model: PostflopModel | None, targets: list[dict], tables: Tables, iters: int = 300) -> list[float]:
    """Solved frequency for every target under ``model``."""
    tables.set_model(model)
    by_players: dict[int, list[tuple]] = {}
    for stacks in sorted({t["stacks"] for t in targets}):
        by_players.setdefault(len(stacks), []).append(stacks)
    solutions = {}
    for n, stack_list in by_players.items():
        trees = [build_tree(Setup(s, chip_ev=True), RAISE) for s in stack_list]
        solver = Solver(trees, tables, eu3_every=4, eu4_samples=64)
        solver.run(max_iters=iters, min_iters=iters, check_every=iters)
        for stacks, solution in zip(stack_list, solver.solutions()):
            solutions[stacks] = solution
        solver.release_cache()
    out = []
    for t in targets:
        solution = solutions[t["stacks"]]
        tree = solution.tree
        node = tree.find(*t["line"])
        kinds = [a.kind for a in tree.actions[node]]
        if t["action"] not in kinds:
            raise KeyError(f"no '{t['action']}' at {tree.path_label(node)} (options: {kinds})")
        out.append(float(action_frequencies(solution, node)[kinds.index(t["action"])]))
    return out


def loss(values: list[float], targets: list[dict]) -> float:
    return float(sum(t["weight"] * (v - t["freq"]) ** 2 for v, t in zip(values, targets)))


def report(model, targets, tables, iters=300, log=print) -> float:
    values = measure(model, targets, tables, iters)
    log(f"{'setup':<22}{'spot':<34}{'action':<8}{'target':>8}{'solved':>8}{'diff':>8}")
    for t, v in zip(targets, values):
        setup = "/".join(f"{s:g}" for s in t["stacks"])
        spot = t.get("note") or (" > ".join(t["line"]) or "(start)")
        log(f"{setup:<22}{spot[:33]:<34}{t['action']:<8}{100 * t['freq']:>7.1f}%{100 * v:>7.1f}%{100 * (v - t['freq']):>+7.1f}")
    total = loss(values, targets)
    log(f"root-mean-square difference: {100 * np.sqrt(total / sum(t['weight'] for t in targets)):.1f} percentage points")
    return total


def fit(start: PostflopModel, targets, tables, rounds: int = 3, step: float = 0.08, iters: int = 200, log=print):
    """Coordinate search: nudge one parameter at a time, keep what helps, halve the step each round."""
    best = start
    best_loss = loss(measure(best, targets, tables, iters), targets)
    log(f"start: loss {best_loss:.4f}")
    for r in range(rounds):
        for name in FIT_FIELDS:
            for direction in (+1, -1):
                trial = replace(best, **{name: getattr(best, name) + direction * step})
                started = time.time()
                trial_loss = loss(measure(trial, targets, tables, iters), targets)
                if trial_loss < best_loss:
                    best, best_loss = trial, trial_loss
                    log(f"  round {r + 1}: {name} -> {getattr(best, name):+.3f}   loss {best_loss:.4f}  ({time.time() - started:.0f}s)")
                    break
        step /= 2
    return best, best_loss


def save_model(model: PostflopModel, path=None) -> None:
    path = Path(path or Path(TABLE_DIR) / MODEL_FILE)
    path.write_text(json.dumps(asdict(model), indent=2))


def load_model(path=None) -> PostflopModel:
    path = Path(path or Path(TABLE_DIR) / MODEL_FILE)
    return PostflopModel(**json.loads(path.read_text())) if path.exists() else DEFAULT_MODEL


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit or check the postflop model against reference frequencies.")
    parser.add_argument("--targets", required=True)
    parser.add_argument("--report", action="store_true", help="compare check-down and the current model with the targets")
    parser.add_argument("--fit", action="store_true", help="search for better parameters and save them")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--iters", type=int, default=250)
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args(argv)
    torch.set_grad_enabled(False)
    targets = load_targets(args.targets)
    tables = Tables(args.device)
    model = load_model()
    if args.report or not args.fit:
        print("== check-down (no postflop model) ==")
        report(None, targets, tables, args.iters)
        print("\n== current model ==")
        report(model, targets, tables, args.iters)
    if args.fit:
        best, _ = fit(model, targets, tables, rounds=args.rounds, iters=args.iters)
        save_model(best)
        print("\n== fitted model ==")
        print(json.dumps(asdict(best), indent=2))
        report(best, targets, tables, args.iters)


if __name__ == "__main__":
    main()
