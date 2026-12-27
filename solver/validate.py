"""Deep check of a solved setup against real dealt cards.

    python -m solver.validate --stacks 10,10,10,10 --fit 8000000 --test 4000000

Reports, for each seat:
  * the solver's expected points next to the simulated ones;
  * how many points a counter-strategy fitted on real deals gains against the
    solution. About zero (or slightly negative, from fitting noise) means the
    solution has no weakness the check can find at that sample size.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from .cfr import Tables
from .config import DEFAULT_PAYOUTS, Setup
from .postflop_model import CHECK_DOWN
from .simulate import best_response_gain, simulate_ev
from .solve import default_tables, solve_setup
from .tree import TEMPLATES


def validate(setup: Setup, n_ev: int, n_fit: int, n_test: int, device: str = "cpu", log=print, grid="auto",
             check_down: bool = False, max_iters: int = 2000) -> dict:
    """``check_down`` scores pots that see a flop as a plain showdown, which is what the
    real-card simulation does. Use it for setups deep enough to see flops; with the
    postflop model switched on the two would differ by design."""
    tables = Tables(device, model=CHECK_DOWN) if check_down else default_tables(device)
    solution = solve_setup(setup, tables=tables, grid=grid, max_iters=max_iters)
    seats = setup.seats
    log(f"Setup: {setup.label()}  [{solution.tree.template.name}, "
        f"{'look-ahead values' if solution.lookahead else 'plain ICM'}]  "
        f"{solution.iterations} iterations, model exploitability {solution.max_exploitability:.5f}")
    started = time.time()
    mean, sem = simulate_ev(solution, n_deals=n_ev, seed=11)
    log(f"Expected points, solver vs {n_ev:,} real deals ({time.time() - started:.0f}s):")
    for p, seat in enumerate(seats):
        log(f"  {seat:<4} solver {solution.ev[p]:8.3f}   simulated {mean[p]:8.3f} ± {sem[p]:.3f}   "
            f"difference {solution.ev[p] - mean[p]:+.3f}")
    gains = []
    log(f"Counter-strategy fitted on {n_fit:,} deals, scored on {n_test:,} fresh deals:")
    for p, seat in enumerate(seats):
        started = time.time()
        gain, gain_sem, changed = best_response_gain(solution, p, n_fit=n_fit, n_test=n_test, seed=100 + p)
        gains.append((gain, gain_sem))
        log(f"  {seat:<4} gain {gain:+.4f} ± {gain_sem:.4f} points   "
            f"({changed} hand-decisions changed, {time.time() - started:.0f}s)")
    return {"solution": solution, "sim_mean": mean, "sim_sem": sem, "gains": gains}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check a solved setup against real dealt cards.")
    parser.add_argument("--stacks", required=True)
    parser.add_argument("--template", default="auto", choices=["auto", *TEMPLATES])
    parser.add_argument("--payouts", default=",".join(f"{p:g}" for p in DEFAULT_PAYOUTS))
    parser.add_argument("--ev", type=int, default=2_000_000, help="deals for the expected-points check")
    parser.add_argument("--fit", type=int, default=4_000_000, help="deals to fit each counter-strategy")
    parser.add_argument("--test", type=int, default=2_000_000, help="fresh deals to score it")
    parser.add_argument("--device", default="cpu", help="device for the solve (the simulation runs on CPU)")
    parser.add_argument("--no-lookahead", action="store_true", help="plain ICM end points (ignore later hands)")
    parser.add_argument("--check-down", action="store_true",
                        help="score pots that see a flop as a showdown (needed to compare deep setups with real deals)")
    parser.add_argument("--iters", type=int, default=2000)
    args = parser.parse_args(argv)
    torch.set_grad_enabled(False)
    setup = Setup(
        stacks_bb=tuple(float(s) for s in args.stacks.split(",")),
        payouts=tuple(float(p) for p in args.payouts.split(",")),
        template=args.template,
    )
    validate(setup, args.ev, args.fit, args.test, device=args.device, grid=None if args.no_lookahead else "auto",
             check_down=args.check_down, max_iters=args.iters)


if __name__ == "__main__":
    main()
