"""Look-ahead: what the stacks are worth once the following hands are counted.

Plain ICM values a stack by its size only. It ignores that the blinds reach a
short stack next hand, and that the button is a better seat than the big
blind. Solving with plain ICM therefore tells short stacks to fold too much.

The fix used here is value iteration over the tournament:

    value(stacks, seats) = points expected from playing this hand well,
                           where every way the hand can end is worth
                           value(next stacks, next seats).

Starting from plain ICM, each sweep over a grid of stack setups adds one more
hand of look-ahead. The grid stores only the *correction* to ICM
(value - ICM), which is small and smooth, and corrections for stacks between
grid points are interpolated on a log scale.
"""

from __future__ import annotations

import itertools
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from .cfr import Solver, Tables
from .config import DEFAULT_PAYOUTS, UNIT, Setup
from .icm import icm
from .terminal import TerminalTables, terminal_tables
from .tree import PUSHFOLD, Template, Tree, build_tree, pick_template

# Seats in clockwise order starting with the player to the left of the old button.
CLOCKWISE_AFTER_BUTTON = {4: (2, 3, 0, 1), 3: (1, 2, 0), 2: (1, 0)}
GRID_FILE = "value_grid.npz"


def next_hand_order(n: int, alive) -> list[int] | None:
    """Who sits where next hand.

    ``alive[p]`` says whether this hand's player p still has chips. Returns this
    hand's player indices in next hand's acting order (CO, BTN, SB, BB / BTN, SB,
    BB / SB, BB), or None if the tournament is over. The button moves one seat
    clockwise, skipping players who busted.
    """
    survivors = [p for p in CLOCKWISE_AFTER_BUTTON[n] if alive[p]]
    if len(survivors) <= 1:
        return None
    if len(survivors) == 4:
        # survivors are (new BTN, new SB, new BB, new CO); acting order starts with the CO.
        return [survivors[3], survivors[0], survivors[1], survivors[2]]
    return survivors


class ValueGrid:
    """Corrections to ICM on a grid of stacks, for 2, 3 and 4 players.

    ``delta[n]`` has one axis per seat (in acting order) plus a last axis of
    length n holding each seat's correction in points. Every seat uses the same
    stack values ``axes`` (big blinds, increasing).
    """

    def __init__(self, axes, payouts=DEFAULT_PAYOUTS, depth: int = 0):
        self.axes = np.asarray(axes, dtype=np.float64)
        if np.any(np.diff(self.axes) <= 0):
            raise ValueError("grid stacks must be increasing")
        self.log_axes = np.log(self.axes)
        self.payouts = tuple(float(p) for p in payouts)
        self.depth = depth          # hands of look-ahead the corrections contain
        self.last_change = float("inf")     # most any correction moved in the latest damped sweep
        g = len(self.axes)
        self.delta = {n: np.zeros((g,) * n + (n,)) for n in (2, 3, 4)}

    def setups(self, n: int) -> list[tuple[float, ...]]:
        """Every grid setup for n players, in the order of ``delta[n]``'s cells."""
        return list(itertools.product(self.axes.tolist(), repeat=n))

    def correction(self, n: int, stacks_bb) -> np.ndarray:
        """Interpolated correction [..., n] for stacks [..., n] (big blinds, acting order).

        Stacks outside the grid use the nearest edge. When every stack is deeper than
        the grid, the correction also shrinks in proportion (top of grid / shortest
        stack): the blinds are then a smaller part of every stack, so the seat matters
        less. At 100bb this leaves about a fifth of the correction found at 18bb.
        """
        stacks = np.asarray(stacks_bb, dtype=np.float64)
        flat = stacks.reshape(-1, n)
        fade = np.minimum(1.0, self.axes[-1] / np.maximum(flat.min(axis=1), 1e-9))
        x = np.clip(np.log(np.maximum(flat, 1e-9)), self.log_axes[0], self.log_axes[-1])
        lo = np.clip(np.searchsorted(self.log_axes, x, side="right") - 1, 0, len(self.axes) - 2)
        frac = (x - self.log_axes[lo]) / (self.log_axes[lo + 1] - self.log_axes[lo])
        out = np.zeros((flat.shape[0], n))
        table = self.delta[n]
        for corner in itertools.product((0, 1), repeat=n):
            weight = np.ones(flat.shape[0])
            index = []
            for d, bit in enumerate(corner):
                weight = weight * (frac[:, d] if bit else 1.0 - frac[:, d])
                index.append(lo[:, d] + bit)
            out += weight[:, None] * table[tuple(index)]
        return (out * fade[:, None]).reshape(stacks.shape)

    def value(self, n: int, stacks_bb) -> np.ndarray:
        """Points each seat expects from this position: ICM plus the look-ahead correction."""
        return icm(stacks_bb, self.payouts[:n]) + self.correction(n, stacks_bb)

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written under another name and renamed, so a stop mid-write cannot damage the saved grid.
        partial = path.with_name(path.name + ".partial.npz")
        np.savez(partial, axes=self.axes, payouts=np.array(self.payouts), depth=self.depth,
                 last_change=self.last_change, **{f"delta{n}": d for n, d in self.delta.items()})
        os.replace(partial, path)

    @classmethod
    def load(cls, path) -> "ValueGrid":
        data = np.load(path)
        grid = cls(data["axes"], payouts=tuple(data["payouts"]), depth=int(data["depth"]))
        if "last_change" in data.files:
            grid.last_change = float(data["last_change"])
        for n in (2, 3, 4):
            grid.delta[n] = data[f"delta{n}"]
        return grid


def lookahead_tables(tree: Tree, grid: ValueGrid | None, base: TerminalTables | None = None) -> TerminalTables:
    """End-point values for ``tree`` that count the following hands.

    Each way the hand can end is worth ICM plus the grid's correction for the
    stacks and seats of the next hand. With no grid this is plain ICM.
    ``base`` is the plain-ICM table for the tree, if already computed.
    """
    base = base if base is not None else terminal_tables(tree)
    setup = tree.setup
    if grid is None or setup.chip_ev:
        return base
    n = setup.n
    values = {}
    for k, ends in base.ends.items():
        vals = base.values[k].copy()
        flat_ends = ends.reshape(-1, n)
        flat_vals = vals.reshape(-1, n)
        alive = flat_ends > 0
        codes = (alive * (1 << np.arange(n))).sum(axis=1)
        for code in np.unique(codes):
            order = next_hand_order(n, [bool(code >> p & 1) for p in range(n)])
            if order is None:
                continue
            rows = np.nonzero(codes == code)[0]
            stacks = flat_ends[np.ix_(rows, order)] / UNIT
            flat_vals[np.ix_(rows, order)] += grid.correction(len(order), stacks)
        values[k] = flat_vals.reshape(vals.shape)
    return TerminalTables(nodes=base.nodes, players=base.players, values=values, ends=base.ends, variant=base.variant)


class GridRun:
    """Value iteration over the whole grid.

    Keeps one batched solver per chunk of setups alive between sweeps, so each
    sweep continues from the previous strategies instead of starting cold.
    """

    def __init__(self, axes, tables: Tables, template: Template = PUSHFOLD, payouts=DEFAULT_PAYOUTS,
                 batch: int = 64, players=(2, 3, 4), eu3_every: int = 4, eu4_samples: int = 128,
                 eu4_every: int = 10, eu4_final_samples: int = 2048, log=print):
        self.grid = ValueGrid(axes, payouts)
        self.tables = tables
        self.template = template
        self.players = tuple(players)
        self.log = log
        self.chunks = {}       # n -> list of (cell indices, setups, solver)
        for n in self.players:
            setups = [Setup(s, payouts=payouts) for s in self.grid.setups(n)]
            chunks = []
            for start in range(0, len(setups), batch):
                part = setups[start : start + batch]
                trees = [build_tree(s, template) for s in part]
                bases = [terminal_tables(t) for t in trees]
                solver = Solver(trees, tables, seed=start, eu3_every=eu3_every, eu4_samples=eu4_samples,
                                eu4_every=eu4_every, eu4_final_samples=eu4_final_samples, term=bases)
                chunks.append((np.arange(start, start + len(part)), part, solver, bases))
            self.chunks[n] = chunks
        self.sweeps_done = 0
        self.worst_gain = {}
        self.rms_change = {}

    def sweep(self, iters: int, warm_t0: int = 30, damping: float = 0.5) -> dict:
        """Re-solve every grid setup against the current corrections and move the corrections
        part of the way (``damping``) towards the new expected points.

        With damping 1 each sweep is exactly one more hand of look-ahead, but the values then
        cycle with the orbit (who has just paid the blinds). Damping removes the cycle, so the
        sweeps settle on the stable long-run values. Returns the largest change per player count.
        """
        started = time.time()
        grid = self.grid
        use = grid if self.sweeps_done > 0 else None
        g = len(grid.axes)
        new_delta, change = {}, {}
        for n in self.players:
            flat = np.zeros((g ** n, n))
            worst = 0.0
            for c, (cells, setups, solver, bases) in enumerate(self.chunks[n]):
                if self.log and c and c % 10 == 0:
                    self.log(f"    sweep {self.sweeps_done + 1}, {n} players: batch {c}/{len(self.chunks[n])} "
                             f"({time.time() - started:.0f}s)")
                if self.sweeps_done > 0:
                    solver.set_terminal_tables(
                        [lookahead_tables(t, use, base=b) for t, b in zip(solver.forest.trees, bases)]
                    )
                    solver.restart(warm_t0)
                solver.run(max_iters=iters, min_iters=iters, check_every=iters)
                ev, gain, _, _ = solver.evaluate(solver.average_strategy())
                stacks = np.array([s.stacks_bb for s in setups])
                points = ev.T.cpu().numpy()
                # The points pool is fixed, so the seats' values must add up to it. The solver's
                # per-seat values overshoot slightly (each seat's value is computed from its own
                # point of view); left alone, that surplus would pile up from sweep to sweep.
                points -= (points.sum(axis=1, keepdims=True) - sum(grid.payouts[:n])) / n
                flat[cells] = points - icm(stacks, grid.payouts[:n])
                worst = max(worst, float(gain.max()))
                del ev, gain
                solver.release_cache()
            target = flat.reshape((g,) * n + (n,))
            new_delta[n] = grid.delta[n] + damping * (target - grid.delta[n])
            change[n] = float(np.abs(new_delta[n] - grid.delta[n]).max())
            self.rms_change[n] = float(np.sqrt(((new_delta[n] - grid.delta[n]) ** 2).mean()))
            self.worst_gain[n] = worst
        for n in self.players:
            grid.delta[n] = new_delta[n]
        self.sweeps_done += 1
        grid.depth = self.sweeps_done
        if self.log:
            parts = ", ".join(
                f"{n}p: max change {change[n]:.3f} (typical {self.rms_change[n]:.3f}), gain {self.worst_gain[n]:.4f}"
                for n in self.players
            )
            memory = ""
            if self.tables.device.type == "mps":
                memory = f"  [GPU memory {torch.mps.driver_allocated_memory() / 1e9:.1f} GB]"
            self.log(f"sweep {self.sweeps_done} ({iters} iterations, {time.time() - started:.0f}s): {parts}{memory}")
        return change

    def polish(self, iters: int, n: int | None = None) -> None:
        """Hold the corrections fixed and solve every setup more precisely against them."""
        started = time.time()
        for m in self.players if n is None else (n,):
            worst = 0.0
            for cells, setups, solver, bases in self.chunks[m]:
                solver.set_terminal_tables(
                    [lookahead_tables(t, self.grid, base=b) for t, b in zip(solver.forest.trees, bases)]
                )
                solver.restart(30)
                solver.run(max_iters=iters, min_iters=iters, check_every=iters)
                _, gain, _, _ = solver.evaluate(solver.average_strategy())
                worst = max(worst, float(gain.max()))
                del gain
                solver.release_cache()
            self.worst_gain[m] = worst
            if self.log:
                self.log(f"polish {m} players ({iters} iterations, {time.time() - started:.0f}s): worst gain {worst:.4f}")

    def solutions(self, n: int):
        """Solutions of every n-player grid setup from the latest sweep, in grid order (generator)."""
        for _, _, solver, _ in self.chunks[n]:
            yield from solver.solutions()
            solver.release_cache()


def default_grid(table_dir=None) -> ValueGrid | None:
    """The saved look-ahead grid, if one has been built."""
    from .equity import TABLE_DIR

    path = Path(table_dir or TABLE_DIR) / GRID_FILE
    return ValueGrid.load(path) if path.exists() else None


def saved_grid(path, axes, sweeps: int, stop: float, log=print) -> tuple[ValueGrid | None, bool]:
    """The saved grid a run can continue from, and whether it is already finished.

    Returns (None, False) when there is no usable file: none saved, other stack values,
    or a file that cannot be read. A grid is finished when it has ``sweeps`` damped sweeps
    after the first one, or when its latest sweep moved every correction by less than ``stop``.
    """
    path = Path(path)
    if not path.exists():
        return None, False
    try:
        grid = ValueGrid.load(path)
    except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
        if log:
            log("the saved grid could not be read (a stop cut it off mid-write); starting again")
        return None, False
    if not (np.array_equal(grid.axes, np.asarray(axes, dtype=np.float64)) and grid.depth > 0):
        if log:
            log("the saved grid uses different stack values; starting again")
        return None, False
    return grid, grid.depth >= sweeps + 1 or grid.last_change < stop


def export_library(grid: ValueGrid, tables: Tables, out_dir, batch: int = 64, deep_batch: int = 16,
                   iters: int = 300, deep_iters: int = 400, force: bool = False, log=print) -> None:
    """Solve every setup on the grid against the grid's values and write it for the viewer.

    The grid itself is built with the shove/fold tree. Setups deep enough that a smaller
    raise is the better model are solved here with the raise/call tree, against the same
    values. One batch is in memory at a time, and setups that already have a file are
    skipped, so an interrupted export can be started again.
    """
    from .library import solve_library

    short, deeper = [], []
    for n in (4, 3, 2):
        for stacks in grid.setups(n):
            is_short = pick_template(Setup(stacks, payouts=grid.payouts)) is PUSHFOLD
            (short if is_short else deeper).append(stacks)
    if log:
        log(f"library: {len(short)} shove/fold setups and {len(deeper)} deeper setups (raise/call tree)")
    solve_library(short, out_dir, tables=tables, payouts=grid.payouts, grid=grid, batch=batch,
                  max_iters=iters, target=0.001, eu4_final_samples=2048, force=force, log=log)
    solve_library(deeper, out_dir, tables=tables, payouts=grid.payouts, grid=grid, batch=deep_batch,
                  max_iters=deep_iters, target=0.002, eu4_final_samples=512, force=force, log=log)


def main(argv=None):
    import argparse

    from .calibrate import load_model
    from .equity import TABLE_DIR, default_device

    parser = argparse.ArgumentParser(description="Build the look-ahead value grid (and optionally a viewer library).")
    parser.add_argument("--axes", default="1.5,2.5,4,6,9,13,18", help="stack values (bb) used for every seat")
    parser.add_argument("--sweeps", type=int, default=14, help="damped sweeps after the first")
    parser.add_argument("--first-iters", type=int, default=120)
    parser.add_argument("--sweep-iters", type=int, default=40)
    parser.add_argument("--stop", type=float, default=0.02, help="stop sweeping when corrections move less than this")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--grid-out", default=str(Path(TABLE_DIR) / GRID_FILE))
    parser.add_argument("--resume", action="store_true", help="continue from the saved grid if its stack values match")
    parser.add_argument("--library-out", default="", help="folder for viewer files of every grid setup (optional)")
    parser.add_argument("--library-iters", type=int, default=300, help="most iterations for shove/fold library setups")
    parser.add_argument("--deep-batch", type=int, default=16,
                        help="batch size for grid setups deep enough for the raise/call tree")
    parser.add_argument("--deep-iters", type=int, default=400)
    parser.add_argument("--rebuild-library", action="store_true",
                        help="solve library setups again even if they already have a file")
    args = parser.parse_args(argv)

    torch.set_grad_enabled(False)
    axes = [float(v) for v in args.axes.split(",")]
    tables = Tables(args.device, model=load_model())
    started = time.time()
    saved, finished = None, False
    if args.resume:
        saved, finished = saved_grid(args.grid_out, axes, args.sweeps, args.stop,
                                     log=lambda text: print(text, flush=True))

    if finished:
        grid = saved
        print(f"the saved grid already has {saved.depth} sweeps; none left to run", flush=True)
    else:
        run = GridRun(axes, tables, batch=args.batch)
        print(f"grid: {len(axes)} stack values per seat, "
              f"{', '.join(f'{len(run.grid.setups(n))} setups with {n} players' for n in run.players)} "
              f"(built in {time.time() - started:.0f}s)", flush=True)
        if saved is not None:
            # Continue from saved corrections. The strategies start cold, so the first sweep runs longer.
            run.grid.delta, run.grid.depth, run.sweeps_done = saved.delta, saved.depth, saved.depth
            for n, delta in run.grid.delta.items():      # the seats' corrections must cancel out
                delta -= delta.sum(axis=-1, keepdims=True) / n
            print(f"resuming after sweep {saved.depth}", flush=True)
            warmup = True
        else:
            run.sweep(args.first_iters, damping=1.0)
            run.grid.save(args.grid_out)
            warmup = False
        while run.sweeps_done < args.sweeps + 1:
            change = run.sweep(args.first_iters if warmup else args.sweep_iters, damping=0.5)
            run.grid.last_change = max(change.values())
            warmup = False
            run.grid.save(args.grid_out)
            if run.grid.last_change < args.stop:
                break
        grid = run.grid
        print(f"saved {args.grid_out}  (total {time.time() - started:.0f}s)", flush=True)
        run.chunks.clear()          # free the grid solvers before the library is solved
        del run
        if tables.device.type == "mps":
            torch.mps.empty_cache()
        elif tables.device.type == "cuda":
            torch.cuda.empty_cache()

    if args.library_out:
        export_library(grid, tables, args.library_out, batch=args.batch, deep_batch=args.deep_batch,
                       iters=args.library_iters, deep_iters=args.deep_iters, force=args.rebuild_library)
        print(f"library complete in {args.library_out}  (total {time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
