"""Solve many setups and write them where the viewer can load them.

    python -m solver.library --stacks "10,10,10,10; 12,8,15,5; 10,10" --out viewer/data

Each setup is written as soon as it is solved, and setups that already have a
file are skipped, so an interrupted run can simply be started again.

With ``--batch`` above 1, setups with the same number of players are solved
together on the GPU, which is several times faster per setup.

A whole grid can be generated instead of listed:

    python -m solver.library --axes "5,9,14,20,30,45,70,100,150" --players 4,3,2 \
        --max-total 420 --above 18 --batch 16 --iters 400 --target 0.003

solves every combination of those stack sizes whose stacks add up to at most
420bb and whose biggest stack is above 18bb. Add ``--sample 24`` to solve a
random 24 of them first and print how long the whole run would take.
"""

from __future__ import annotations

import argparse
import itertools
import random
import time
from pathlib import Path

import torch

from .cfr import Solver
from .config import DEFAULT_PAYOUTS, Setup
from .equity import default_device
from .export import (INDEX_KEYS, LIBRARY_MIN_REACH, UNREADABLE, compact_library, read_solution, solution_file,
                     write_index, write_solution)
from .future import default_grid, lookahead_tables
from .solve import default_tables
from .tree import build_tree, pick_template


def parse_stack_list(text: str) -> list[tuple[float, ...]]:
    out = []
    for chunk in text.replace("\n", ";").split(";"):
        chunk = chunk.strip()
        if chunk:
            out.append(tuple(float(v) for v in chunk.split(",")))
    return out


def grid_stack_list(axes, players=(4, 3, 2), max_total: float | None = None, above: float | None = None):
    """Every combination of the stack sizes in ``axes`` for each player count.

    ``max_total`` drops combinations with more chips in play than that (the chips in play
    never exceed the starting total). ``above`` keeps only combinations whose biggest stack
    is larger than that, for use next to a separate short-stack grid."""
    out = []
    for n in players:
        for stacks in itertools.product(axes, repeat=n):
            if max_total is not None and sum(stacks) > max_total:
                continue
            if above is not None and max(stacks) <= above:
                continue
            out.append(tuple(float(v) for v in stacks))
    return out


def solve_library(stack_list, out_dir, device: str | None = None, payouts=DEFAULT_PAYOUTS, template: str = "auto",
                  target: float = 0.0005, max_iters: int = 2000, force: bool = False, log=print, grid="auto",
                  batch: int = 1, tables=None, eu4_final_samples: int | None = None,
                  min_reach: float = LIBRARY_MIN_REACH, compress: bool = True) -> list[dict]:
    """Solve every setup in ``stack_list`` and write it to ``out_dir``. Returns the index entries.

    A setup is skipped when its file exists and was solved with the same tree template
    and the same kind of end-point values, unless ``force`` is set. A file that cannot be
    read (a stop cut it off while it was being written) is solved again. ``batch`` setups with
    the same number of players are solved together; a batch runs until its worst setup
    meets ``target`` or ``max_iters`` is reached.

    Files are written compressed, and without the detail of decisions that play reaches
    less often than ``min_reach`` (0 keeps everything).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = tables or default_tables(device or default_device())
    if grid == "auto":
        grid = default_grid()
    for leftover in out_dir.glob("*.partial"):       # a write that a stop interrupted
        leftover.unlink(missing_ok=True)
    entries, todo, cut_off = [], [], 0
    for stacks in stack_list:
        setup = Setup(stacks_bb=tuple(stacks), payouts=payouts, template=template)
        path = solution_file(out_dir, setup)
        if path is not None and not force:
            try:
                data = read_solution(path)
                done = (data.get("template") == pick_template(setup).name
                        and bool(data.get("lookahead")) == (grid is not None))
            except (*UNREADABLE, AttributeError):
                done, cut_off = False, cut_off + 1
            if done:
                entries.append({k: data.get(k) for k in INDEX_KEYS})
                continue
        todo.append(setup)
    if log and cut_off:
        log(f"{cut_off} file{'' if cut_off == 1 else 's'} could not be read (cut off mid-write by a stop) "
            "and will be solved again")
    if log and len(todo) < len(stack_list):
        log(f"{len(stack_list) - len(todo)} of {len(stack_list)} setups already solved; {len(todo)} to go")

    started = time.time()
    done = 0
    # A batch holds setups with the same number of players and the same kind of tree.
    keys = sorted({(s.n, pick_template(s).name) for s in todo}, reverse=True)
    for n, template_name in keys:
        group = [s for s in todo if s.n == n and pick_template(s).name == template_name]
        for start in range(0, len(group), batch):
            part = group[start : start + batch]
            t0 = time.time()
            trees = [build_tree(s, pick_template(s)) for s in part]
            if len(part) == 1:
                options = {}
            else:
                # Three-way showdowns are the slow part; in a batch they are recomputed every
                # 4th iteration, and four-way showdowns are sampled more lightly.
                options = {"eu3_every": 4, "eu4_samples": 128, "eu4_final_samples": 1024}
            if eu4_final_samples is not None:
                options["eu4_final_samples"] = eu4_final_samples
            solver = Solver(trees, tables, seed=done, **options)
            if grid is not None:
                solver.set_terminal_tables(
                    [lookahead_tables(t, grid, base=b) for t, b in zip(solver.forest.trees, solver.term_list)]
                )
            solutions = solver.solve(max_iters=max_iters, target=target, check_every=50 if len(part) == 1 else 100)
            for solution in solutions:
                entries.append(write_solution(solution, out_dir, min_reach=min_reach, compress=compress))
            done += len(part)
            if log:
                worst = max(sol.max_exploitability for sol in solutions)
                what = part[0].label() if len(part) == 1 else f"{len(part)} setups, {n} players, {template_name}"
                log(f"[{done}/{len(todo)}] {what:<40} {solutions[0].iterations:4d} iterations  "
                    f"gain {worst:.5f}  {time.time() - t0:5.1f}s  (total {time.time() - started:.0f}s)")
            del solver, solutions
            if tables.device.type == "mps":
                torch.mps.empty_cache()
            write_index(entries, out_dir, payouts=payouts)
    write_index(entries, out_dir, payouts=payouts)
    return entries


def main(argv=None):
    parser = argparse.ArgumentParser(description="Solve a list of setups for the viewer.")
    parser.add_argument("--stacks", help='setups separated by ";", stacks by ",", e.g. "10,10,10,10; 12,8,15,5"')
    parser.add_argument("--file", help="text file with one setup per line")
    parser.add_argument("--axes", help='stack sizes (bb) to combine for every seat, e.g. "5,9,14,20,30,45,70,100,150"')
    parser.add_argument("--players", default="4,3,2", help="player counts for --axes")
    parser.add_argument("--max-total", type=float, default=None, help="with --axes: skip setups with more chips in play")
    parser.add_argument("--above", type=float, default=None, help="with --axes: only setups whose biggest stack exceeds this")
    parser.add_argument("--sample", type=int, default=0,
                        help="solve only this many setups picked at random and estimate the time for all of them")
    parser.add_argument("--out", default="viewer/data")
    parser.add_argument("--device", default=None)
    parser.add_argument("--template", default="auto")
    parser.add_argument("--force", action="store_true", help="solve again even if a file exists")
    parser.add_argument("--no-lookahead", action="store_true", help="plain ICM end points (ignore later hands)")
    parser.add_argument("--batch", type=int, default=1, help="setups solved together on the GPU")
    parser.add_argument("--iters", type=int, default=2000, help="most iterations per setup (or per batch)")
    parser.add_argument("--target", type=float, default=0.0005, help="stop when nobody can gain more than this")
    parser.add_argument("--min-reach", type=float, default=LIBRARY_MIN_REACH,
                        help="leave out decisions reached less often than this share of hands (0 keeps everything)")
    parser.add_argument("--compact", action="store_true",
                        help="solve nothing: rewrite the files already in --out compressed and without rare lines")
    args = parser.parse_args(argv)
    if args.compact:
        compact_library(args.out, min_reach=args.min_reach)
        return
    text = args.stacks or ""
    if args.file:
        text += ";" + Path(args.file).read_text()
    stack_list = parse_stack_list(text)
    if args.axes:
        stack_list += grid_stack_list([float(v) for v in args.axes.split(",")],
                                      players=[int(v) for v in args.players.split(",")],
                                      max_total=args.max_total, above=args.above)
    if not stack_list:
        parser.error("give --stacks, --file or --axes")
    torch.set_grad_enabled(False)
    total = len(stack_list)
    if args.sample and args.sample < total:
        stack_list = random.Random(0).sample(stack_list, args.sample)
    print(f"{total} setups" + (f"; solving a sample of {len(stack_list)}" if len(stack_list) < total else ""), flush=True)
    started = time.time()
    solve_library(stack_list, args.out, device=args.device, template=args.template, force=args.force,
                  grid=None if args.no_lookahead else "auto", batch=args.batch, max_iters=args.iters,
                  target=args.target, min_reach=args.min_reach)
    if len(stack_list) < total:
        per_setup = (time.time() - started) / len(stack_list)
        size = sum(solution_file(args.out, Setup(stacks_bb=stacks)).stat().st_size for stacks in stack_list)
        print(f"about {per_setup:.1f}s and {size / len(stack_list) / 1e3:.0f} kB per setup: all {total} would take "
              f"about {per_setup * total / 3600:.1f} hours and {size / len(stack_list) * total / 1e9:.2f} GB",
              flush=True)


if __name__ == "__main__":
    main()
