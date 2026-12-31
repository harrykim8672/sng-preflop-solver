# Sit-and-go preflop solver

Preflop strategy charts for a 4-player no-limit hold'em sit-and-go that pays **50 / 30 / 20 / 0 points** by finishing place. Strategies maximise expected points, not chips.

You enter each player's stack and see, for every decision, how often each starting hand folds, calls, raises or moves all-in.

## What is in here

| Folder | What it is |
|---|---|
| `solver/` | The solver (Python, PyTorch). |
| `viewer/` | A static web page that shows solved setups. It reads one compressed file per setup from `viewer/data/`. Those files are not in the main branch (see below). |
| `notebooks/` | Three Google Colab notebooks for the heavy computing. |
| `tables/` | Precomputed all-in outcome tables and the look-ahead values. |
| `tests/` | Automated checks. |

## Look at the charts

Online: <https://harrykim8672.github.io/sng-preflop-solver/>

Or on your own computer:

```
cd viewer
python3 -m http.server 8000
```

Then open <http://localhost:8000>. The page must be served this way; opening `index.html` directly does not load the data.

The chart files are several hundred megabytes, so they are kept only in the `gh-pages` branch, which is what the online page is served from. To get them for the page on your own computer:

```
git fetch --depth 1 origin gh-pages
git archive FETCH_HEAD data | tar -x -C viewer
```

Type the stacks (in big blinds) and press **Show charts**. The page shows the nearest solved setup and says which one it is. Click an action to follow the hand to the next player's decision. Hover or tap a hand for exact percentages and the expected points of each action.

## Solve a setup yourself

One-time setup:

```
python3 -m venv .venv
.venv/bin/pip install numpy torch pytest
.venv/bin/python -m solver.equity --e2-samples 100000 --j3-samples 512   # about 15 minutes on an Apple-silicon Mac
```

Then:

```
.venv/bin/python -m solver.solve --stacks 12,8,15,5 --charts
```

Stacks are in big blinds, in acting order: `CO,BTN,SB,BB` with four players, `BTN,SB,BB` with three, `SB,BB` heads-up.

Other commands:

| Command | What it does |
|---|---|
| `python -m solver.library --stacks "10,10,10,10; 6,9,4,13"` | Solve a list of setups and add them to the viewer. Add `--batch 16` to solve several at once on a GPU. Files are compressed and leave out betting lines that come up in fewer than 1 hand in 10,000 (`--min-reach 0` keeps everything). |
| `python -m solver.future --axes 1.5,2.5,4,6,9,13,18 --library-out viewer/data` | Build the look-ahead values on a grid of stacks and export every grid setup. |
| `python -m solver.validate --stacks 10,10,10,10` | Check a solution against millions of really dealt hands. For setups deep enough to see flops add `--check-down`. |
| `python -m solver.calibrate --targets tables/calibration_targets.json --report` | Compare the postflop model with reference frequencies (`--fit` adjusts it). |
| `python -m pytest` | Run the automated checks. |
| `python -m solver.publish` | Publish the `viewer` folder, chart files included: the `gh-pages` branch, which the online page is served from, is replaced by it. `--dry-run` prepares everything and uploads nothing. |

For large runs use the notebooks on Google Colab (each link opens the notebook there):

- [01 · build the outcome tables](https://colab.research.google.com/github/harrykim8672/sng-preflop-solver/blob/main/notebooks/01_build_equity_tables.ipynb) (run once, first)
- [02 · solve a library](https://colab.research.google.com/github/harrykim8672/sng-preflop-solver/blob/main/notebooks/02_solve_library.ipynb)
- [03 · solve one exact setup](https://colab.research.google.com/github/harrykim8672/sng-preflop-solver/blob/main/notebooks/03_solve_one.ipynb), which the viewer can open with **Open solution file**

## How it works

- **Hands.** The 169 starting-hand classes (AA, AKs, AKo, ...).
- **Tree.** Every betting sequence the template allows. When the second-biggest stack is under 8bb the options are fold / call / all-in. Deeper setups add small opens, small-blind limps, 3-bets and 4-bets.
- **Points.** Each way the hand can end is converted to points with the Independent Chip Model (ICM), including side pots and the rule that, of two players who bust on the same hand, the one who started it with more chips places higher.
- **Later hands.** ICM alone ignores that the blinds are about to reach a short stack. The solver therefore values each outcome by what the stacks *and seats* are worth over the following hands (`solver/future.py`). Without this, short stacks are told to fold far too often.
- **Showdowns.** Precomputed tables of how often every pair and triple of hand classes wins an all-in.
- **Flops.** Postflop play is not solved. When two players see a flop with chips behind, each gets a share of the pot: their raw equity, adjusted for position, hand type and how deep the remaining stacks are (`solver/postflop_model.py`). Flops with three or more players are scored as if checked down.
- **Algorithm.** Discounted counterfactual regret minimisation over whole 169-hand vectors, on the GPU when there is one. Many setups are solved side by side in one batch.

## How far to trust it

| Stack depth | Model | Accuracy |
|---|---|---|
| Under 8bb at risk | fold / call / all-in | Essentially exact for that game. Checked against real dealt cards: a counter-strategy fitted on 8 million deals gains 0.000 ± 0.002 points. |
| 8-30bb | adds small raises, limps, 3-bets | Good. The betting tree itself passes the same real-card check (largest gain +0.003 ± 0.002 points with flops checked down). Pots that see a flop use the postflop model, so calling and limping frequencies are less certain than shoving and folding. |
| 30bb and deeper | same tree | Approximate. The result depends on the postflop model. Opening and big-blind defence frequencies are close to reference solutions; the small blind limps too often. |

"At risk" means the second-biggest stack, which is the most anyone can lose.

**Why the first tier stops at 8bb.** Solving the same short setups with both trees gives the same values up to 7bb (within 0.07 points). From 8bb the richer tree starts using a 2bb raise, and the two answers drift apart: with four equal stacks of 9bb the cutoff folds 64% of hands in the fold / call / all-in game and 74% when small raises are allowed, and seat values differ by 0.13 points at 8bb and 0.34 at 12bb. That gap is there with or without the postflop model, so it comes from the betting options, not from how flops are scored.

**What depends on the postflop model.** The same setups (18bb to 100bb, four, three and two players) were solved twice: with flops scored as a showdown, and with the fitted model. How far each decision moved, in percentage points of hands:

| Decision | Moves by | Read it as |
|---|---|---|
| Expected points per seat | at most 0.04 points | Solid. |
| Opening when folded to (cutoff, button) | 5-18, usually 12 or less | Fairly solid. |
| Big blind against a small-blind raise | 7-18 | Fairly solid. |
| Small blind when folded to (fold / limp / raise mix) | 12-27 | Uncertain. |
| Big blind against an open (fold or call) | 15-52 | Uncertain: this is set almost entirely by the model. |

The postflop model was fitted to ten reference frequencies for 100bb four-handed and 25bb heads-up play (`tables/calibration_targets.json`). Those references are rough figures for a similar game, not exact solutions of this one. After fitting, the solver is within 1 percentage point on opening ranges and big-blind folds, and about 10 points off on how often the small blind folds (it folds too rarely). Without the model the average miss is 24 points; with it, 5.

Known simplifications:

1. Cards of players who have folded are ignored when weighting the others' ranges.
2. Four-way all-ins are estimated by sampling.
3. Postflop play is modelled, not solved, and flops with three or more players are scored as a showdown.
4. Look-ahead assumes the blinds stay the same size. Its values come from a grid of stacks up to 18bb solved with the fold / call / all-in tree, with interpolation in between; for deeper stacks the correction is scaled down in proportion.
5. Bet sizes come from a fixed menu.
6. With three or more players an equilibrium is not unique and not guaranteed unexploitable. Commercial solvers share this.
7. Library files leave out betting lines that come up in fewer than 1 hand in 10,000; the viewer says so when you reach one.

## Format assumed

4 players, 100bb starting stacks, no antes, points 50 / 30 / 20 / 0. The blind schedule is not built in: stacks are entered in big blinds, so any level works.
