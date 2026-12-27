"""Precomputed all-in outcome tables for two and three players.

E2[h0, h1, c]      chance of each outcome when class h0 meets class h1
                   (c: 0 = first wins, 1 = tie, 2 = second wins).
J3[h0, h1, h2, c]  number of ways three players can hold these classes at the
                   same time, split over the 13 possible finishing orders
                   (ties included). Dividing by the sum over c gives outcome
                   probabilities; the sum itself is the card-removal weight.

Both are estimated by dealing random cards (stratified by hand class, so rare
classes get as many samples as common ones). The three-player card-removal
weights are counted exactly.

Build from the command line:
    python -m solver.equity --e2-samples 20000 --j3-samples 256
"""

from __future__ import annotations

import argparse
import json
import os
import time
from itertools import permutations, product
from pathlib import Path

import numpy as np
import torch

from . import cards
from .evaluator import evaluate7, sample_boards

# Where the tables live. Set SNG_TABLES to keep them somewhere else (the Colab notebooks
# point it at Google Drive so the tables survive a disconnect).
TABLE_DIR = Path(os.environ.get("SNG_TABLES") or Path(__file__).resolve().parent.parent / "tables")
E2_FILE = "e2.npy"
J3_FILE = "j3_sorted.npz"
META_FILE = "meta.json"


def default_device() -> str:
    """Fastest device available for table building: CUDA, then Apple GPU, then CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --- finishing orders --------------------------------------------------------

def orderings(k: int) -> list[tuple[int, ...]]:
    """All finishing orders of k players, ties allowed.

    Each order is a tuple of ranks: rank[i] = how many players beat player i.
    k=2 -> 3 orders, k=3 -> 13, k=4 -> 75.
    """
    out = []
    for ranks in product(range(k), repeat=k):
        if all(ranks[i] == sum(ranks[j] < ranks[i] for j in range(k)) for i in range(k)):
            out.append(ranks)
    return sorted(out)


def order_code_table(k: int) -> np.ndarray:
    """Lookup from sum(rank[i] * k**i) to the index of that order (-1 if impossible)."""
    table = np.full(k ** k, -1, dtype=np.int64)
    for idx, ranks in enumerate(orderings(k)):
        table[sum(r * k ** i for i, r in enumerate(ranks))] = idx
    return table


def order_permutation(k: int, perm: tuple[int, ...]) -> np.ndarray:
    """Relabel finishing orders when players are listed in a different sequence.

    If new slot s holds old player perm[s], then an old order with index o
    becomes the new order with index ``result[o]``.
    """
    orders = orderings(k)
    index = {ranks: i for i, ranks in enumerate(orders)}
    return np.array([index[tuple(ranks[p] for p in perm)] for ranks in orders], dtype=np.int64)


def order_ids(scores: torch.Tensor) -> torch.Tensor:
    """Finishing-order index for each row of hand scores [B, k]."""
    k = scores.shape[1]
    ranks = (scores[:, None, :] > scores[:, :, None]).sum(dim=2)  # [B, k]
    weights = torch.tensor([k ** i for i in range(k)], device=scores.device)
    table = torch.as_tensor(order_code_table(k), device=scores.device)
    return table[(ranks * weights).sum(dim=1)]


N_ORD = {k: len(orderings(k)) for k in (2, 3, 4)}  # {2: 3, 3: 13, 4: 75}


def _pick_combo(n_combos: torch.Tensor, gen) -> torch.Tensor:
    """Uniform random combo index in [0, n_combos) for each element."""
    draw = (torch.rand(n_combos.shape, device=n_combos.device, generator=gen) * n_combos).long()
    return torch.minimum(draw, n_combos - 1)  # guard against rounding up to n


# --- two players -------------------------------------------------------------

def _pairs() -> np.ndarray:
    return np.array([(i, j) for i in range(169) for j in range(i, 169)], dtype=np.int64)


def build_e2(samples: int, device="cpu", seed: int = 0, max_batch: int = 400_000, log=print) -> np.ndarray:
    """Estimate E2 with ``samples`` random deals per pair of classes."""
    gen = torch.Generator(device=device).manual_seed(seed)
    pairs = torch.as_tensor(_pairs(), device=device)
    n_pairs = pairs.shape[0]
    class_combos = torch.as_tensor(cards.CLASS_COMBOS, device=device)
    ncombos = torch.as_tensor(cards.NCOMBOS, device=device)
    okp = torch.as_tensor(cards.ok_pair_table(), device=device)

    per_round = max(1, min(samples, max_batch // n_pairs))
    rounds = -(-samples // per_round)
    counts = torch.zeros(n_pairs * 3, dtype=torch.int64, device=device)
    idx = torch.arange(n_pairs, device=device).repeat_interleave(per_round)
    ci, cj = pairs[idx, 0], pairs[idx, 1]
    started = time.time()
    for r in range(rounds):
        a = _pick_combo(ncombos[ci], gen)
        b = _pick_combo(ncombos[cj], gen)
        valid = okp[ci, a, cj, b]
        hole = torch.cat([class_combos[ci, a], class_combos[cj, b]], dim=1)  # [B, 4]
        board = sample_boards(hole, generator=gen)
        s0 = evaluate7(torch.cat([hole[:, 0:2], board], dim=1))
        s1 = evaluate7(torch.cat([hole[:, 2:4], board], dim=1))
        outcome = torch.where(s0 > s1, 0, torch.where(s0 == s1, 1, 2))
        counts.index_add_(0, idx * 3 + outcome, valid.to(torch.int64))
        if log and (r + 1) % max(1, rounds // 10) == 0:
            log(f"  E2 round {r + 1}/{rounds}  ({time.time() - started:.0f}s)")
    counts = counts.reshape(n_pairs, 3).cpu().numpy().astype(np.float64)
    probs = counts / counts.sum(axis=1, keepdims=True)

    e2 = np.zeros((169, 169, 3), dtype=np.float32)
    p = pairs.cpu().numpy()
    e2[p[:, 0], p[:, 1]] = probs
    e2[p[:, 1], p[:, 0]] = probs[:, ::-1]
    # Same class on both sides: the matchup is symmetric by definition.
    diag = np.arange(169)
    win = 0.5 * (e2[diag, diag, 0] + e2[diag, diag, 2])
    e2[diag, diag, 0] = win
    e2[diag, diag, 2] = win
    return e2


# --- three players -----------------------------------------------------------

def sorted_triples() -> np.ndarray:
    """All class triples with i <= j <= k (818,805 rows)."""
    i, j, k = np.meshgrid(np.arange(169), np.arange(169), np.arange(169), indexing="ij")
    keep = (i <= j) & (j <= k)
    return np.stack([i[keep], j[keep], k[keep]], axis=1).astype(np.int64)


def build_w3_sorted(device="cpu", chunk: int = 20_000) -> np.ndarray:
    """Exact number of non-conflicting combo triples for every sorted class triple."""
    triples = torch.as_tensor(sorted_triples(), device=device)
    okp = torch.as_tensor(cards.ok_pair_table(), device=device)
    out = torch.zeros(triples.shape[0], dtype=torch.int64, device=device)
    for start in range(0, triples.shape[0], chunk):
        t = triples[start : start + chunk]
        ab = okp[t[:, 0], :, t[:, 1], :]   # [T, 12, 12]
        ac = okp[t[:, 0], :, t[:, 2], :]
        bc = okp[t[:, 1], :, t[:, 2], :]
        ok = ab[:, :, :, None] & ac[:, :, None, :] & bc[:, None, :, :]
        out[start : start + chunk] = ok.sum(dim=(1, 2, 3))
    return out.cpu().numpy()


def build_j3_sorted(samples: int, device="cpu", seed: int = 1, max_batch: int = 1_000_000, log=print):
    """Estimate finishing-order probabilities for every sorted class triple.

    Returns (prob [T, 13] float32, w3 [T] int64).
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    triples = torch.as_tensor(sorted_triples(), device=device)
    n_t = triples.shape[0]
    class_combos = torch.as_tensor(cards.CLASS_COMBOS, device=device)
    ncombos = torch.as_tensor(cards.NCOMBOS, device=device)
    okp = torch.as_tensor(cards.ok_pair_table(), device=device)

    w3 = build_w3_sorted(device=device)
    possible = torch.as_tensor(w3 > 0, device=device)
    live = torch.nonzero(possible).squeeze(1)       # skip impossible triples
    counts = torch.zeros(n_t * 13, dtype=torch.int64, device=device)
    started = time.time()
    for r in range(samples):
        for start in range(0, live.shape[0], max_batch):
            idx = live[start : start + max_batch]
            ci, cj, ck = triples[idx, 0], triples[idx, 1], triples[idx, 2]
            a = _pick_combo(ncombos[ci], gen)
            b = _pick_combo(ncombos[cj], gen)
            c = _pick_combo(ncombos[ck], gen)
            valid = okp[ci, a, cj, b] & okp[ci, a, ck, c] & okp[cj, b, ck, c]
            hole = torch.cat([class_combos[ci, a], class_combos[cj, b], class_combos[ck, c]], dim=1)
            board = sample_boards(hole, generator=gen)
            scores = torch.stack(
                [evaluate7(torch.cat([hole[:, 2 * p : 2 * p + 2], board], dim=1)) for p in range(3)], dim=1
            )
            counts.index_add_(0, idx * 13 + order_ids(scores), valid.to(torch.int64))
        if log and (r + 1) % max(1, samples // 10) == 0:
            log(f"  J3 round {r + 1}/{samples}  ({time.time() - started:.0f}s)")
    counts = counts.reshape(n_t, 13).cpu().numpy().astype(np.float64)
    total = counts.sum(axis=1, keepdims=True)
    prob = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    # Possible triples that happened to get no valid sample: fall back to a flat split.
    missing = (w3 > 0) & (total[:, 0] == 0)
    if missing.any():
        strict = [i for i, ranks in enumerate(orderings(3)) if len(set(ranks)) == 3]
        prob[np.ix_(np.nonzero(missing)[0], strict)] = 1.0 / len(strict)
    return prob.astype(np.float32), w3


def expand_j3(prob_sorted: np.ndarray, w3_sorted: np.ndarray) -> np.ndarray:
    """Turn the sorted-triple table into the full [169, 169, 169, 13] tensor.

    Each sorted triple is copied to all orderings of its three classes, with
    the finishing orders relabelled to match. Triples with repeated classes are
    averaged over the copies that land on the same cell, which removes sampling
    asymmetry between identical classes.
    """
    triples = sorted_triples()
    joint = prob_sorted.astype(np.float64) * w3_sorted[:, None]
    total = np.zeros((169, 169, 169, 13), dtype=np.float64)
    hits = np.zeros((169, 169, 169), dtype=np.float64)
    for perm in permutations(range(3)):
        # New axis s holds the class that sat at sorted position perm[s].
        channel = order_permutation(3, perm)
        i, j, k = (triples[:, perm[s]] for s in range(3))
        moved = np.zeros_like(joint)
        moved[:, channel] = joint
        np.add.at(total, (i, j, k), moved)
        np.add.at(hits, (i, j, k), 1.0)
    return (total / np.maximum(hits, 1.0)[..., None]).astype(np.float32)


# --- storage -----------------------------------------------------------------

def save_tables(e2=None, j3_prob=None, j3_w3=None, meta=None, table_dir: Path = TABLE_DIR):
    table_dir.mkdir(parents=True, exist_ok=True)
    stored = {}
    meta_path = table_dir / META_FILE
    if meta_path.exists():
        stored = json.loads(meta_path.read_text())
    if e2 is not None:
        np.save(table_dir / E2_FILE, e2)
    if j3_prob is not None:
        np.savez(table_dir / J3_FILE, prob=j3_prob, w3=j3_w3)
    stored.update(meta or {})
    meta_path.write_text(json.dumps(stored, indent=2))


def tables_meta(table_dir: Path = TABLE_DIR) -> dict:
    path = table_dir / META_FILE
    return json.loads(path.read_text()) if path.exists() else {}


def load_e2(table_dir: Path = TABLE_DIR) -> np.ndarray:
    path = table_dir / E2_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing - build it with `python -m solver.equity`")
    return np.load(path)


def load_j3(table_dir: Path = TABLE_DIR) -> np.ndarray:
    path = table_dir / J3_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing - build it with `python -m solver.equity`")
    data = np.load(path)
    return expand_j3(data["prob"], data["w3"])


J3T_CACHE = "j3t_cache.npy"


def load_j3t(table_dir: Path = TABLE_DIR) -> np.ndarray:
    """The three-player table in the layout the solver multiplies with:
    rows (class, class) of two opponents, columns (hero class, finishing order).

    Expanding the compact file takes a while and over a gigabyte of memory, so the
    result is cached next to it and memory-mapped on later loads.
    """
    source = table_dir / J3_FILE
    cache = table_dir / J3T_CACHE
    if cache.exists() and source.exists() and cache.stat().st_mtime >= source.stat().st_mtime:
        return np.load(cache, mmap_mode="r")
    j3 = load_j3(table_dir)
    matrix = np.ascontiguousarray(np.transpose(j3, (1, 2, 0, 3))).reshape(169 * 169, 169 * 13)
    del j3
    try:
        np.save(cache, matrix)
    except OSError:
        pass
    return matrix


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the all-in outcome tables.")
    parser.add_argument("--e2-samples", type=int, default=0, help="deals per pair of classes (0 = skip)")
    parser.add_argument("--j3-samples", type=int, default=0, help="deals per triple of classes (0 = skip)")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--out", default=str(TABLE_DIR))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if args.e2_samples:
        print(f"Building E2 with {args.e2_samples} deals per pair on {args.device}")
        started = time.time()
        e2 = build_e2(args.e2_samples, device=args.device, seed=args.seed)
        save_tables(e2=e2, meta={"e2_samples": args.e2_samples, "e2_seed": args.seed}, table_dir=out)
        print(f"  done in {time.time() - started:.0f}s")
    if args.j3_samples:
        print(f"Building J3 with {args.j3_samples} deals per triple on {args.device}")
        started = time.time()
        prob, w3 = build_j3_sorted(args.j3_samples, device=args.device, seed=args.seed + 1)
        save_tables(j3_prob=prob, j3_w3=w3, meta={"j3_samples": args.j3_samples, "j3_seed": args.seed + 1}, table_dir=out)
        print(f"  done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
