"""Write solutions in the compact format the viewer loads.

One JSON file per setup (``<id>.json``, or ``<id>.json.gz`` when compressed) plus an
``index.json`` listing every setup. Per-hand arrays are packed as base64 so a setup
stays small:

  strategy  uint8  [169 x A]  action frequency, 255 = always
  range     uint8  [169]      share of the times the player is dealt this hand that their own
                              earlier choices bring it to this decision, 255 = always
  ev        uint16 [169 x A]  points for each action, scaled between ev_range[0] and ev_range[1];
                              65535 marks "this hand cannot be here"
"""

from __future__ import annotations

import base64
import gzip
import json
import os
import zlib
from pathlib import Path

import numpy as np

from .cfr import Solution
from .config import UNIT, Setup
from .icm import icm

FORMAT_VERSION = 1
EV_MISSING = 65535
# Libraries leave out the detail of decisions reached in fewer than 1 hand in 10,000.
LIBRARY_MIN_REACH = 1e-4
INDEX_KEYS = ("id", "players", "stacks", "tier", "template", "lookahead")
# What reading a file raises when a stop cut it off while it was being written.
UNREADABLE = (OSError, EOFError, ValueError, zlib.error)


def setup_id(setup: Setup) -> str:
    stacks = "-".join(f"{s:g}".replace(".", "p") for s in setup.stacks_bb)
    return f"{setup.n}p-{stacks}"


def tier_for(solution: Solution) -> str:
    """Accuracy label shown in the viewer."""
    name = solution.tree.template.name
    if name in ("pushfold", "jamfold"):
        return "exact"
    deepest = max(solution.tree.setup.stacks_bb)
    second = sorted(solution.tree.setup.stacks_bb)[-2]
    return "good" if min(deepest, second) <= 30 else "approx"


def _b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def _pack_strategy(strategy: np.ndarray) -> str:
    return _b64(np.clip(np.rint(strategy * 255.0), 0, 255).astype(np.uint8))


def _pack_range(reach: np.ndarray) -> str:
    return _b64(np.clip(np.rint(reach * 255.0), 0, 255).astype(np.uint8))


def _pack_ev(ev: np.ndarray):
    finite = np.isfinite(ev)
    if not finite.any():
        return _b64(np.full(ev.shape, EV_MISSING, dtype="<u2")), [0.0, 0.0]
    lo, hi = float(ev[finite].min()), float(ev[finite].max())
    span = hi - lo if hi > lo else 1.0
    q = np.where(finite, np.rint((np.where(finite, ev, lo) - lo) / span * 65534.0), EV_MISSING)
    return _b64(q.astype("<u2")), [round(lo, 4), round(hi, 4)]


def trim_rare_lines(data: dict, min_reach: float) -> dict:
    """Leave out what follows decisions that play reaches less often than ``min_reach``.

    Such a decision is kept as a stub marked ``rare`` (who acts, the pot, expected points)
    so the viewer can say why it has no chart; everything below it is dropped and the
    remaining nodes are renumbered. Deep trees are mostly lines like these, and their
    strategies are the least converged part of a solution.
    """
    if min_reach <= 0:
        return data
    full, new_id, nodes = set(), {}, []
    for node in data["nodes"]:                      # parents always come before their children
        old, parent = node["id"], node["parent"]
        if parent >= 0 and parent not in full:
            continue
        if node.get("end") or node.get("rare"):
            node = dict(node)
        elif parent < 0 or node["prob"] >= min_reach:
            full.add(old)
            node = dict(node)
        else:
            node = {k: node[k] for k in ("id", "parent", "prob", "contrib", "status", "points", "player")}
            node["rare"] = True
        new_id[old] = len(nodes)
        nodes.append(node)
    for node in nodes:
        node["id"] = new_id[node["id"]]
        node["parent"] = new_id.get(node["parent"], -1)
        if "actions" in node:
            node["actions"] = [dict(a, child=new_id[a["child"]]) for a in node["actions"]]
    return dict(data, nodes=nodes, min_reach=max(float(min_reach), float(data.get("min_reach", 0.0))))


def solution_to_dict(solution: Solution, lookahead: bool | None = None, min_reach: float = 0.0) -> dict:
    tree = solution.tree
    setup = tree.setup
    n = tree.n_players
    nodes = []
    for node in range(tree.n_nodes):
        status = "".join(
            "f" if tree.folded[node, p] else "a" if tree.allin[node, p] else "-" for p in range(n)
        )
        points = solution.line_points(node)
        base = {
            "id": node,
            "parent": int(tree.parent[node]),
            "prob": round(solution.node_probability(node), 6),
            "contrib": [round(float(c) / UNIT, 2) for c in tree.contrib[node]],
            "status": status,
            "points": [None if np.isnan(v) else round(float(v), 3) for v in points],
        }
        if tree.actor[node] < 0:
            base["end"] = True
            nodes.append(base)
            continue
        row = tree.decision_index[node]
        n_act = len(tree.actions[node])
        strategy = solution.strategy[row, :, :n_act]
        weights = solution.range_at(node)
        freq = (weights[:, None] * strategy).sum(axis=0)
        ev_b64, ev_range = _pack_ev(solution.action_ev(node))
        base.update({
            "player": int(tree.actor[node]),
            "actions": [
                {
                    "kind": a.kind,
                    "to": round(a.to / UNIT, 2),
                    "label": a.label(),
                    "child": int(tree.children[node, i]),
                    "freq": round(float(freq[i]), 4),
                }
                for i, a in enumerate(tree.actions[node])
            ],
            "strategy": _pack_strategy(strategy),
            "range": _pack_range(solution.own_reach[tree.actor[node], node]),
            "ev": ev_b64,
            "ev_range": ev_range,
        })
        nodes.append(base)

    if setup.chip_ev:
        now = [float(s) for s in setup.stacks_bb]
    else:
        now = [float(v) for v in icm(np.array(setup.stacks_bb), setup.payouts)]
    return trim_rare_lines({
        "version": FORMAT_VERSION,
        "id": setup_id(setup),
        "players": n,
        "seats": list(setup.seats),
        "stacks": list(setup.stacks_bb),
        "payouts": list(setup.payouts[:n]),
        "template": tree.template.name,
        "tier": tier_for(solution),
        "lookahead": bool(solution.lookahead if lookahead is None else lookahead),
        "unit": "bb" if setup.chip_ev else "pts",
        "now": [round(v, 4) for v in now],
        "ev": [round(float(v), 4) for v in solution.ev],
        "exploitability": round(solution.max_exploitability, 5),
        "iterations": solution.iterations,
        "nodes": nodes,
    }, min_reach)


def index_entry(solution: Solution, lookahead: bool | None = None) -> dict:
    setup = solution.tree.setup
    return {
        "id": setup_id(setup),
        "players": setup.n,
        "stacks": list(setup.stacks_bb),
        "tier": tier_for(solution),
        "template": solution.tree.template.name,
        "lookahead": bool(solution.lookahead if lookahead is None else lookahead),
    }


def solution_file(out_dir, setup_or_id) -> Path | None:
    """The file holding a setup in ``out_dir`` (compressed or plain), or None."""
    name = setup_or_id if isinstance(setup_or_id, str) else setup_id(setup_or_id)
    for suffix in (".json.gz", ".json"):
        path = Path(out_dir) / f"{name}{suffix}"
        if path.exists():
            return path
    return None


def read_solution(path) -> dict:
    """Load a solution file written by ``write_solution``."""
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw)


def write_whole(path: Path, content: bytes) -> None:
    """Write a file under another name and rename it, so a stop mid-write leaves no half-written file."""
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(content)
    os.replace(partial, path)


def _write_data(data: dict, out_dir: Path, compress: bool) -> Path:
    text = json.dumps(data, separators=(",", ":")).encode()
    plain, packed = out_dir / f"{data['id']}.json", out_dir / f"{data['id']}.json.gz"
    path, other = (packed, plain) if compress else (plain, packed)
    # mtime=0 keeps the bytes identical from run to run, so unchanged setups do not show up as changes.
    write_whole(path, gzip.compress(text, 9, mtime=0) if compress else text)
    other.unlink(missing_ok=True)
    return path


def write_solution(solution: Solution, out_dir, lookahead: bool | None = None, min_reach: float = 0.0,
                   compress: bool = False) -> dict:
    """Write ``<out_dir>/<id>.json`` (``.json.gz`` if ``compress``) and return the entry for the index.

    ``min_reach`` leaves out rarely reached lines, see ``trim_rare_lines``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_data(solution_to_dict(solution, lookahead=lookahead, min_reach=min_reach), out_dir, compress)
    return index_entry(solution, lookahead=lookahead)


def compact_library(out_dir, min_reach: float = LIBRARY_MIN_REACH, log=print) -> tuple[int, int]:
    """Rewrite every solution in ``out_dir`` compressed and without rarely reached lines.

    Returns (bytes before, bytes after). Safe to run again.
    """
    out_dir = Path(out_dir)
    before = after = count = 0
    for path in sorted(out_dir.glob("*.json")) + sorted(out_dir.glob("*.json.gz")):
        if path.name == "index.json":
            continue
        before += path.stat().st_size
        data = trim_rare_lines(read_solution(path), min_reach)
        after += _write_data(data, out_dir, compress=True).stat().st_size
        count += 1
    if log:
        log(f"{count} setups: {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB")
    return before, after


def write_index(entries: list[dict], out_dir, payouts=None, note: str = "") -> None:
    """Write ``index.json`` (merging with entries already there)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "index.json"
    merged = {}
    if path.exists():
        try:
            merged = {e["id"]: e for e in json.loads(path.read_text()).get("setups", [])}
        except (*UNREADABLE, KeyError, TypeError, AttributeError):
            merged = entries_from_files(out_dir)       # the index was cut off mid-write
    merged.update({e["id"]: e for e in entries})
    setups = sorted(merged.values(), key=lambda e: (-e["players"], e["stacks"]))
    index = {"version": FORMAT_VERSION, "note": note, "setups": setups}
    if payouts is not None:
        index["payouts"] = list(payouts)
    write_whole(path, json.dumps(index, separators=(",", ":")).encode())


def entries_from_files(out_dir) -> dict:
    """Index entries by id, read back from the solution files in ``out_dir``. Unreadable files are left out."""
    out_dir = Path(out_dir)
    entries = {}
    for path in sorted(out_dir.glob("*.json")) + sorted(out_dir.glob("*.json.gz")):
        if path.name == "index.json":
            continue
        try:
            data = read_solution(path)
            entries[data["id"]] = {k: data.get(k) for k in INDEX_KEYS}
        except (*UNREADABLE, KeyError, TypeError, AttributeError):
            continue
    return entries
