import base64
import json

import numpy as np
import pytest
import torch

from solver import cards, equity
from solver.config import Setup
from solver.export import (EV_MISSING, compact_library, entries_from_files, read_solution, setup_id, solution_file,
                           solution_to_dict, trim_rare_lines, write_index, write_solution)
from solver.tree import JAMFOLD, build_tree

have_e2 = (equity.TABLE_DIR / equity.E2_FILE).exists()
pytestmark = pytest.mark.skipif(not have_e2, reason="equity tables not built")


@pytest.fixture(scope="module")
def solution():
    from solver.cfr import Solver, Tables

    torch.set_grad_enabled(False)
    return Solver(build_tree(Setup((10, 10)), JAMFOLD), Tables("cpu")).solve(max_iters=300)


def test_setup_ids_are_file_safe():
    assert setup_id(Setup((10, 10, 10, 10))) == "4p-10-10-10-10"
    assert setup_id(Setup((2.5, 13, 1.5))) == "3p-2p5-13-1p5"


def test_exported_solution_round_trips(solution):
    data = solution_to_dict(solution)
    assert data["seats"] == ["SB", "BB"] and data["stacks"] == [10.0, 10.0]
    assert data["tier"] == "exact" and data["lookahead"] is False and data["unit"] == "pts"
    assert data["now"] == pytest.approx([40.0, 40.0])
    assert sum(data["ev"]) == pytest.approx(80.0, abs=1e-2)

    root = data["nodes"][0]
    assert root["player"] == 0 and root["parent"] == -1 and root["prob"] == pytest.approx(1.0, abs=1e-4)
    assert [a["kind"] for a in root["actions"]] == ["fold", "allin"]
    assert sum(a["freq"] for a in root["actions"]) == pytest.approx(1.0, abs=1e-3)

    n_act = len(root["actions"])
    strategy = np.frombuffer(base64.b64decode(root["strategy"]), dtype=np.uint8).reshape(169, n_act)
    assert strategy[cards.CLASS_INDEX["AA"], 1] == 255 and strategy[cards.CLASS_INDEX["72o"], 1] == 0
    assert np.all(np.abs(strategy.sum(axis=1).astype(int) - 255) <= 1)
    reach = np.frombuffer(base64.b64decode(root["range"]), dtype=np.uint8)
    assert (reach == 255).all()                     # nobody has acted yet: every hand is in range

    packed = np.frombuffer(base64.b64decode(root["ev"]), dtype="<u2").reshape(169, n_act)
    lo, hi = root["ev_range"]
    ev = lo + packed.astype(float) / 65534.0 * (hi - lo)
    assert (packed != EV_MISSING).all()
    aces = cards.CLASS_INDEX["AA"]
    assert ev[aces, 1] > ev[aces, 0] + 1.0          # shoving aces beats folding them
    assert ev[:, 0] == pytest.approx(np.full(169, ev[0, 0]), abs=0.01)   # folding is worth the same with any hand

    # The big blind only keeps the hands the small blind's shove leaves it with: all of them.
    facing = data["nodes"][root["actions"][1]["child"]]
    assert facing["player"] == 1 and facing["status"] == "a-"
    assert facing["contrib"] == [10.0, 1.0]
    ends = [n for n in data["nodes"] if n.get("end")]
    assert len(ends) == 3 and all(len(n["points"]) == 2 for n in ends)


def test_files_and_index(solution, tmp_path):
    entry = write_solution(solution, tmp_path)
    assert entry == {"id": "2p-10-10", "players": 2, "stacks": [10.0, 10.0], "tier": "exact",
                     "template": "jamfold", "lookahead": False}
    assert json.loads((tmp_path / "2p-10-10.json").read_text())["id"] == "2p-10-10"
    write_index([entry], tmp_path, payouts=(50, 30, 20, 0))
    other = dict(entry, id="2p-6-20", stacks=[6.0, 20.0])
    write_index([other], tmp_path, payouts=(50, 30, 20, 0))     # merges with what is there
    index = json.loads((tmp_path / "index.json").read_text())
    assert [e["id"] for e in index["setups"]] == ["2p-6-20", "2p-10-10"]
    assert index["payouts"] == [50, 30, 20, 0]


def test_rare_lines_are_left_out(solution):
    full = solution_to_dict(solution)
    assert trim_rare_lines(full, 0.0) is full
    root = full["nodes"][0]
    facing = full["nodes"][root["actions"][1]["child"]]           # the big blind facing a shove
    assert 0.3 < facing["prob"] < 0.9

    # A threshold above that decision's frequency turns it into a stub and drops what follows it.
    cut = trim_rare_lines(full, facing["prob"] + 0.01)
    assert cut["min_reach"] == pytest.approx(facing["prob"] + 0.01)
    assert [n["id"] for n in cut["nodes"]] == list(range(len(cut["nodes"])))
    assert len(cut["nodes"]) == 3 and len(full["nodes"]) == 5
    new_root = cut["nodes"][0]
    assert "strategy" in new_root and new_root["actions"][1]["freq"] == root["actions"][1]["freq"]   # the start is always kept
    stub = cut["nodes"][new_root["actions"][1]["child"]]
    assert stub["rare"] is True and stub["player"] == 1 and stub["parent"] == 0
    assert "strategy" not in stub and "actions" not in stub
    assert stub["points"] == facing["points"] and stub["contrib"] == facing["contrib"]
    assert cut["nodes"][new_root["actions"][0]["child"]].get("end") is True
    assert trim_rare_lines(cut, facing["prob"] + 0.01)["nodes"] == cut["nodes"]      # trimming twice changes nothing
    assert len(full["nodes"]) == 5                                                    # the input is left alone

    # A threshold nothing falls under keeps every node.
    assert trim_rare_lines(full, 1e-9)["nodes"] == full["nodes"]
    assert solution_to_dict(solution, min_reach=facing["prob"] + 0.01)["nodes"] == cut["nodes"]


def test_compact_library_compresses_in_place(solution, tmp_path):
    write_solution(solution, tmp_path)
    plain = tmp_path / "2p-10-10.json"
    assert solution_file(tmp_path, "2p-10-10") == plain
    original = read_solution(plain)
    before, after = compact_library(tmp_path, min_reach=1e-6, log=None)
    packed = tmp_path / "2p-10-10.json.gz"
    assert not plain.exists() and solution_file(tmp_path, Setup((10, 10))) == packed
    assert before == len(json.dumps(original, separators=(",", ":"))) and after == packed.stat().st_size < before
    assert read_solution(packed) == dict(original, min_reach=1e-6)
    assert compact_library(tmp_path, min_reach=1e-6, log=None) == (after, after)      # running again changes nothing

    # Writing the plain form again replaces the compressed file, so a setup never has two files.
    write_solution(solution, tmp_path)
    assert plain.exists() and not packed.exists()
    write_solution(solution, tmp_path, compress=True)
    assert packed.exists() and not plain.exists()


def test_library_solves_in_batches_and_skips_what_is_done(tmp_path):
    from solver.cfr import Tables
    from solver.library import solve_library

    torch.set_grad_enabled(False)
    tables = Tables("cpu")
    stacks = [(7, 7), (5, 11), (10, 4)]
    lines = []
    entries = solve_library(stacks, tmp_path, tables=tables, grid=None, batch=2, max_iters=200, target=0.001,
                            log=lines.append)
    assert [e["id"] for e in entries] == ["2p-7-7", "2p-5-11", "2p-10-4"]
    assert all(e["template"] == "pushfold" and e["lookahead"] is False for e in entries)
    assert len(lines) == 2                                   # one batch of two, one of one
    index = json.loads((tmp_path / "index.json").read_text())
    assert len(index["setups"]) == 3

    # The batched result matches solving the setup on its own.
    alone = solve_library([(7, 7)], tmp_path / "alone", tables=tables, grid=None, max_iters=200, target=0.001, log=None)
    one = read_solution(tmp_path / "alone" / "2p-7-7.json.gz")       # libraries are written compressed
    both = read_solution(tmp_path / "2p-7-7.json.gz")
    assert alone[0]["id"] == "2p-7-7"
    assert both["ev"] == pytest.approx(one["ev"], abs=0.02)
    assert both["nodes"][0]["actions"][1]["freq"] == pytest.approx(one["nodes"][0]["actions"][1]["freq"], abs=0.01)

    # Running again solves nothing new.
    lines.clear()
    again = solve_library(stacks, tmp_path, tables=tables, grid=None, batch=2, log=lines.append)
    assert len(again) == 3 and lines == ["3 of 3 setups already solved; 0 to go"]


def test_index_is_rebuilt_when_a_stop_cut_it_off(solution, tmp_path):
    entry = write_solution(solution, tmp_path, compress=True)
    write_index([entry], tmp_path)
    assert not list(tmp_path.glob("*.partial"))                      # written whole: no leftover
    index = tmp_path / "index.json"
    index.write_bytes(index.read_bytes()[:40])                       # half an index
    (tmp_path / "2p-3-3.json.gz").write_bytes(b"\x1f\x8b half a file")
    assert list(entries_from_files(tmp_path)) == ["2p-10-10"]        # the damaged file is left out
    write_index([], tmp_path)
    assert json.loads(index.read_text())["setups"] == [entry]


def test_library_solves_again_what_a_stop_cut_off(tmp_path):
    from solver.cfr import Tables
    from solver.library import solve_library

    torch.set_grad_enabled(False)
    tables = Tables("cpu")
    stacks = [(7, 7), (5, 11)]
    solve_library(stacks, tmp_path, tables=tables, grid=None, batch=2, max_iters=100, target=0.001, log=None)
    cut = tmp_path / "2p-7-7.json.gz"
    whole = cut.read_bytes()
    cut.write_bytes(whole[: len(whole) // 2])                        # stopped in the middle of this file
    (tmp_path / "2p-5-11.json.gz.partial").write_bytes(b"left behind")

    lines = []
    entries = solve_library(stacks, tmp_path, tables=tables, grid=None, batch=2, max_iters=100, target=0.001,
                            log=lines.append)
    assert lines[0].startswith("1 file could not be read")
    assert lines[1] == "1 of 2 setups already solved; 1 to go"
    assert sorted(e["id"] for e in entries) == ["2p-5-11", "2p-7-7"]
    assert read_solution(cut)["id"] == "2p-7-7"                      # whole again
    assert not list(tmp_path.glob("*.partial"))
    assert len(json.loads((tmp_path / "index.json").read_text())["setups"]) == 2
