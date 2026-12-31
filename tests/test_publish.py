import json

import pytest

from solver.publish import check_library, site_files, slices


def make_viewer(tmp_path, ids=("2p-7-7", "2p-5-11", "4p-10-10-10-10")):
    viewer = tmp_path / "viewer"
    (viewer / "data").mkdir(parents=True)
    for name in ("index.html", "app.js", "style.css", ".nojekyll", ".DS_Store"):
        (viewer / name).write_text("x")
    for i, setup in enumerate(ids):
        (viewer / "data" / f"{setup}.json.gz").write_bytes(b"x" * 100 * (i + 1))
    (viewer / "data" / "index.json").write_text(json.dumps({"setups": [{"id": setup} for setup in ids]}))
    return viewer


def test_site_files_separate_the_page_from_the_charts(tmp_path):
    viewer = make_viewer(tmp_path)
    (viewer / "data" / "2p-7-7.json.gz.partial").write_text("left behind by a stop")
    page, charts = site_files(viewer)
    assert sorted(str(p) for p in page) == [".nojekyll", "app.js", "data/index.json", "index.html", "style.css"]
    assert sorted(p.name for p in charts) == ["2p-5-11.json.gz", "2p-7-7.json.gz", "4p-10-10-10-10.json.gz"]


def test_slices_keep_every_file_and_respect_the_limit(tmp_path):
    viewer = make_viewer(tmp_path)
    _, charts = site_files(viewer)
    parts = slices(viewer, charts, limit_bytes=350)
    assert [f for part in parts for f in part] == charts and len(parts) == 2
    assert all(sum((viewer / f).stat().st_size for f in part) <= 350 for part in parts)
    assert len(slices(viewer, charts, limit_bytes=10)) == 3          # a file bigger than the limit still goes up


def test_a_library_that_disagrees_with_its_index_is_not_published(tmp_path):
    viewer = make_viewer(tmp_path)
    assert check_library(viewer) == 3
    (viewer / "data" / "2p-5-11.json.gz").unlink()
    with pytest.raises(SystemExit, match="1 listed without a file"):
        check_library(viewer)
