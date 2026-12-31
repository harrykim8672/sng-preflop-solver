"""Publish the viewer folder as the website (the ``gh-pages`` branch on GitHub).

    python -m solver.publish              # upload viewer/ and replace the website with it
    python -m solver.publish --dry-run    # prepare everything, upload nothing

The chart library is several hundred megabytes, so it is not kept in the main branch:
that would make every download of the code that large, and every new library would add
its full size to the repository for good. Instead the website branch is rebuilt from the
``viewer`` folder each time and replaces the one before it.

The files go up in slices to a temporary branch, so no single upload is large and the
live site is untouched until everything has arrived. The last step switches the website
branch to the new files in one move.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE_BRANCH = "gh-pages"
UPLOAD_BRANCH = "gh-pages-upload"
SKIP = (".DS_Store",)


def site_files(viewer: Path) -> tuple[list[Path], list[Path]]:
    """The files to publish, relative to ``viewer``: (the page and the index, the chart files)."""
    page, charts = [], []
    for path in sorted(viewer.rglob("*")):
        if not path.is_file() or path.name in SKIP or path.name.endswith(".partial"):
            continue
        rel = path.relative_to(viewer)
        is_chart = rel.parts[0] == "data" and rel.name != "index.json"
        (charts if is_chart else page).append(rel)
    return page, charts


def check_library(viewer: Path) -> int:
    """Refuse to publish a library whose index and files disagree. Returns the number of setups."""
    index_path = viewer / "data" / "index.json"
    if not (viewer / "index.html").exists() or not index_path.exists():
        raise SystemExit(f"{viewer} needs index.html and data/index.json")
    listed = {entry["id"] for entry in json.loads(index_path.read_text())["setups"]}
    present = {p.name.split(".json")[0] for p in (viewer / "data").glob("*.json*") if p.name != "index.json"}
    if listed != present:
        missing, extra = sorted(listed - present), sorted(present - listed)
        raise SystemExit(f"the index and the chart files disagree: {len(missing)} listed without a file "
                         f"(e.g. {missing[:3]}), {len(extra)} files not listed (e.g. {extra[:3]})")
    return len(listed)


def slices(viewer: Path, charts: list[Path], limit_bytes: int) -> list[list[Path]]:
    """Split the chart files into runs of at most ``limit_bytes``."""
    out, current, size = [], [], 0
    for rel in charts:
        file_size = (viewer / rel).stat().st_size
        if current and size + file_size > limit_bytes:
            out.append(current)
            current, size = [], 0
        current.append(rel)
        size += file_size
    if current:
        out.append(current)
    return out


def publish(viewer: Path = ROOT / "viewer", slice_mb: int = 60, dry_run: bool = False, log=print) -> None:
    viewer = Path(viewer).resolve()
    setups = check_library(viewer)

    def project(*args: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout.strip()

    remote, name, email = project("remote", "get-url", "origin"), project("config", "user.name"), project("config", "user.email")
    page, charts = site_files(viewer)
    parts = slices(viewer, charts, slice_mb * 1_000_000)
    total_mb = sum((viewer / rel).stat().st_size for rel in page + charts) / 1e6
    log(f"{setups} setups, {len(page) + len(charts)} files, {total_mb:.0f} MB, in {len(parts) + 1} uploads to {remote}")

    build = Path(tempfile.mkdtemp(prefix="sng-site-"))
    # The files are read where they are; only git's own copy of them goes into the temporary folder.
    base = ["git", f"--git-dir={build / '.git'}", f"--work-tree={viewer}"]

    def git(*args: str, stdin: bytes | None = None) -> str:
        done = subprocess.run([*base, *args], input=stdin, capture_output=True)
        if done.returncode:
            raise RuntimeError(f"git {args[0]} failed: {done.stderr.decode(errors='replace').strip()[-400:]}")
        return done.stdout.decode().strip()

    def push(*args: str) -> None:
        if dry_run:
            return
        for attempt in range(1, 5):
            try:
                git("push", "--quiet", remote, *args)
                return
            except RuntimeError as error:
                if attempt == 4:
                    raise
                log(f"    upload failed ({str(error).splitlines()[-1][:120]}); trying again in {20 * attempt}s")
                time.sleep(20 * attempt)

    try:
        subprocess.run(["git", "init", "--quiet", "--initial-branch", SITE_BRANCH, str(build)], check=True)
        for key, value in (("user.name", name), ("user.email", email), ("http.postBuffer", "524288000"),
                           ("gc.auto", "0"), ("core.excludesFile", "/dev/null")):
            git("config", key, value)
        started = time.time()
        for number, part in enumerate([page, *parts], start=1):
            git("add", "--force", "--pathspec-from-file=-", "--pathspec-file-nul",
                stdin=b"\0".join(str(rel).encode() for rel in part))
            git("commit", "--quiet", "-m", f"Upload part {number} of {len(parts) + 1}")
            # --force only replaces what an earlier, interrupted upload left on the temporary branch.
            push("--force", f"HEAD:refs/heads/{UPLOAD_BRANCH}")
            size = sum((viewer / rel).stat().st_size for rel in part) / 1e6
            log(f"  part {number}/{len(parts) + 1}: {len(part)} files, {size:.0f} MB  (total {time.time() - started:.0f}s)")

        committed = len(git("ls-tree", "-r", "--name-only", "HEAD").splitlines())
        if committed != len(page) + len(charts):
            raise RuntimeError(f"{committed} files were prepared, {len(page) + len(charts)} expected")
        # One commit holding the whole site. Everything in it has already arrived, so this last upload is tiny.
        site = git("commit-tree", "HEAD^{tree}", "-m", f"Publish the viewer with {setups} solved setups")
        push("--force", f"{site}:refs/heads/{SITE_BRANCH}")
        push("--delete", UPLOAD_BRANCH)
        log("nothing was uploaded (dry run)" if dry_run else
            f"published: the {SITE_BRANCH} branch now holds {committed} files; the page updates within about ten minutes")
    finally:
        shutil.rmtree(build, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Publish the viewer folder as the website.")
    parser.add_argument("--viewer", default=str(ROOT / "viewer"))
    parser.add_argument("--slice-mb", type=int, default=60, help="most megabytes per upload")
    parser.add_argument("--dry-run", action="store_true", help="prepare everything, upload nothing")
    args = parser.parse_args(argv)
    publish(args.viewer, slice_mb=args.slice_mb, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
