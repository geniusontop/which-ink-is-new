"""Separate sensitivity check on usable records from previously untested participants.

Exclude writers with any group-level warning and symbols with any individual
warning. Require five intact records for each remaining symbol and draw one
repetition per writer-symbol. Apply the already frozen method, no refitting.
"""

from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import TemporaryDirectory
from pathlib import Path
from urllib.request import urlopen
import shutil
import argparse
import csv
import hashlib
import io
import string

import numpy as np
from stress.data import URL, DATA, prepare
from stress.evaluate import RESULTS, CONDITIONS, process, verify, HERE
from stress.stats import tables, METHODS, TIMES

DATASET = DATA / "additional.zip"
DIGEST = "6291f9430f708b5e36569fe52b8d71c8166396aac97b751e34adb8e00ff946e8"
ALPHABET = string.digits + string.ascii_lowercase + string.ascii_uppercase
LOCK = HERE / "external.sha256"


def check(path):
    h = hashlib.sha256()
    with ZipFile(path) as source:
        assert len(source.namelist()) == len(set(source.namelist())) == 35
        for name in sorted(source.namelist()):
            h.update(name[:3].encode() + hashlib.sha256(source.read(name)).digest())
    assert h.hexdigest() == DIGEST


def fetch(source=None):
    if DATASET.exists():
        return check(DATASET)
    DATA.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DATA) as folder:
        if not source:
            source = Path(folder) / "src.zip"
            with urlopen(URL, timeout=180) as f, source.open("wb") as out:
                shutil.copyfileobj(f, out)
        path = Path(folder) / "subset.zip"
        with ZipFile(source) as z, ZipFile(path, "w", compression=ZIP_DEFLATED) as dst:
            for name in z.namelist():
                if "/data/preprocessed/corrupted/" in name and not name.endswith(("/", "_info")):
                    dst.writestr(Path(name).name[:3], z.read(name))
        check(path)
        path.replace(DATASET)


def exclusions(text):
    omit = set()
    symbols = set()
    for line in text.splitlines():
        if line.startswith("- "):
            section = line[2:].strip()
        elif line.startswith("    - "):
            w = int(line[6:9])
            if section == "Scribble" or "(" in line:
                omit.add(w)
        elif line.startswith("        - "):
            symbols.add((w, ALPHABET.index(line[10])))
        else:
            assert not line.strip(), line
    assert len(omit) == 13
    return omit, symbols


def parse(line):
    a = np.fromstring(line, sep=" ").reshape(-1, 5)
    if len(a) < 2 or not np.isfinite(a).all() or a[0, 3] != 1 or not np.isin(a[:, 3], [0, 1]).all():
        return None
    strokes = np.split(a[:, :3].copy(), np.flatnonzero(a[1:, 3]) + 1)
    return strokes if any(np.ptp(q[:, :2], axis=0).max() > 0 for q in strokes) else None


def extra_jobs():
    fetch()
    original = set(prepare())
    with ZipFile(DATASET) as z:
        omit, flagged = exclusions(z.read("inf").decode())
        for name in sorted(z.namelist()):
            if not name.isdigit() or int(name) in omit:
                continue
            w = int(name)
            assert w not in original
            lines = z.read(name).splitlines()
            assert len(lines) == 620
            for symbol in range(62):
                if (w, symbol) in flagged:
                    continue
                indices = range(5 * symbol, 5 * symbol + 5)
                if not all(
                    np.argmax(np.fromstring(lines[2 * j + 1], sep=" ")) == symbol for j in indices
                ):
                    continue
                samples = [parse(lines[2 * j]) for j in indices]
                if any(x is None for x in samples):
                    continue
                rep = int(np.random.default_rng([841154, w, symbol]).integers(5))
                yield w, indices[rep], samples[rep], True


def run(jobs):
    p = RESULTS / "additional.csv"
    with ProcessPoolExecutor(2) as pool, p.with_suffix(".partial").open("w", newline="") as f:
        for i, group in enumerate(pool.map(process, jobs, chunksize=4)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=group[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(group)
            if i % 100 == 0:
                print(i, len(jobs), flush=True)
    p.with_suffix(".partial").replace(p)


def analyze(jobs, validate):
    expected = {(w, j, c) for w, j, _, _ in jobs for c in CONDITIONS}
    groups = {k: {} for k in CONDITIONS}
    with (RESULTS / "additional.csv").open() as f:
        for r in csv.DictReader(f):
            w, j, c = int(r["writer"]), int(r["index"]), r["condition"]
            expected.remove((w, j, c))
            groups[c][w, j] = (*[float(r[k]) for k in METHODS + TIMES], r["niels_status"] != "ok")
    assert not expected
    rows = tables(groups)["effects"]
    f = io.StringIO()
    out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    path = RESULTS / "additional_effects.csv"
    if validate:
        assert f.getvalue() == path.read_text()
    else:
        path.write_text(f.getvalue())
    for r in rows:
        if r["method"] == "cloud_order":
            print(
                r["condition"],
                r["n"],
                round(r["proposed_mean_px"], 4),
                round(r["baseline_mean_px"], 4),
                "full",
                r["full_pass"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "run", "check"])
    parser.add_argument("--source")
    args = parser.parse_args()
    verify()
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fetch(args.source)
    jobs = list(extra_jobs())
    print("Distinct recordings and writers", len(jobs), len({j[0] for j in jobs}), flush=True)
    assert len({j[0] for j in jobs}) == 21
    if args.mode == "prepare":
        with LOCK.open("x") as f:
            f.write(sha + "\n")
    else:
        assert LOCK.read_text().strip() == sha
        if args.mode == "run":
            run(jobs)
        analyze(jobs, args.mode == "check")
