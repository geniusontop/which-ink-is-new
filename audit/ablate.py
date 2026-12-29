"""One-factor perturbations of the source-locked trajectory solver.

Run from project root with PYTHONPATH=.local:. python3 -B -m audit.ablate
or add --check to validate saved scores, replay a record and regenerate summaries.
"""
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
import ctypes as C
import inspect
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import fast_seed
import gap
import method
from examples import uniform
from stress.data import prepare
from stress.evaluate import jobs, paired_indices, verify
from stress.render import CONDITIONS, observations

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = HERE / "results/ablate_raw.csv"
SUMMARY = HERE / "results/ablate_effects.csv"
# One factor at a time. Fixed radii cover the prior and a nominal middle width.
COMPONENTS = {
    "single": {"single": True},
    "no_filter": {"no_filter": True},
    "no_restore": {"no_restore": True},
    "no_bridge": {"no_bridge": True},
    "no_waypoints": {"cap": 0, "side_cap": 0},
    "no_reversal": {"no_reversal": True},
    "no_direction": {"no_direction": True},
    "fixed_2.6": {"fixed": 2.6},
    "fixed_1.5": {"fixed": 1.5},
    "lbfgs": {"lbfgs": True},
}
RANGES = {
    "search": (3, 5), "threshold": (2, 6), "area": (3, 9), "cap": (3, 9),
    "clip": (2., 3.), "span": (1., 1.7), "clear": (1.6, 2.6),
    "spacing": (2.1, 3.5), "proximity": (3.9, 6.5), "prior": (1.95, 3.25),
    "steps": (5, 9),
}
CASES = {**COMPONENTS, **{f"{k}_{v:g}": {k: v} for k, pair in RANGES.items() for v in pair}}


def edit(text, replacements):
    """Fail on source drift, even before compilation."""
    for old, new in replacements:
        assert old in text, old
        text = text.replace(old, new)
    return text


def function(fn, replacements=(), **extras):
    source = edit(inspect.getsource(fn), replacements)
    env = {**fn.__globals__, **extras}
    exec(compile(source, "<ablation of " + fn.__name__ + ">", "exec"), env)
    return env[fn.__name__]


def native(folder):
    # Compile in temporary storage. None of the original libraries is modified.
    graph = edit((ROOT / "coverage.cpp").read_text(), [
        ("max_anchors = 8", "max_anchors = 11"),
        ("a < max_anchors && uncovered()", "a < 2 + insertion_cap && uncovered()"),
        ("if (a == 0 || b == 1)", "if (!drop_direction && (a == 0 || b == 1))"),
    ])
    solver = edit((ROOT / "optimize.cpp").read_text(), [
        ("r-2.6", "r-prior_center"),
        ("sys.solve(damping,update.data(),width!=0)",
         "sys.solve(damping,update.data(),width!=0 && !freeze_width)"),
        ("double x=(i==n-1?dir[2]", "if(drop_direction && (i==0 || i==n-1)) continue;\n"
         "            double x=(i==n-1?dir[2]"),
    ])
    controls = '''extern "C" {
        int insertion_cap=6, drop_direction=0, freeze_width=0;
        double prior_center=2.6;
    }
    '''
    library = str(Path(folder) / "instrument.so")
    subprocess.run([os.getenv("CXX", "g++"), "-std=c++17", "-O3", "-ffp-contract=off",
                    "-shared", "-fPIC", "-x", "c++", "-", "-o", library],
                   input=controls + graph + "\n" + solver, text=True, check=True)
    lib = C.CDLL(library)
    for name, ref in (("coverage_seed", fast_seed._native), ("optimize", method.engine.optimize)):
        func = getattr(lib, name)
        func.restype, func.argtypes = ref.restype, ref.argtypes
    return lib


def instrument(folder):
    """Make local function copies carrying explicit switches for each intervention."""
    lib = native(folder)
    cov = function(fast_seed.coverage, _native=lib.coverage_seed)
    mask = function(method.persistence, [
        ("gone >= 4", "gone >= threshold"),
        ("N = 4", "N = search"),
        ("score[N, N] + 4", "score[N, N] + threshold"),
        ("# Dilation by", "if single:\n                keep[:] = False\n"
         "                keep[iy, ix] = True\n            # Dilation by"),
        ("after = after | b", "if no_restore:\n            b &= after\n"
         "        else:\n            after = after | b"),
        ("core = additions", "if no_filter:\n        return b, after\n    core = additions"),
        ("CC_STAT_AREA] >= 6", "CC_STAT_AREA] >= area"),
    ])
    bridge = function(gap.seed, [
        ("np.minimum(clear, 2.5)", "np.minimum(clear, clip)"),
        ("1.35 * span - 2.1", "span_weight * span - clear_weight"),
        ("range(5)", "range(side_cap)"),
    ])
    init = function(method.initialize, [
        ("p = bridge(", "p = None if no_bridge else bridge(")
    ], persistence=mask, coverage=cov, bridge=bridge)
    fit = function(method.fast_fit, [
        (" / 2.8", " / spacing"),
        ("[2.6 if brush", "[(fixed or 2.6) if brush"),
        ("int(brush), 7", "int(brush), steps"),
    ], engine=lib)
    rank = function(method.turns, [
        ("p = np.vstack", "p = q if no_direction else np.vstack")
    ])
    order = function(method.orders, [
        ("d <= 5.2", "d <= proximity"),
        ("if anchor else", "if anchor and not no_direction else"),
        ("if score < best:", "if not no_reversal and score < best:"),
    ], turns=rank)
    reconstruct = function(method.reconstruct, orders=order, fast_fit=fit)
    insertions = C.c_int.in_dll(lib, "insertion_cap")
    direction = C.c_int.in_dll(lib, "drop_direction")
    width = C.c_int.in_dll(lib, "freeze_width")
    center = C.c_double.in_dll(lib, "prior_center")

    def configure(*, single=False, no_filter=False, no_restore=False, no_bridge=False,
                  no_direction=False, no_reversal=False, fixed=None, lbfgs=False,
                  search=4, threshold=4, area=6, cap=6, side_cap=5, clip=2.5, span=1.35,
                  clear=2.1, spacing=2.8, proximity=5.2, prior=2.6, steps=7):
        assert 0 <= cap <= 9
        insertions.value, direction.value = cap, int(no_direction)
        width.value, center.value = int(fixed is not None), prior
        mask.__globals__.update(single=single, no_filter=no_filter, no_restore=no_restore,
                                threshold=threshold, search=search, area=area)
        init.__globals__.update(no_bridge=no_bridge)
        bridge.__globals__.update(clip=clip, span_weight=span, clear_weight=clear, side_cap=side_cap)
        rank.__globals__.update(no_direction=no_direction)
        order.__globals__.update(proximity=proximity, no_reversal=no_reversal,
                                 no_direction=no_direction)
        fit.__globals__.update(fixed=fixed, spacing=spacing, steps=steps)
        reconstruct.__globals__.update(fast_fit=method.fit if lbfgs else fit)

    def predict(obs):
        b, a, p, disconnected = init(*obs)
        return reconstruct(p, b, a, *obs[2:])[0], disconnected

    return configure, predict


def selected():
    return {w: set(np.random.default_rng([839522, w]).choice(
        sorted(paired_indices(w)), size=4, replace=False)) for w in prepare()[12:]}


def frozen(selection):
    with (ROOT / "stress/results/raw.csv").open() as fp:
        return {(int(r["writer"]), int(r["index"]), r["condition"]): float(r["proposed"])
                for r in csv.DictReader(fp)
                if int(r["index"]) in selection.get(int(r["writer"]), ())}


def run(folder, selection):
    config, predict = instrument(folder)
    original = frozen(selection)
    total = len(original)
    rows = []
    start = perf_counter()
    for w, j, strokes, paired in jobs():
        if j not in selection.get(w, ()):
            continue
        assert paired
        for c, obs, target, _ in observations(w, j, strokes, True):
            truth = uniform(target, 101)

            def score(p):
                return np.linalg.norm(uniform(p, 101) - truth, axis=1).mean()

            row = dict(writer=w, index=j, condition=c)
            ref = method.predict(*obs)
            # Alternate timing order. Both solvers redo the entire initialization.
            timed = ("full", "lbfgs")
            for name in timed[::(-1 if len(rows) % 2 else 1)]:
                config(**CASES.get(name, {}))
                t = perf_counter()
                path, disconnected = predict(obs)
                row[name + "_ms"] = (perf_counter() - t) * 1000.
                row[name] = score(path)
                if name == "full":
                    assert np.array_equal(path, ref), (w, j, c)
                    assert abs(row[name] - original.pop((w, j, c))) < 1e-8
            for name, params in CASES.items():
                if name == "lbfgs":
                    continue
                if not disconnected and params.keys() & {"no_bridge", "clip", "span", "clear"}:
                    row[name] = row["full"]
                    continue
                config(**params)
                row[name] = score(predict(obs)[0])
            rows.append(row)
        if len(rows) % 140 == 0:
            print(len(rows), "of", total, round(perf_counter() - start, 1), "s", flush=True)
        if not original:
            break
    assert not original
    return rows


def write(path, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def effects(rows):
    original = frozen(selected())
    assert len(rows) == len(original) == 1820
    for r in rows:
        assert abs(float(r["full"]) - original.pop(
            (int(r["writer"]), int(r["index"]), r["condition"]))) < 1e-8
    out = []
    weights = np.random.default_rng(839523).multinomial(65, [1/65]*65, size=4000) / 65.
    for c in CONDITIONS:
        pairs = sorted((r for r in rows if r["condition"] == c),
                       key=lambda r: (int(r["writer"]), int(r["index"])))
        assert len(pairs) == 260
        for k in range(0, 260, 4):
            assert len({r["writer"] for r in pairs[k:k+4]}) == 1
        for name in ("full", *CASES):
            v = np.array([float(r[name]) for r in pairs])
            assert np.isfinite(v).all()
            if name == "full":
                full = v
            diff = v - full
            lo, hi = np.quantile(weights @ diff.reshape(65, 4).mean(axis=1), [.025, .975])
            msec = "" if name not in ("full", "lbfgs") else float(np.median(
                [float(r[name+"_ms"]) for r in pairs]))
            out.append(dict(condition=c, variant=name, n=len(v), mean_px=v.mean(),
                            median_px=np.median(v), p90_px=np.quantile(v, .9),
                            n_gt5=int((v > 5).sum()), delta_px=diff.mean(),
                            ci_low_px=lo, ci_high_px=hi, n_changed=int((abs(diff) > 1e-8).sum()),
                            n_worse=int((diff > 1e-8).sum()), n_better=int((diff < -1e-8).sum()),
                            median_ms=msec))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify()
    if args.check:
        with RAW.open() as fp, SUMMARY.open() as ff:
            rows = list(csv.DictReader(fp))
            regenerated = effects(rows)
            existing = list(csv.DictReader(ff))
            assert len(regenerated) == len(existing)
            for row, ref in zip(regenerated, existing):
                for k, v in row.items():
                    if isinstance(v, str):
                        assert ref[k] == v
                    else:
                        assert abs(float(ref[k]) - v) < 1e-8
        # Replay all 32 interventions on all views of the first selected record.
        w, j = min((int(r["writer"]), int(r["index"])) for r in rows)
        ref = {r["condition"]: r for r in rows if (int(r["writer"]), int(r["index"])) == (w, j)}
        with TemporaryDirectory() as folder:
            replay = run(folder, {w: {j}})
        assert len(replay) == len(ref) == len(CONDITIONS)
        for row in replay:
            for name in ("full", *CASES):
                assert abs(row[name] - float(ref[row["condition"]][name])) < 1e-7, name
        print("Verified default errors, all paired summaries and one replay of each intervention per condition.")
    else:
        RAW.parent.mkdir(exist_ok=True)
        with TemporaryDirectory() as folder:
            rows = run(folder, selected())
        write(RAW, rows)
        write(SUMMARY, effects(rows))


if __name__ == "__main__":
    main()
