"""Compare frozen A100 scorers on actual two-layer Duo forecasts at cap eight."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from routes import convert, FEATURES, EXTENDED, POOL
from train import choose, score, metrics
from read_limits import summarize


def aligned_networks(raw):
    """Use canonical names and the exported cap-eight cutoffs, never the legacy aliases."""
    stage = raw.get("scorer_version")
    if (stage not in ("v3_aligned_ctrl18", "v3_aligned_full54") or raw.get("distance") != 2
            or raw.get("cache_version") != "duo_cache_v1_top16_passage48"):
        raise ValueError("Expected an aligned D2 study export")
    shapes = {"17x16": (17, 16, 1), "25x16": (25, 16, 1), "25x32x16": (25, 32, 16, 1)}
    expected = {"aligned18_" + name: shape for name, shape in shapes.items()}
    if stage == "v3_aligned_full54":
        expected["aligned54_eqrows_17x16"] = shapes["17x16"]
        expected.update({"aligned54_all_" + name: shape for name, shape in shapes.items()})
    if set(raw.get("models", {})) != set(expected):
        raise ValueError("Incomplete or unexpected aligned model set")
    for name, widths in expected.items():
        model = raw["models"][name]
        if (model["seed"] != 42 or model["n_feat"] != widths[0]
                or model["features"] != EXTENDED[:widths[0]] or model["hidden"] != list(widths[1:-1])
                or [np.shape(w) for w in model["weights"]] != list(zip(widths, widths[1:]))
                or [np.shape(b) for b in model["bias"]] != [(n,) for n in widths[1:]]
                or not all(np.isfinite(a).all() for a in model["weights"] + model["bias"])):
            raise ValueError(f"Invalid aligned model {name}")
        wide = model["cutoffs"]["cap8_wide_P80"]
        strict = model["cutoffs"]["cap8_strict_P87"]
        if not 0 < wide <= strict < 1:
            raise ValueError(f"Invalid aligned cutoffs for {name}")
        yield name, model, {"wide": wide, "strict": strict}


def networks(extra=None):
    root = Path(__file__).parent
    old = json.loads((root / "predictors.json").read_text())
    new = json.loads((root / "predictors_d2.json").read_text())
    if new["distance"] != 2 or new["limit"] != 8 or new["models"]["history"]["features"] != FEATURES:
        raise ValueError("Expected the 17-feature cap-eight D2 model")
    # Original D1 wide threshold, and two recalibrations from the A100 validation set.
    yield "reuse", old["models"]["history"], {"wide": .55, "recal": .60, "strict": .74}
    cut = new["thresholds"]["history"]
    yield "d2_17", new["models"]["history"], {"wide": cut["tuned"], "strict": cut["budget"]}
    if extra is not None:
        raw = json.loads(extra.read_text())
        if "scorer_version" in raw or "models" in raw:
            yield from aligned_networks(raw)
            return
        for name, widths, wide, strict in (("mlp25", (25, 16, 1), .51, .63),
                                           ("mlp32x16_25", (25, 32, 16, 1), .51, None)):
            key = "d2_all18_" + name
            if key not in raw:
                continue
            model = raw[key]
            if (model["n_feat"] != 25 or [np.shape(w) for w in model["weights"]] != list(zip(widths, widths[1:]))
                    or [np.shape(b) for b in model["bias"]] != [(n,) for n in widths[1:]]
                    or not all(np.isfinite(a).all() for a in model["weights"] + model["bias"])):
                raise ValueError("Invalid extended scorer")
            wide = model.get("thr_cap8_P80", wide)
            strict = model.get("thr_cap8_P87", strict)
            cutoffs = {"wide": wide}
            if strict is not None:
                cutoffs["strict"] = strict
            yield name, dict(model, features=EXTENDED), cutoffs


def compare(data, models):
    counts = None
    for name, model, thresholds in models:
        if data["features"].tolist()[:len(model["features"])] != model["features"]:
            raise ValueError("Wrong feature order")
        prob = score(data["x"], model)
        if not np.isfinite(prob).all():
            raise ValueError("Nonfinite predictions")
        for mode, cutoff in thresholds.items():
            mask = choose(prob, data["sizes"], cutoff, limit=8)
            if name == "reuse" and mode == "wide":
                counts = mask.sum(1)
            yield dict(model=name, mode=mode, threshold=round(cutoff, 4), **metrics(data, mask, distance=2))
        if name != "reuse":
            if counts is None:
                raise ValueError("Missing control")
            matched = choose(prob, data["sizes"], 0, limit=8, counts=counts)
            yield dict(model=name, mode="matched", threshold="", **metrics(data, matched, distance=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("traces", nargs="+", type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--extra", type=Path, help="Raw A100 legacy or aligned V3 D2 study JSON")
    group.add_argument("--limits", action="store_true",
                       help="Partition misses by pass for the original scorer at cap eight")
    cli.add_argument("--pool", type=int, choices=(POOL, 16, 24, 32, 48, 64), default=POOL,
                     help="With --limits, widen the shortlist at fixed reads per forecast")
    args = cli.parse_args()
    if args.pool != POOL and not args.limits:
        cli.error("--pool requires --limits")
    if args.limits:
        baseline = json.loads(Path(__file__).with_name("predictors.json").read_text())
    else:
        models = list(networks(args.extra))
    writer = None
    for path in args.traces:
        data = convert(path, distance=2, extended=args.extra is not None, pool=args.pool)
        rows = (summarize(data, baseline, "tuned", 8, by_pass=True, match=args.pool != POOL, distance=2)
                if args.limits else compare(data, models))
        for row in rows:
            record = dict(prompt=path.stem, rows=data["tokens"], forecasts=len(data["x"]), **row)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=record, lineterminator="\n")
                writer.writeheader()
            writer.writerow(record)
