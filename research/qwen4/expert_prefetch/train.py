"""Fit small read predictors. No activations, token IDs or model weights are uploaded."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from capture import TRAIN, VALID, TEST
from routes import BASE, FEATURES, POOL

MODELS = ("margin", "linear", "mlp", "history")
RAW_MARGIN = .3125


def load(data, names):
    fields = ("x", "y", "misses", "sizes")
    result = {k: [] for k in fields}
    for name in names:
        with np.load(data / (name + ".npz"), allow_pickle=False) as d:
            if (d["features"].tolist() != FEATURES or str(d["prompt"]) != name
                    or d["x"].shape != (len(d["misses"]) * 39, POOL, len(FEATURES))
                    or d["y"].shape != d["x"].shape[:2] or not np.isfinite(d["x"]).all()
                    or d["misses"].shape != d["sizes"].shape or d["misses"].shape[1] != 40
                    or np.any(d["y"].sum(1) > d["misses"][:, 1:].ravel())):
                raise ValueError(f"invalid features in {name}")
            for k in fields:
                result[k].append(d[k])
    return {k: np.concatenate(v) for k, v in result.items()}


def fit(d, kind, seed=42):
    n = BASE if kind == "mlp" else len(FEATURES)
    x = d["x"][:, :, :n].reshape(-1, n)
    scaler = StandardScaler().fit(x)
    model = (LogisticRegression(max_iter=300) if kind == "linear" else
             MLPClassifier(hidden_layer_sizes=(16,), activation="relu", batch_size=512,
                           max_iter=160, learning_rate_init=.003, tol=1e-4, random_state=seed))
    model.fit(scaler.transform(x), d["y"].ravel())
    w, b = ([model.coef_.T], [model.intercept_]) if kind == "linear" else (model.coefs_, model.intercepts_)
    # Fold standardization into the first affine map for deployment.
    w[0] = w[0] / scaler.scale_[:, None]
    b[0] = b[0] - scaler.mean_ @ w[0]
    return {"kind": kind, "features": FEATURES[:n],
            "weights": [a.astype("f").tolist() for a in w],
            "bias": [a.astype("f").tolist() for a in b]}


def score(x, model):
    if model is None:
        return x[:, :, 0]
    a = x[:, :, :len(model["features"])]
    for i, (w, b) in enumerate(zip(model["weights"], model["bias"])):
        if i:
            a = np.maximum(a, 0)
        a = a @ np.asarray(w, "f") + np.asarray(b, "f")
    return 1 / (1 + np.exp(-np.clip(a[:, :, 0], -50, 50)))


def choose(scores, sizes, threshold, limit=3, counts=None, budget=None):
    """Rank only eligible cold candidates. Budget is bytes per layer, never a latency claim."""
    order = np.argsort(-scores, axis=1, kind="stable")[:, :limit]
    k = np.arange(limit)
    selected = (np.take_along_axis(scores, order, axis=1) >= threshold if counts is None
                else k < counts[:, None])
    if budget is not None:
        selected &= (k + 1) * sizes[:, 1:].reshape(-1, 1) <= budget
    mask = np.zeros(scores.shape, bool)
    np.put_along_axis(mask, order, selected, axis=1)
    return mask


def metrics(d, mask, *, distance=1):
    cold = d["misses"]
    size = d["sizes"]
    hit = mask & d["y"]
    useful = int(hit.sum())
    reads = int(mask.sum())
    count = int(cold.sum())
    if distance not in (1, 2) or mask.shape[0] != cold[:, distance:].size:
        raise ValueError("Forecast count disagrees with distance")
    traffic = size[:, distance:].reshape(-1, 1)
    used = int((hit * traffic).sum())
    waste = int(((mask & ~d["y"]) * traffic).sum())
    reachable = cold[:, distance:].ravel()
    full = (reachable == hit.sum(1)) & (reachable > 0)
    return dict(reads=reads, useful=useful, misses=count, precision=round(useful / max(1, reads), 5),
                recall=round(useful / max(1, count), 5), useful_MB=round(used / 1e6, 3),
                waste_MB=round(waste / 1e6, 3), byte_recall=round(used / max(1, (cold*size).sum()), 5),
                full_batches=int(full.sum()), missing_batches=int((cold > 0).sum()))


def tune(d, scores, kind, limit=3):
    # Common minimum precision; compare with tuning the untrained cutoff, too.
    grid = np.arange(0, 1.01, .01) if kind != "margin" else np.arange(-.25, 1.01, 1/64)
    control = metrics(d, choose(d["x"][:, :, 0], d["sizes"], RAW_MARGIN, limit=limit))
    trials, bounded = [], []
    for threshold in grid:
        m = metrics(d, choose(scores, d["sizes"], threshold, limit=limit))
        if m["precision"] >= .80 and m["reads"] >= 100:
            trials.append((m["useful_MB"], -m["waste_MB"], float(threshold)))
            if m["reads"] <= control["reads"] and m["waste_MB"] <= control["waste_MB"]:
                bounded.append(trials[-1])
    if not trials or not bounded:
        raise ValueError(f"no feasible validation threshold for {kind}")
    return {"tuned": max(trials)[2], "budget": max(bounded)[2]}


def run(data, dest, include_test=False, limit=3):
    if not 1 <= limit <= 8:
        raise ValueError("Expected one to eight speculative reads per layer")
    dest.mkdir(parents=True, exist_ok=True)
    train, valid = load(data, TRAIN), load(data, VALID)
    models = {name: (None if name == "margin" else fit(train, name)) for name in MODELS}
    thresholds = {k: tune(valid, score(valid["x"], v), k, limit) for k, v in models.items()}
    payload = dict(models=models, thresholds=thresholds, train=TRAIN, validation=VALID,
                   shortlist=POOL, limit=limit, precision_floor=.8)
    (dest / "predictors.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("Validation cutoffs", thresholds)
    rows = []
    groups = {"validation": valid}
    if include_test:
        groups["test"] = load(data, TEST)
    for label, d in groups.items():
        original = choose(score(d["x"], None), d["sizes"], RAW_MARGIN, limit=limit)
        def add(kind, policy, mask):
            m = metrics(d, mask)
            rows.append(dict(split=label, model=kind, policy=policy, **m))
            print(f"{label:10} {kind:8} {policy:9} {m['useful']:4}/{m['reads']:4}  "
                  f"P {m['precision']:.1%} R {m['recall']:.1%} waste {m['waste_MB']:.1f} MB")
        add("margin", "original", original)
        for k, v in models.items():
            scores = score(d["x"], v)
            if k != "margin":
                add(k, "matched", choose(scores, d["sizes"], 0, limit=limit, counts=original.sum(1)))
            for policy, threshold in thresholds[k].items():
                add(k, policy, choose(scores, d["sizes"], threshold, limit=limit))
    with (dest / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return payload, rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--test", action="store_true", help="also evaluate the separate retrieval prompt")
    cli.add_argument("--read-cap", type=int, choices=range(1, 9), default=3)
    a = cli.parse_args()
    run(a.data, a.out, a.test, a.read_cap)
