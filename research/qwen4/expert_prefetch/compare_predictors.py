"""Replay the phone scorer and a returned training export on identical batches."""
import argparse
import csv
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from capture import TRAIN, VALID, TEST
from routes import FEATURES, POOL
from train import choose, load, metrics, score


def read_model(path):
    if path.suffix == ".zip":
        # Read only data, never compile or import a returned header.
        with zipfile.ZipFile(path) as stream:
            if (stream.namelist().count("predictors.json") != 1
                    or stream.getinfo("predictors.json").file_size > 1_000_000):
                raise ValueError("Expected one small predictors.json")
            payload = json.loads(stream.read("predictors.json"))
    else:
        payload = json.loads(path.read_text())
    network = payload["models"]["history"]
    if (payload["train"] != TRAIN or payload["validation"] != VALID or payload["shortlist"] != POOL
            or network["features"] != FEATURES or network["kind"] != "history"
            or [np.shape(w) for w in network["weights"]] != [(len(FEATURES), 16), (16, 1)]
            or [np.shape(b) for b in network["bias"]] != [(16,), (1,)]
            or not all(np.isfinite(a).all() for a in network["weights"] + network["bias"])):
        raise ValueError("Training split or feature schema mismatch")
    return payload


def compare(data, baseline, candidate, cap=8):
    """Keep both the total read count and per-batch allocation fixed for the ranking control."""
    if not 1 <= cap <= 8:
        raise ValueError("Expected one to eight reads per layer")
    scored = [(name, model, score(data["x"], model["models"]["history"]))
              for name, model in (("baseline", baseline), ("candidate", candidate))]
    for policy in ("budget", "tuned"):
        for name, model, scores in scored:
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite predictions")
            threshold = model["thresholds"]["history"][policy]
            if not 0 < threshold < 1:
                raise ValueError("Invalid probability cutoff")
            mask = choose(scores, data["sizes"], threshold, limit=cap)
            yield dict(policy=policy, scorer=name, cutoff=threshold, **metrics(data, mask))
            if name == "baseline":
                counts = mask.sum(1)
            else:
                matched = choose(scores, data["sizes"], 0, limit=cap, counts=counts)
                yield dict(policy=policy, scorer="candidate_matched", cutoff="", **metrics(data, matched))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path, help="Directory of tables produced by the notebook")
    cli.add_argument("candidate", type=Path, help="Returned predictors.json or notebook result ZIP")
    cli.add_argument("--baseline", type=Path, default=Path(__file__).with_name("predictors.json"))
    cli.add_argument("--read-cap", type=int, choices=range(1, 9), default=8)
    cli.add_argument("--test", action="store_true", help="Use the held-out prompt after freezing the models")
    args = cli.parse_args()
    split = "test" if args.test else "validation"
    data = load(args.data, TEST if args.test else VALID)
    rows = list(compare(data, read_model(args.baseline), read_model(args.candidate), args.read_cap))
    writer = csv.DictWriter(sys.stdout, fieldnames=["split", "cap", *rows[0]], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(dict(split=split, cap=args.read_cap, **row))
