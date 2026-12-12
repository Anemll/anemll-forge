"""Create the offline kit. Include only numeric feature tables and local study files."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from capture import TRAIN, VALID, TEST
from train import load


def pack(data, out, wide=False):
    root = Path(__file__).resolve().parent
    names = TRAIN + VALID + TEST
    tables = load(data, names)
    from routes import FEATURES
    width = tables["x"][:, :, FEATURES.index("rows")].max()
    if width != (12 if wide else 6):
        raise ValueError("The maximum batch width does not match the requested notebook")
    suffix = "12" if wide else ""
    archive = f"duo_features{suffix}.zip"
    out.mkdir(exist_ok=True, parents=True)
    with ZipFile(out / archive, "w", ZIP_DEFLATED) as kit:
        for name in sorted(names):
            file = data / (name + ".npz")
            with np.load(file, allow_pickle=False) as d:
                if set(d.files) != {"features", "x", "y", "expert", "misses", "sizes", "prompt", "tokens"}:
                    raise ValueError(f"Unexpected feature fields in {file}")
            kit.write(file, file.name)
    if wide:
        # Keep the original fitted weights and phone results out of the new training inputs.
        with ZipFile(out / "Duo-Expert-Prefetch-12.zip", "w", ZIP_DEFLATED) as kit:
            kit.write(out / archive, archive)
            kit.write(root / "DuoExpertPrefetch12.ipynb", "DuoExpertPrefetch12.ipynb")
        return
    with ZipFile(out / "Duo-Expert-Prefetch.zip", "w", ZIP_DEFLATED) as kit:
        kit.write(out / archive, archive)
        for file in ("DuoExpertPrefetch.ipynb", "README.md", "predictors.json", "offline.csv", "device.csv"):
            kit.write(root / file, file)
        for file in ("capture.py", "benchmark.py", "duo013.args", "routes.py", "train.py", "export_header.py", "make_notebook.py",
                     "test_predict.py", "check_native.py", "replay.cpp", "pack_lab.py", "compare_predictors.py",
                     "read_limits.py", "calibrate_routes.py", "duo_cache.py", "replay_d2.py",
                     "predictors.json", "predictors_d2.json", "TRAINING.md", "duo_d2_replay.csv", "duo_d2_limits.csv",
                     "duo_d2_v3_colab.csv", "duo_d2_v3_replay.csv"):
            kit.write(root / file, "source/expert_prefetch/" + file)
        for file in ("q4_predict.h", "q4_predict_weights.h", "q4_predict_weights12.h", "q4_predict_weights_d2.h"):
            kit.write(root.parent / "m6_ane" / file, "source/m6_ane/" + file)
        for file in ("verify_duo_benchmark.py", "analyze_duo_vm.py", "DUO_SPLIT_VERIFY.csv",
                     "DUO_TWO_BLOCKS.csv", "DUO_PREFETCH_DEADLINES.csv", "DUO_NAX_NORM.csv",
                     "DUO_D2_TRANSFER.csv", "DUO_DRAFT_MASS.csv", "DUO_DIVERSE_CACHE.csv",
                     "DUO_WIDE_CHAIN.csv", "DUO_SEED_LOOKAHEAD.csv", "DUO_IQ_GRID.csv",
                     "DUO_READ_WINDOW.csv", "DUO_DEMAND_FENCE.csv", "DUO_HIT_PAGES.csv", "DUO_HIT_LAYERS.csv",
                     "DUO_SELECTIVE_WARM.csv", "DUO_SELECTIVE_LAYERS.csv",
                     "DUO_VERIFY_TILES.csv", "DUO_VERIFY_TILES_GPU.csv", "DUO_VERIFY_TILES_MAC.csv",
                     "DUO_VERIFY_NO_WARM.csv"):
            path = "ios_qwen4_verify/" + file
            kit.write(root.parent / path, "source/" + path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--wide", action="store_true", help="Pack the separate twelve-row notebook and data")
    a = cli.parse_args()
    pack(a.data, a.out, a.wide)
