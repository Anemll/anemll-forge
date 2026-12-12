"""Summarize measured Duo MTP11 five-pass retrieval runs across the study CSVs."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re
from statistics import median


def launches(root):
    seen = set()
    for path in sorted(root.glob("DUO_*.csv")):
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                if (r.get("mtp"), r.get("cycles"), r.get("gdn"), r.get("dense_nax"),
                        r.get("shared"), r.get("digest")) != ("11", "5", "1", "1", "gpu", "32d08002dd963729"):
                    continue
                if not r.get("observed_rows") or not r.get("before_ms"):
                    continue
                commits = list(map(int, r["committed_rows"].split()))
                widths = list(map(int, r["observed_rows"].split()))
                key = r["pf_raw"], r["decode_raw"]
                if (key in seen or len(widths) != 5 or len(commits) != 5 or sum(commits) != 47
                        or not all(1 <= c <= n <= 12 for c, n in zip(commits, widths))
                        or int(r["accepted"]) != 42
                        or abs(47000 / float(r["decode_ms"]) - float(r["decode_tps"])) > .01
                        or abs(17847000 / float(r["pf_ms"]) - float(r["pf_tps"])) > .01):
                    raise ValueError(f"Duplicate or inconsistent measurement in {path.name} trial {r['trial']}")
                seen.add(key)
                yield dict(r, source=path.name)


def read_wait_ms(r):
    # Work on the reader thread overlaps Metal preparation. Only count waits and drains.
    return float(r["exposed_ms"] if r.get("parallel") == "1" else r["trunk_ms"])


def report_best(rows):
    print("Fastest launches on the 17,847-token prompt, with both rates from each launch")
    fastest_prefill = min(rows, key=lambda row: float(row["pf_ms"]))
    fastest_decode = min(rows, key=lambda row: float(row["decode_ms"]))
    for phase, row in (("Prefill", fastest_prefill), ("Cold decode", fastest_decode)):
        print(f"  {phase} ({row['source']} trial {row['trial']})"
              f"  prefill {row['pf_tps']} tok/s  cold decode {row['decode_tps']} tok/s")
    # The first token comes from prefill. Include the cold first cycle in the remaining 47.
    r = fastest_decode
    elapsed = float(r["decode_ms"])
    budget = 47 * 1000 / 80
    print(f"  Best cold decode took {elapsed:.1f} ms for 47 tokens."
          f" The 80 tok/s budget is {budget:.1f} ms. Gap {elapsed - budget:+.1f} ms.")
    print(f"  Foreground read waits {read_wait_ms(r):.2f} ms,"
          f" Metal waits {r['metal_wait_ms']} ms (including {r['before_ms']} ms before execution),"
          f" drafting {r['draft_ms']} ms, other {r['residual_ms']} ms")
    # The later passes still include expert misses. This is not a warm chat trial.
    if r.get("first_ms"):
        first = int(r["committed_rows"].split()[0])
        rest = elapsed - float(r["first_ms"])
        print(f"  On this launch the first {first} tokens took {r['first_ms']} ms."
              f" The next {47-first} took {rest:.2f} ms"
              f" ({1000 * (47-first) / rest:.2f} tok/s).")


def report(name, runs):
    pf = [float(r["pf_tps"]) for r in runs]
    dc = [float(r["decode_tps"]) for r in runs]
    print(f"{name} ({len(runs)} launches)")
    for phase, tps, goal in (("prefill", pf, 700), ("cold decode", dc, 80)):
        print(f"  {phase} {min(tps):.2f} to {max(tps):.2f}, median {median(tps):.2f} tok/s,"
              f" {sum(v >= goal for v in tps)} at or above {goal}")
    def remaining_ms(r):
        return float(r["decode_ms"]) - read_wait_ms(r) - float(r["before_ms"])
    best = min(runs, key=remaining_ms)
    print(f"  Smallest remainder after subtracting read waits and sampled pre-GPU waits"
          f" {remaining_ms(best):.2f} ms ({best['source']} trial {best['trial']})")


def report_waits(rows):
    """Group by observed wait, which is itself part of decode time."""
    print("Medians by sampled wait before GPU execution")
    for low, high, label in ((0, 50, "under 50"), (50, 500, "50 to <500"), (500, float("inf"), "500+")):
        group = [r for r in rows if low <= float(r["before_ms"]) < high]
        if not group:
            continue
        speed, misses, decompressions, head = (
            median(float(r[key]) for r in group)
            for key in ("decode_tps", "misses", "decompressions", "head_ms")
        )
        print(f"  {label} ms ({len(group)} launches)  cold {speed:.2f} tok/s,"
              f" {misses:,.1f} trunk misses, {decompressions:,.1f} decompressions, {head:.1f} ms head")


def report_wait_layers(rows, directory):
    """Match local logs to study rows. The longest host wait can include earlier GPU work."""
    from analyze_duo_vm import verification_windows

    expected = {(r["pf_raw"], r["decode_raw"]): r for r in rows}
    found = set()
    passes, earlier = [], []
    for path in sorted(directory.glob("*.log")):
        with path.open(errors="replace") as stream:
            key = tuple(match[1] for line in stream
                        if (match := re.search(r"energy_raw=(\d+)", line)))
        if key not in expected:
            continue
        log = path.read_text(errors="replace")
        windows = verification_windows(log, wait_layers=True)
        if (key in found or len(windows) != 5 or "token_hash=" + expected[key]["digest"] not in log
                or abs(sum(w["before_gpu_ms"] for w in windows) - float(expected[key]["before_ms"])) > .02):
            raise ValueError(f"Duplicate or inconsistent wait log {path.name}")
        passes.extend(windows)
        if "hit_pages" not in expected[key]:
            earlier.extend(windows)
        found.add(key)
    if not found:
        raise ValueError("No matching five-pass logs")
    print(f"Longest host wait by pass for {len(found)} of {len(rows)} launches")
    large = [w for w in earlier if w["unexplained_ms"] > 50]
    if large:
        print(f"  Before the hit pages study ({len(earlier) // 5} launches),"
              f" {sum(w['max_wait_layer'] <= 17 for w in large)} of {len(large)} passes"
              " above 50 ms had their longest host wait at L0–17")
    detailed = [w for w in passes if "before_prior_ms" in w]
    if detailed:
        print(f"  {len(detailed)} passes with extra timing."
              f" Before first prior GPU interval {sum(w['before_prior_ms'] for w in detailed):.3f} ms,"
              f" between intervals {sum(w['between_ms'] for w in detailed):.3f} ms,"
              f" remaining {sum(w['remaining_ms'] for w in detailed):.3f} ms")
    for i in range(1, 6):
        for large in (False, True):
            group = [w for w in passes if w["pass_id"] == i and (w["unexplained_ms"] > 50) == large]
            if not group:
                continue
            counts = Counter(w["max_wait_layer"] for w in group)
            top = ", ".join(f"L{layer} ({n})" for layer, n in counts.most_common(3))
            print(f"  Pass {i}, unexplained {'>' if large else '<='}50 ms, n={len(group)}"
                  f"  median page-ins {median(w['pageins_during'] for w in group):g},"
                  f" decompressions {median(w['decomp_during'] for w in group):g},"
                  f" longest wait {median(w['max_wait_ms'] for w in group):.2f} ms  {top}")


def report_hit_pages(rows, path):
    """Compare observed timing with the work of warming a subset of hit slots."""
    study = {r["trial"]: r for r in rows if r["source"] == "DUO_HIT_PAGES.csv"}
    if not study:
        return
    with path.open(newline="") as stream:
        layers = list(csv.DictReader(stream))
    print("Hit pages by pass and layer on the two observation runs")
    for trial, row in study.items():
        sample = [x for x in layers if x["trial"] == trial]
        if row["hit_pages"] == "0" and not sample:
            continue
        if (len(sample) != int(row["split"]) or any(x["mode"] != row["hit_pages"] for x in sample)
                or len({(x["pass"], x["layer"]) for x in sample}) != len(sample)
                or sum(int(x["cold"]) for x in sample) != int(row["hit_cold"])
                or abs(sum(float(x["inside"]) for x in sample) - float(row["gap_inside"])) > .001):
            raise ValueError(f"Inconsistent hit page records in trial {trial}")
        if row["hit_pages"] not in ("1", "3"):
            continue
        subset = [x for x in sample if int(x["pass"]) >= 3 and int(x["layer"]) <= 17]
        inside = sum(float(x["inside"]) for x in subset)
        cold = sum(int(x["cold"]) for x in subset)
        print(f"  Trial {trial}, L0–17 in passes 3–5, {cold}/{row['hit_cold']} flagged hits,"
              f" {inside:.3f}/{row['gap_inside']} ms inside prior kernel interval")


def report_selective_warm(rows, path):
    """Include all timed tokens. Separate the installation launch from both test orders."""
    study = [r for r in rows if r["source"] == "DUO_SELECTIVE_WARM.csv"]
    if not study:
        return
    with path.open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    by_id = {r["trial"]: r for r in study}
    if len(by_id) != len(study) or any(x["trial"] not in by_id for x in samples):
        raise ValueError("unknown or duplicate selective warming trial")
    for trial, r in by_id.items():
        group = [x for x in samples if x["trial"] == trial]
        if r["hit_pages"] == "0" and not group and not float(r["join_hit_ms"]):
            continue
        if (r["hit_pages"] not in ("5", "6") or len(group) != int(r["split"])
                or len({(x["pass"], x["layer"]) for x in group}) != len(group)
                or any(x["mode"] != r["hit_pages"] for x in group)
                or sum(int(x["touched"]) for x in group) != int(r["hit_touched"])
                or abs(sum(int(x["join_ns"]) for x in group) / 1e6 - float(r["join_hit_ms"])) > .003):
            raise ValueError(f"Inconsistent selective warming trial {trial}")
    print("Selective warming excluding the installation launch")
    for mode, label in (("0", "control"), ("5", "fixed"), ("6", "adaptive")):
        group = [r for r in study if r["hit_pages"] == mode and r["first_install"] == "0"]
        if not group:
            continue
        def average(key):
            return sum(float(r[key]) for r in group) / len(group)
        print(f"  {label} ({len(group)} launches)  {17847000 / average('pf_ms'):.2f} prefill,"
              f" {47000 / average('decode_ms'):.2f} cold tok/s,"
              f" CPU {average('cpu_ms_tok'):.2f} ms/tok, raw decode {average('decode_raw'):.0f},"
              f" prior wait {average('before_prior_ms'):.2f} ms, worker join {average('join_hit_ms'):.2f} ms")


def report_tile_runs(rows):
    """Pool timed tokens and wall times separately for each page-warming policy."""
    for source, mode in (("DUO_VERIFY_TILES.csv", "5"), ("DUO_VERIFY_NO_WARM.csv", "0")):
        trials = [r for r in rows if r["source"] == source]
        if not trials:
            continue
        if ([r["trial"] for r in trials] != list("12345")
                or [r["first_install"] for r in trials] != list("10000")
                or [r["verify_cols"] for r in trials] != ["16", "64", "16", "16", "64"]
                or any(r["hit_pages"] != mode or r["observed_rows"] != "12 12 11 7 8"
                       or r["chain"] != "1" or r["parallel"] != "1" for r in trials)):
            raise ValueError(f"Inconsistent verification tile controls in {source}")
        print(f"Full retrieval, hit pages mode {mode}, first install excluded")
        for cols in ("64", "16"):
            pair = [r for r in trials[1:] if r["verify_cols"] == cols]
            pf, dc, before, demand = (sum(float(r[k]) for r in pair) / len(pair)
                                      for k in ("pf_ms", "decode_ms", "before_ms", "exposed_ms"))
            print(f"  {cols} columns  pooled prefill {17847000/pf:.2f} tok/s  cold {47000/dc:.2f} tok/s"
                  f"  mean demand wait {demand:.2f} ms  before GPU {before:.2f} ms")


def tile_pairs(text):
    """Read one signed diagnostic launch. Keep warmups separate from the timed pairs."""
    log = text.split("[RUN1_COLD] TEXT:")[0]
    lines = [line for line in log.splitlines() if line.startswith("[verify_tiles]")]
    if len(lines) != 29 or lines[-1] != "[verify_tiles] PASS pairs=28 projections=13944 narrow=6972":
        raise ValueError("incomplete or duplicate verification tile diagnostic")
    samples = []
    for index, line in enumerate(lines[:-1]):
        match = re.fullmatch(
            r"\[verify_tiles\] t=(\d+) trial=(\d+) first=(\d+) floats=(\d+)"
            r" dense64=(\d+\.\d+) dense16=(\d+\.\d+) head64=(\d+\.\d+) head16=(\d+\.\d+)", line)
        if not match:
            raise ValueError(f"invalid tile record {index}")
        t, trial, first, count = map(int, match.groups()[:4])
        times = list(map(float, match.groups()[4:]))
        start = samples[0]["first_cols"] if samples else first
        if ((t, trial) != (12 - index // 7, index % 7) or start not in (16, 64)
                or first != (80 - start if trial % 2 else start)
                or min(times) <= 0 or count % t or count // t <= 248320
                or (samples and count // t != samples[0]["floats"] // 12)):
            raise ValueError(f"inconsistent tile record {index}")
        samples.append(dict(start_cols=start, rows=t, trial=trial, first_cols=first, floats=count,
                            dense64_ms=times[0], dense16_ms=times[1], head64_ms=times[2], head16_ms=times[3]))
    return samples


def report_tiles(samples):
    print("Isolated Duo GPU medians in ms, excluding trial zero")
    orders = {int(s["start_cols"]) for s in samples}
    if not orders or not orders <= {16, 64} or len(samples) != len(orders) * 28:
        raise ValueError("incomplete or duplicate tile runs")
    for t in range(9, 13):
        batch = [s for s in samples if int(s["rows"]) == t and int(s["trial"]) > 0]
        if (len(batch) != 6 * len(orders) or
                {(int(s["start_cols"]), int(s["trial"])) for s in batch} !=
                {(start, i) for start in orders for i in range(1, 7)}):
            raise ValueError(f"expected six timing pairs per starting order for {t} rows")
        def times(cols):
            return [(float(s[f"dense{cols}_ms"]), float(s[f"head{cols}_ms"])) for s in batch]
        original, narrow = times(64), times(16)
        wins = sum(sum(b) < sum(a) for a, b in zip(original, narrow))
        line = f"  {t} rows  {wins}/{len(batch)} faster with 16 columns"
        for label, measure in (("dense", lambda x: x[0]), ("head", lambda x: x[1]), ("sum", sum)):
            a, b = [median(map(measure, group)) for group in (original, narrow)]
            line += f"  {label} {a:.3f} → {b:.3f} ({100*(b/a-1):+.1f}%)"
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-layers", type=Path, metavar="LOG_DIR",
                        help="also group local study logs by verification pass and layer")
    parser.add_argument("--tile-log", type=Path, action="append",
                        help="check a separate on-device projection diagnostic, repeat for reversed order")
    args = parser.parse_args()
    rows = list(launches(Path(__file__).resolve().parent))
    report("All", rows)
    report("Fair throughout", [r for r in rows if r["thermal"] == "fair/fair/fair"])
    report("160 slots, original reader and separate submissions", [r for r in rows
           if r["source"] in ("DUO_DIVERSE_CACHE.csv", "DUO_DIVERSE_READS.csv", "DUO_WIDE_CHAIN.csv")
           and r["diverse_slots"] == "160" and r["seed_limit"] == "96" and r["cap"] == "3"
           and r["parallel"] == r["vacant"] == r["chain"] == "0" and r["drop_pct"] == "25"
           and r["model"] == "wide" and r["distance"] == "1"])
    report_waits(rows)
    report_best(rows)
    report_hit_pages(rows, Path(__file__).with_name("DUO_HIT_LAYERS.csv"))
    report_selective_warm(rows, Path(__file__).with_name("DUO_SELECTIVE_LAYERS.csv"))
    report_tile_runs(rows)
    if args.tile_log:
        report_tiles([sample for path in args.tile_log for sample in tile_pairs(path.read_text())])
    elif (study := Path(__file__).with_name("DUO_VERIFY_TILES_GPU.csv")).exists():
        with study.open(newline="") as stream:
            report_tiles(list(csv.DictReader(stream)))
    if args.wait_layers:
        report_wait_layers(rows, args.wait_layers)
