"""Measure Duo VM activity and Metal waits from complete cold 17,847-token logs."""

import argparse
import csv
import hashlib
import io
import re
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median

from verify_duo_benchmark import check, parse_wait_gap


SWEEP = [(4160, n) for n in (96, 72, 64, 48)] + [(c, 96) for c in (3584, 3072, 2560)]


def one(data, pattern):
    values = re.findall("^" + pattern, data, re.M)
    if len(values) != 1:
        raise ValueError(f"expected one match for {pattern}")
    return values[0]


def snapshots(data, stages):
    records = {}
    for stage, fp, comp, pageins, decomps in re.findall(
            r"^\[MEM (\w+) +\] fp= *([\d.]+) MiB .*?comp= *([\d.]+) .*?"
            r"pageins=(-?\d+) decomp=(-?\d+)", data, re.M):
        if stage not in stages:
            continue
        if stage in records:
            raise ValueError(f"duplicate VM sample at {stage}")
        records[stage] = (float(fp), float(comp), int(pageins), int(decomps))
    if list(records) != stages:
        raise ValueError(f"missing or misordered VM samples, expected {stages}")
    for col in (2, 3):
        values = [row[col] for row in records.values()]
        if min(values) < 0 or sorted(values) != values:
            raise ValueError("VM counter unavailable or decreased")
    return records


def delta(records, stage, column):
    return records[stage + "_end"][column] - records[stage + "_begin"][column]


def verification_windows(data, *, wait_layers=False):
    """Align per-pass VM and timeout samples in a verified cold log."""
    bounds = snapshots(data, ["decode_begin", "decode_end"])
    body = data.split("[MEM decode_begin ", 1)[1].split("[MEM decode_end ", 1)[0]
    has_gaps = "[q4h_m4] wait gaps " in body
    previous = bounds["decode_begin"]
    tokens, elapsed, reads = 0, 0., 0.
    rows = []
    start = 0
    for line in re.finditer(r"^\[RUN1_COLD\] CYCLE (\d+) tokens=(\d+) wall=([\d.]+) .*?"
                            r"read_MB=([\d.]+) draft=([\d.]+)$", body, re.M):
        section = body[start:line.start()]
        start = line.end()
        mem = snapshots(section, ["verify_begin", "verify_end"])
        begin, end = mem["verify_begin"], mem["verify_end"]
        if int(line[1]) != len(rows) + 1 or any(
                previous[i] > begin[i] or end[i] > bounds["decode_end"][i] for i in (2, 3)):
            raise ValueError("inconsistent pass sequence or VM counter")
        before = float(one(section, r"\[q4h_m4\] timeout wait samples=\d+ before=([\d.]+) "))
        other = float(one(section, r"\[q4h_m4\] wait prefix .*?other_ms=([\d.]+)$"))
        if not 0 <= other <= before + .002 or before > float(line[3]) + .01:
            raise ValueError("inconsistent pre-GPU interval")
        rows.append(dict(pass_id=int(line[1]), tokens_before=tokens,
                         approx_start_ms=round(elapsed + float(line[5]), 2),
                         prior_read_mb=round(reads, 2), footprint_mib=begin[0],
                         decomp_before=begin[3] - bounds["decode_begin"][3],
                         decomp_during=end[3] - begin[3], before_gpu_ms=before,
                         unexplained_ms=other))
        if has_gaps:
            rows[-1].update(parse_wait_gap(one(section, r"\[q4h_m4\] wait gaps (.*)$"),
                                           one(section, r"\[q4h_m4\] wait prefix (.*)$")))
        if wait_layers:
            layer, wait = one(section, r"\[q4h_m4\] verify host .*?max_wait=L(\d+)/([\d.]+) ms$")
            if int(layer) > 40 or not 0 <= float(wait) <= float(line[3]) + .01:
                raise ValueError("inconsistent host wait")
            rows[-1].update(max_wait_layer=int(layer), max_wait_ms=float(wait),
                            pageins_during=end[2] - begin[2])
        tokens += int(line[2])
        elapsed += float(line[3])
        reads += float(line[4])
        previous = end
    if tokens != 47 or "[MEM verify_" in body[start:] or len(rows) != body.count("[RUN1_COLD] CYCLE "):
        raise ValueError("incomplete cold decode")
    return rows


def head_pages(data):
    stages = ["before_warm", "after_warm", "first_head", "end_decode"]
    lines = re.findall(r"^\[q4h_m4\] head pages (\w+) bytes=(\d+) page=(\d+) "
                       r"resident=(-?\d+)/(\d+) scan_ms=(\d+\.\d+)$", data, re.M)
    if [row[0] for row in lines] != stages:
        raise ValueError("missing or misordered head page snapshots")
    result = {}
    # The Q5_K output tensor has eight blocks of 176 bytes in each row.
    size = 248320 * 8 * 176
    for stage, length, page, resident, count, scan in lines:
        if (int(length) != size or int(page) != 16384 or not 0 <= int(resident) <= int(count)
                or not size <= int(count) * 16384 < size + 32768):
            raise ValueError("invalid or unavailable head page counts")
        if result.setdefault("head_pages", int(count)) != int(count):
            raise ValueError("inconsistent head page coverage")
        result["resident_" + stage] = int(resident)
        result["scan_" + stage + "_ms"] = float(scan)
    return result


def cycle_vm(data):
    steps, waits, route, output = one(
        data, r"\[q4h_m4\] draft sync steps=(\d+) waits=(\d+) route_ms=([\d.]+) output_ms=([\d.]+)$")
    steps, waits = int(steps), int(waits)
    draft = ["draft_begin", "draft_end"] if steps else []
    mem = snapshots(data, draft + ["verify_begin", "head_begin", "head_end", "verify_end"])
    wall, io_ms, draft_ms = map(float, one(
        data, r"\[RUN1_COLD\] CYCLE .*?wall=([\d.]+).*?io=([\d.]+).*?draft=([\d.]+)$"))
    head = float(one(data, r"\[q4h_m4\] head wait_ms=([\d.]+)$"))
    total, maximum = map(float, one(data, r"\[q4h_m4\] verify host .*?wait=\d+/([\d.]+) .*?max_wait=L\d+/([\d.]+) ms$"))
    if (not 0 < head <= maximum + .001 or maximum > total or total > wall + .006
            or steps > 5 or waits != 2 * steps or float(route) + float(output) > draft_ms + .007
            or (not steps and (float(route) or float(output)))):
        raise ValueError("inconsistent Metal head or cached draft timing")
    result = dict(cycle_ms=wall, verify_wait_ms=total, head_wait_ms=head, draft_ms=draft_ms,
                  steps=steps, draft_waits=waits, draft_route_ms=float(route), draft_output_ms=float(output),
                  verify_end_mib=mem["verify_end"][0], io_ms=io_ms)
    for stage in ("verify", "head", "draft"):
        for col, label in ((2, "pageins"), (3, "decomp")):
            result[f"{stage}_{label}"] = delta(mem, stage, col) if stage != "draft" or draft else 0
    return result


def analyze(path):
    # Check the same output, hardware paths and timer consistency as the throughput runs.
    with redirect_stdout(io.StringIO()):
        check(path, False, require_hybrid_prefill=True, shared_layers=30, shared_block=3072,
              require_nax_decode=True, require_gdn_batch=True, decode_window_slots=1,
              draft_weights="cached", shared_worker=0, require_head_order=True,
              decode_gdn_layers=6, require_verify_host=True, require_timeout_gpu=True,
              kv_tail_tiles=0, draft_prefix=32768)
    data = path.read_text().split("[RUN1_COLD] TEXT:")[0]
    if "Duo Accelerate tail profile active" not in data or any(
            flag in data for flag in ("router seed limit=", "passage rerank_only=", "warm attention tokens=",
                                      "[q4h_m4] draft index ", "[q4h_m4] discard victims ")):
        raise ValueError("unexpected profile for the cache sweep")
    start, cap = one(data, r"OS: .*?thermal=(\w+).*?moe_cache=(\d+) MiB max_ctx=32768 ")
    seed = int(one(data, r"\[q4h_hybrid_pf\] cold seed limit=(\d+)$"))
    seeded = float(one(data, r"\[q4h_hybrid_pf\] seeded ([\d.]+) MiB .*?last 40 tokens, reserve 1280 MiB"))
    if not 0 < seeded <= int(cap) + .05:
        raise ValueError("invalid initial expert occupancy")
    mem = snapshots(data, ["pf_begin_entry", "before_decode_warm", "after_decode_warm", "decode_begin", "decode_end"])
    lines = list(re.finditer(r"^\[RUN1_COLD\] CYCLE .*$", data, re.M))
    previous = data.index("[MEM decode_begin ")
    cycles = []
    for line in lines:
        cycles.append(cycle_vm(data[previous:line.end()]))
        previous = line.end()
    if len(cycles) < 2 or previous > data.index("[MEM decode_end "):
        raise ValueError("missing decode boundaries")
    pf_ms, pf_temp = one(data, r"\[RUN1_COLD\] prefill: 17847 tok in ([\d.]+) ms .*?thermal=(\w+)")
    dc_ms, dc_temp = one(data, r"\[RUN1_COLD\] DECODE .*?47 tok in ([\d.]+) ms .*?thermal=(\w+)")
    head_wall = float(one(data, r"\[RUN1_COLD\] PROFILE/CYC .*?HeadWall=([\d.]+)"))
    read_mb = float(one(data, r"\[RUN1_COLD\] WORK .*?decode_read_MB/tok=([\d.]+)"))
    raw = [int(one(data, rf"\[RUN1_COLD\] TASK {stage} .*?energy_raw=(\d+)")) for stage in ("prefill", "decode")]
    result = dict(trial=path.stem, cache_mib=int(cap), seed=seed, seeded_mib=seeded,
                  thermal=f"{start}/{pf_temp}/{dc_temp}", prefill_tps=round(17847000 / float(pf_ms), 2),
                  decode_tps=round(47000 / float(dc_ms), 2), decode_ms=float(dc_ms), cycles=len(cycles),
                  entry_pageins=mem["pf_begin_entry"][2], dense_ms=float(one(data, r"\[q4h_hybrid_pf\] warm dense=([\d.]+) ms")),
                  compressed_mib=mem["decode_begin"][1], peak_verify_end_mib=max(c["verify_end_mib"] for c in cycles),
                  decode_pageins=delta(mem, "decode", 2), decode_decomp=delta(mem, "decode", 3),
                  first_ms=cycles[0]["cycle_ms"], later_median_ms=median(c["cycle_ms"] for c in cycles[1:]),
                  head_wall_ms=round(head_wall * len(cycles), 1), read_mb_per_token=read_mb,
                  prefill_task_raw=raw[0], decode_task_raw=raw[1])
    for name in cycles[0]:
        if name not in ("cycle_ms", "verify_end_mib"):
            result[name] = round(sum(c[name] for c in cycles), 3)
    if any(result[f"verify_{key}"] + result[f"draft_{key}"] > result[f"decode_{key}"]
           for key in ("decomp", "pageins")):
        raise ValueError("cycle counters exceed full decode delta")
    result.update(head_pages(data))
    result["cpu_ms_per_token"] = float(one(data, r"\[RUN1_COLD\] WORK .*?CPU_ms/tok .*?decode=([\d.]+)"))
    result["slru_pct"] = float(one(data, r"\[RUN1_COLD\] PROFILE/CYC .*?SLRU=([\d.]+)%"))
    result["draft_hit_pct"] = float(one(data, r"\[RUN1_COLD\] MTP5 STATS .*?mtp_hit=([\d.]+)%"))
    trunk, draft = one(data, r"\[RUN1_COLD\] METAL/CYC .*?decode_misses trunk=(\d+) draft=(\d+)")
    result["trunk_misses"], result["draft_misses"] = int(trunk), int(draft)
    result["warm_pageins"] = mem["after_decode_warm"][2] - mem["before_decode_warm"][2]
    result["prefill_pageins"] = mem["decode_begin"][2] - mem["pf_begin_entry"][2]
    return result, cycles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--require-sweep", action="store_true", help="require two trials per cache and seed setting")
    parser.add_argument("--cycles", action="store_true", help="emit one row per verification cycle")
    args = parser.parse_args()
    results = []
    counts = Counter()
    hashes = set()
    for path in args.logs:
        try:
            result, cycles = analyze(path)
            if args.require_sweep:
                # Ignore launcher noise and filenames when detecting copied logs.
                body = path.read_text().split("[RUN1_COLD] TEXT:")[0].split("[MEM pf_begin_entry ")[-1]
                hashes.add(hashlib.sha256(body.encode()).digest())
        except (OSError, ValueError) as exc:
            parser.error(f"{path.name} — {exc}")
        counts[(result["cache_mib"], result["seed"])] += 1
        if args.cycles:
            results.extend(dict(trial=path.stem, cycle=i, **c) for i, c in enumerate(cycles, 1))
        else:
            results.append(result)
    if args.require_sweep and (counts != Counter(SWEEP * 2) or len(hashes) != 14
                               or len({p.stem for p in args.logs}) != 14):
        parser.error("expected two distinct launches per sweep configuration")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
