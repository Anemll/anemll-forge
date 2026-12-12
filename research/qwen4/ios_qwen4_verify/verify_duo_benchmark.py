"""Check a cold prefill18k / MTP5–11 / 48-token device log, excluding generated text."""

import argparse
import math
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


def power_impact(path):
    """Summarize one app launch in an exported Instruments Power Profiler table."""
    root = ET.parse(path)
    schema = root.findall('.//schema[@name="ProcessSubsystemPowerImpact"]')
    if len(schema) != 1:
        raise ValueError("expected one ProcessSubsystemPowerImpact table")
    columns = [c.findtext("mnemonic") for c in schema[0].findall("col")]
    fields = ("start", "duration", "process", "process-name", "cpu-instructions",
              "cpu-impact", "gpu-impact")
    if not set(fields).issubset(columns):
        raise ValueError("missing Power Profiler columns")
    ids = {n.get("id"): n for n in root.iter() if "id" in n.attrib}
    samples = {"cpu-impact": set(), "gpu-impact": set()}
    processes = set()
    for row in root.iter("row"):
        if len(row) != len(columns):
            raise ValueError("incomplete Power Profiler row")
        cells = {key: ids.get(n.get("ref"), n) for key, n in zip(columns, row)}
        if cells["process-name"].text != "AnemllForge":
            continue
        processes.add(cells["process"].get("id"))
        for key, records in samples.items():
            if cells[key].tag == "sentinel":
                continue
            start = int(cells["start"].text or "")
            duration = int(cells["duration"].text or "")
            value = float(cells[key].text or "")
            count = int(cells["cpu-instructions"].text or "") if key == "cpu-impact" else 0
            if start < 0 or duration <= 0 or not math.isfinite(value) or value < 0 or count < 0:
                raise ValueError("invalid Power Profiler sample")
            # Instruments can repeat identical samples across exported chunks.
            records.add((start, duration, value, count))
    if len(processes) != 1 or None in processes:
        raise ValueError("expected one AnemllForge process")
    parts = []
    for key, records in samples.items():
        intervals = sorted(records)
        if not intervals or any(a[0] + a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError(f"missing or overlapping {key} samples")
        seconds = sum(r[1] for r in intervals) / 1e9
        weighted = sum(r[1] * r[2] for r in intervals) / 1e9
        parts.append(f"{key} {weighted:.2f} score·s over {seconds:.2f} s")
    instructions = sum(r[3] for r in samples["cpu-impact"])
    print(f"{path.name}  {instructions / 1e9:.2f} billion CPU instructions  "
          + "  ".join(parts) + "  (sampled launch, no joules)")


def verify_read_window(records, expected, passes, used, total, ready, requested, reused):
    """One timing sample per nonempty group. Only the relaxed cutoff adds reads."""
    record = len(records) == 1 and re.fullmatch(
        r"cutoff=(40|55) samples=(\d+) selected=(\d+) trimmed=(\d+) limited=(\d+) "
        r"extra=(\d+)/(\d+) ready=(\d+) extra_bytes=(\d+) saved=(\d+) "
        r"gdn_us=(\d+\.\d+) qsa_us=(\d+\.\d+) GBps=(\d+\.\d+)", records[0])
    if not record:
        raise ValueError("missing or invalid read window")
    cutoff, samples, selected, trimmed, limited, hit, extra, on_time, size, saved = map(int, record.groups()[:10])
    gdn, qsa, rate = map(float, record.groups()[10:])
    if (expected not in (None, cutoff) or not 0 < samples <= min(passes, total)
            or not selected == total + trimmed <= samples * 8
            or not limited <= samples or not limited <= trimmed <= 7 * limited
            or not 0 <= on_time <= min(ready, hit) or hit - on_time > used - ready
            or not hit <= min(extra, used) or extra - hit > total - used
            or not hit <= saved <= min(reused, hit * 2**21)
            or not extra - hit <= size - saved <= min(requested - reused, (extra - hit) * 2**21)
            or not used - hit <= reused - saved <= (used - hit) * 2**21
            or not total - used - extra + hit <= requested - reused - size + saved <= (total - used - extra + hit) * 2**21
            or (cutoff == 55 and extra) or not 500 <= gdn <= 2500 or not 500 <= qsa <= 2500
            or not 1 <= rate <= 4.5):
        raise ValueError("inconsistent read window counters")
    return cutoff, trimmed, hit, extra, on_time, size - saved


def verify_seed_lookahead(records, expected, cycles, decode_ms):
    """Check one batch of CPU page touches per eligible layer at most."""
    match = len(records) == 1 and re.fullmatch(
        r"cap=(\d+) passes=(\d+) batches=(\d+) used=(\d+)/(\d+) ready=(\d+) bytes=(\d+) "
        r"plan_ms=(\d+\.\d+) worker_ms=(\d+\.\d+) wait_ms=(\d+\.\d+) failures=0", records[0])
    if not match:
        raise ValueError("missing or invalid seed lookahead record")
    cap, passes, batches, used, requested, ready, size = map(int, match.groups()[:7])
    plan, worker, wait = map(float, match.groups()[7:])
    if (expected not in (None, cap) or not 1 <= cap <= 24 or passes != 39 * cycles
            or not 1 <= batches <= passes or not batches <= requested <= batches * cap
            or not 0 <= ready <= used <= requested or not requested <= size <= requested * 2**21
            or not 0 < max(plan, worker, wait) <= decode_ms or worker <= 0):
        raise ValueError("inconsistent seed lookahead counters")
    return used, requested, ready, wait


def verify_demand_fence(records, prepared, elapsed, decode_ms):
    """Each early commit needs a matching worker publication on the same timeline."""
    match = len(records) == 1 and re.fullmatch(
        r"batches=(\d+) early=(\d+) lead_ms=(\d+\.\d+) signal_ms=(\d+\.\d+) completed=(\d+)", records[0])
    if not match:
        raise ValueError("missing or malformed demand fence")
    batches, early, done = map(int, (match[1], match[2], match[5]))
    lead, signal = map(float, (match[3], match[4]))
    if (not 0 < batches == prepared == done or early > batches or (not early and lead)
            or lead > elapsed + .005 or elapsed + signal > decode_ms + .005):
        raise ValueError("inconsistent demand fence")
    return early, lead, signal


def parse_wait_gap(record, prefix):
    match = re.fullmatch(r"before_prior_ms=(\d+\.\d+) between_ms=(\d+\.\d+) "
                         r"remaining_ms=(\d+\.\d+) peak=L(\d+)/(\d+\.\d+)", record)
    ref = re.fullmatch(r"prior=(\d+)/.* other_ms=(\d+\.\d+)", prefix)
    if not match or not ref:
        raise ValueError("invalid wait gaps")
    before, between, rest = map(float, match.groups()[:3])
    layer, peak = int(match[4]), float(match[5])
    valid, other = int(ref[1]), float(ref[2])
    if (layer > 40 or peak > other + .001 or abs(before + between + rest - other) > .0021
            or (not valid and before) or (valid < 2 and between)):
        raise ValueError("inconsistent wait gaps")
    return dict(before_prior_ms=before, between_ms=between, remaining_ms=rest,
                peak_gap_layer=layer, peak_gap_ms=peak)


def verify_wait_gaps(records, prefixes):
    """Check the partition of unaccounted host waits against each pass."""
    if not records or len(records) != len(prefixes):
        raise ValueError("missing wait gaps")
    rows = [parse_wait_gap(record, prefix) for record, prefix in zip(records, prefixes)]
    return [sum(row[k] for row in rows) for k in ("before_prior_ms", "between_ms", "remaining_ms")]


def verify_hit_pages(metrics, expected=None):
    """Validate each pass against its own split count and pre-execution wait."""
    if "[q4h_m4] hit " not in metrics and not expected:
        return []
    blocks = re.split(r"^\[RUN1_COLD\] CYCLE \d+ tokens=", metrics, flags=re.M)
    if len(blocks) < 2 or "[q4h_m4] hit " in blocks[-1]:
        raise ValueError("misplaced hit pages report")
    results = []
    previous_stall = False
    for completed, block in enumerate(blocks[:-1]):
        header = re.findall(r"^\[q4h_m4\] hit pages mode=([1-6]) page=16384 "
                            r"scan_ms=(\d+\.\d+) join_ms=(\d+\.\d+) failures=0$", block, re.M)
        split = re.findall(r"^\[q4h_m4\] verify chain folded=38 split=(\d+)$", block, re.M)
        rows = re.findall(r"^\[q4h_m4\] verify host rows=(\d+) ", block, re.M)
        gaps = re.findall(r"^\[q4h_m4\] wait gaps before_prior_ms=(\d+\.\d+) ", block, re.M)
        if not all(len(a) == 1 for a in (header, split, rows, gaps)):
            raise ValueError("missing or invalid hit pages report")
        mode, scan, join = map(float, header[0])
        mode = int(mode)
        if expected is None:
            expected = mode
        if expected != mode or (mode in (1, 3) and join):
            raise ValueError("inconsistent hit pages mode or worker time")
        count = int(split[0]) if int(rows[0]) >= 4 else 0
        lines = re.findall(r"^\[q4h_m4\] hit L(.*)$", block, re.M)
        if len(lines) != count or block.count("[q4h_m4] hit ") != count + 1:
            raise ValueError("wrong hit pages layer count")
        layers = []
        stalled = False
        any_probe = False
        for line in lines:
            match = re.fullmatch(
                r"(\d+) slots=(\d+) cold=(\d+) pages=(\d+) absent=(\d+) out=(\d+)(?: touched=(\d+))?"
                r" to_gpu=(-?\d+\.\d+) kernel=(-?\d+\.\d+) gap=(\d+\.\d+)/(\d+\.\d+)/(\d+\.\d+)"
                r"(?: join_ns=(\d+))?", line)
            if not match:
                raise ValueError("invalid hit pages record")
            layer, slots, cold, pages, absent, out = map(int, match.groups()[:6])
            # The first full-scan build logged only the number of absent pages.
            touched = int(match[7]) if match[7] else (absent if mode == 2 else 0)
            start, kernel, before, inside, after = map(float, match.groups()[7:12])
            join_ns = int(match[13]) if match[13] is not None else None
            # Eligibility must depend only on *earlier* measurements.
            probe = mode <= 4 or (layer < 18 and (completed >= 2 if mode == 5 else stalled or previous_stall))
            any_probe |= probe
            stalled |= inside >= 5
            if (layer >= 40 or (layers and layer <= layers[-1]["layer"])
                    or not (cold <= slots <= 8 * int(rows[0]) and pages <= 512 * slots)
                    or (pages < slots if probe else pages != 0)
                    or not (out <= absent <= pages and cold <= absent <= cold * 512)
                    or (mode >= 3 and (match[7] is None or (probe and pages != slots) or cold != absent))
                    or (mode >= 5 and join_ns is None) or (not touched and join_ns)
                    or (mode in (1, 3) and touched) or (mode == 2 and touched != absent)
                    or (mode >= 4 and not cold <= touched <= cold * 512)):
                raise ValueError("inconsistent hit pages counts")
            if ((start < 0 and start != -1) or (kernel < 0 and kernel != -1)
                    or kernel > start or (kernel >= 0 and inside > kernel + .001)
                    or (start >= 0 and before + inside + after > start + .002)):
                raise ValueError("inconsistent hit pages timing")
            layers.append(dict(layer=layer, slots=slots, cold=cold, pages=pages, absent=absent,
                               out=out, touched=touched, to_gpu=start, kernel=kernel,
                               before=before, inside=inside, after=after, join_ns=join_ns))
        previous_stall = stalled
        if (mode >= 5 or any(x["join_ns"] is not None for x in layers)):
            if (any(x["join_ns"] is None for x in layers)
                    or abs(sum(x["join_ns"] for x in layers) / 1e6 - join) > .000501
                    or (not any_probe and scan)):
                raise ValueError("inconsistent hit pages worker timing")
        if sum(x["before"] + x["inside"] + x["after"] for x in layers) > float(gaps[0]) + .002 * count + .001:
            raise ValueError("hit pages intervals exceed the earlier buffer wait")
        results.append(dict(mode=mode, scan_ms=scan, join_ms=join, layers=layers))
    return results


def verify_prepared_trunks(chains, records, batches, submits, decode_ms):
    """A single ANE layer leaves 38 GPU-to-GPU transitions per pass."""
    splits = [re.fullmatch(r"folded=38 split=(\d+)", item) for item in chains]
    match = len(records) == 1 and re.fullmatch(r"batches=(\d+) encode_ms=(\d+\.\d+)", records[0])
    if not match or not splits or not all(splits) or len(submits) != len(splits):
        raise ValueError("missing or malformed prepared trunks")
    counts = [int(item[1]) for item in splits]
    prepared, elapsed = int(match[1]), float(match[2])
    # Layer 0 ends on an ANE boundary and layer 39 precedes the output head.
    # A miss on either has a split buffer but cannot prepare the next trunk.
    if (sum(counts) != batches or any(n > 40 or int(s) != 44 + n for s, n in zip(submits, counts))
            or not max(1, sum(max(0, n - 2) for n in counts)) <= prepared <= sum(min(n, 38) for n in counts)
            or not 0 < elapsed <= decode_ms):
        raise ValueError("inconsistent prepared trunks or parallel demand batches")
    return prepared, elapsed


def verify_host_times(records, cycles, drafts, gdn, chains=(), max_rows=6):
    """Return host submission, wait and fallback ms, with fallbacks inside waits."""
    if len(records) != len(cycles) or not records:
        raise ValueError("expected one Metal host profile per verification cycle")
    if chains and len(chains) != len(cycles):
        raise ValueError("expected one Metal chain profile per verification cycle")
    totals = [0.0, 0.0, 0.0]
    verified = 0
    for index, (line, cycle) in enumerate(zip(records, cycles)):
        fields = re.fullmatch(
            r"rows=(\d+) submit=(\d+)/(\d+\.\d+) wait=(\d+)/(\d+\.\d+) "
            r"fallback=(\d+)/(\d+\.\d+) max_submit=L(\d+)/(\d+\.\d+) "
            r"max_wait=L(\d+)/(\d+\.\d+) ms", line)
        if not fields:
            raise ValueError("malformed Metal host profile")
        n, submits, waits, falls, submit_layer, wait_layer = (int(fields[i]) for i in (1, 2, 4, 6, 8, 10))
        submit, wait, fallback, max_submit, max_wait = (float(fields[i]) for i in (3, 5, 7, 9, 11))
        # One completion per trunk layer, one extra input per ANE GDN
        # layer and one for the output head. The expert buffers are async.
        if chains:
            chain = re.fullmatch(r"folded=(\d+) split=(\d+)", chains[index])
            if not chain:
                raise ValueError("malformed Metal chain profile")
            folded, split = map(int, chain.groups())
            # The six-layer mask has two GPU runs. The smaller masks have one.
            # One prefix, 40 routers, 40 expert tails and one output head,
            # plus a separate hit buffer on layers with a miss.
            if (folded != {1: 38, 3: 36, 6: 32}.get(gdn) or split > 40
                    or submits + folded != 82 + split):
                raise ValueError("inconsistent Metal chain submission counts")
        elif not 82 <= submits <= 82 + 40 + gdn:
            raise ValueError("inconsistent Metal host submission count")
        if (not int(cycle[2]) <= n <= max_rows or waits != 41 + gdn
                or max(submit_layer, wait_layer) > 40 or falls > waits or fallback > wait + .001
                or (not falls and fallback) or max_submit > submit or max_wait > wait
                or submit + wait > float(cycle[3]) + .0061):
            raise ValueError("inconsistent Metal host profile")
        verified += n
        for i, ms in enumerate((submit, wait, fallback)):
            totals[i] += ms
    if verified != len(cycles) + drafts:
        raise ValueError("Metal host row count disagrees with drafts")
    return totals


def verify_gpu_times(records, host):
    """GPU durations of completed timeout buffers can overlap the host wait."""
    if not records or len(records) != len(host):
        raise ValueError("expected one timeout GPU profile per Metal host record")
    count = total = 0
    elapsed = 0.0
    for line, host_line in zip(records, host):
        match = re.fullmatch(r"samples=(\d+)/(\d+) sum=(\d+\.\d+) max=L(-?\d+)/(\d+\.\d+) ms", line)
        if not match:
            raise ValueError("malformed timeout GPU profile")
        n, falls, layer = map(int, (match[1], match[2], match[4]))
        ms, peak = float(match[3]), float(match[5])
        if (f" fallback={falls}/" not in host_line or n > falls
                or (n == 0 and (layer != -1 or ms or peak))
                or (n > 0 and not 0 <= layer <= 40) or peak > ms
                or ms > n * (peak + .0005) + .0005):
            raise ValueError("inconsistent timeout GPU profile")
        count += n
        total += falls
        elapsed += ms
    return count, total, elapsed


def verify_wait_split(records, host, gpu):
    """Partition only time blocked in waitUntilCompleted, excluding earlier polling."""
    if not records or len(records) != len(host) or len(records) != len(gpu):
        raise ValueError("missing Metal wait split")
    totals = [0., 0., 0.]
    for line, host_line, gpu_line in zip(records, host, gpu):
        split = re.fullmatch(r"samples=(\d+) before=(\d+\.\d+) inside=(\d+\.\d+) after=(\d+\.\d+) ms", line)
        wait = re.search(r" fallback=(\d+)/(\d+\.\d+) ", host_line)
        sample = re.search(r"samples=(\d+)/\d+ sum=(\d+\.\d+) ", gpu_line)
        if not split or not wait or not sample or split[1] != wait[1] or split[1] != sample[1]:
            raise ValueError("incomplete Metal wait split")
        parts = list(map(float, split.groups()[1:]))
        if (abs(sum(parts) - float(wait[2])) > .00201 or parts[1] > float(sample[2]) + .00101
                or (int(split[1]) == 0 and any(parts))):
            raise ValueError("inconsistent Metal wait split")
        for i, value in enumerate(parts):
            totals[i] += value
    return totals


def verify_wait_prefix(records, splits):
    """Validate the union of earlier expert intervals and the current kernel interval."""
    if not records or len(records) != len(splits):
        raise ValueError("missing Metal wait prefix")
    totals = [0.] * 4
    for line, split in zip(records, splits):
        match = re.fullmatch(
            r"prior=(\d+)/(\d+) kernel=(\d+) prior_ms=(\d+\.\d+) kernel_ms=(\d+\.\d+) "
            r"both_ms=(\d+\.\d+) other_ms=(\d+\.\d+)", line)
        window = re.match(r"samples=(\d+) before=(\d+\.\d+) ", split)
        if not match or not window:
            raise ValueError("invalid Metal wait prefix")
        valid, candidates, kernels = map(int, match.groups()[:3])
        prior, kernel, both, other = map(float, match.groups()[3:])
        samples, before = int(window[1]), float(window[2])
        if (not valid <= candidates <= 2 * samples or kernels > samples or both > min(prior, kernel)
                or (not valid and prior) or (not kernels and kernel)
                or abs(prior + kernel - both + other - before) > .00251):
            raise ValueError("inconsistent Metal wait prefix")
        for i, value in enumerate((prior, kernel, both, other)):
            totals[i] += value
    return totals


def verify_draft_index(metrics, cycles, drafts, copied_accepted=0, max_drafts=5):
    """Reconstruct every speculative position, including rewinds after rejection."""
    records = re.findall(r"^\[q4h_m4\] draft index (.*)$", metrics, re.M)
    counters = re.fullmatch(r"calls=(\d+) visible=(\d+) selected=(\d+)", records[0]) if len(records) == 1 else None
    steps = re.findall(r"^\[q4h_m4\] draft sync steps=(\d+) ", metrics, re.M)
    if not counters or len(steps) != len(cycles) or not cycles:
        raise ValueError("missing draft index or per-cycle draft sync counters")
    pos, calls, visible, selected = 17847, 0, 0, 0
    required_copies = 0
    for cycle, count in zip(cycles, map(int, steps)):
        required_copies += max(0, int(cycle[2]) - 1 - count)
        if count > max_drafts or required_copies > copied_accepted:
            raise ValueError("inconsistent draft index steps")
        for k in range(count):
            length = pos + k + 1
            visible += length
            selected += 2048 + length % 4
        calls += count
        pos += int(cycle[2])
    if (required_copies != copied_accepted or calls != drafts or not calls
            or (calls, visible, selected) != tuple(map(int, counters.groups()))):
        raise ValueError("inconsistent draft index counters")
    return calls, visible, selected


def verify_followup(output, digest):
    """Count only the new answer after appending to the exact retained prefix."""
    text, stop, answer = output.partition("[FOLLOWUP] TEXT:")
    if not stop or "ERROR" in text or "ANEMLL-FORGE QWEN4-35B-A3B DONE" not in answer:
        raise ValueError("incomplete follow-up")

    def follow(pattern):
        values = re.findall(r"^\[FOLLOWUP\] " + pattern + "$", text, re.M)
        if len(values) != 1:
            raise ValueError("missing or duplicate follow-up metric")
        return values[0]

    appended = int(follow(r"retained=17894 append=(\d+)"))
    length, prefill = follow(r"prefill: (\d+) tok in ([\d.]+) ms .*")
    count, ms = follow(r"DECODE .*? (\d+) tok in ([\d.]+) ms .*")
    cycles, drafts, accepted = map(int, follow(r"MTP5 STATS .*?cycles=(\d+) drafted=(\d+) accepted=(\d+).*"))
    rate = float(follow(r"PROFILE/CYC .*?SLRU=([\d.]+)%"))
    calls = int(follow(r"ANE_VERIFY .*?arch=h19p layers=6/40 .*?calls=(\d+).*"))
    mb, result = follow(r"WORK .*?decode_read_MB/tok=([\d.]+) .*?token_hash=([0-9a-f]{16})")
    follow("PASSKEY PASS")
    committed = re.findall(r"^\[FOLLOWUP\] CYCLE (\d+) tokens=(\d+) ", text, re.M)
    if (not 0 < appended == int(length) < 192 or min(float(prefill), float(ms)) <= 0
            or not 0 < int(count) == cycles + accepted <= 47 or not 0 <= accepted <= drafts <= 5 * cycles
            or calls != 46 * cycles or not 0 <= rate <= 100 or result != digest
            or len(committed) != cycles or sum(int(n) for _, n in committed) != int(count)
            or any(int(i) != k or not 1 <= int(n) <= 6 for k, (i, n) in enumerate(committed, 1))):
        raise ValueError("unexpected follow-up hash, position or counters")
    print(f"follow-up  retained 17894  appended {appended} in {prefill} ms  "
          f"{count} decode tokens at {1000 * int(count) / float(ms):.2f} tok/s  "
          f"SLRU {rate:.1f}%  {mb} MB/tok  hash {result}")


def verify_diverse_cache(metrics, expected=None):
    """Check the fixed 4160 MiB / 12-row Duo layouts and actual cold fills."""
    layouts = {144: (4440, 4361830400), 160: (4439, 4361601024), 192: (4435, 4361895936)}
    tag = "[q4h] diverse cache "
    seed = "[q4h_hybrid_pf] diverse seed "
    if tag not in metrics and seed not in metrics and expected in (0, None):
        return 0, None
    def fields(prefix, pattern):
        lines = [s for s in metrics.splitlines() if s.startswith(prefix)]
        m = len(lines) == 1 and re.fullmatch(pattern, lines[0][len(prefix):])
        if not m:
            raise ValueError("missing or malformed diverse cache counters")
        return tuple(map(int, m.groups()))
    slots, total, size = fields(tag, r"slots=(\d+) layers=0,14,39 min=96 total=(\d+) bytes=(\d+)")
    cap, first, mid, last, regular = fields(
        seed, r"slots=(\d+) layer0=(\d+) layer14=(\d+) layer39=(\d+) regular=(\d+) overflow=0")
    limit, = fields("[q4h_hybrid_pf] cold seed ", r"limit=(\d+)")
    layout = f"ClassLRU=96..{slots}/layer ({total} total, {size / 2**20:.1f} MiB exact-slab"
    if (expected not in (None, slots) or layouts.get(slots) != (total, size) or slots != cap
            or metrics.count(layout) != 1 or not 1 <= limit <= 128
            or not all(limit < n <= slots for n in (first, mid, last))
            or not 37 <= regular <= min(total - 3 * slots, 37 * limit)
            or not metrics.index(tag) < metrics.index(layout) < metrics.index(seed)):
        raise ValueError("inconsistent diverse cache capacity or fill")
    return slots, limit


def check(path, require_target, require_hybrid_prefill=False, shared_layers=None,
          shared_block=None, require_nax_decode=False, require_gdn_batch=False,
          decode_window_slots=None, require_prefill_target=False, require_wide_qk=False,
          draft_weights=None, warm_seed_slots=None, require_aligned_reads=False,
          shared_worker=None, require_head_order=False, decode_gdn_layers=None, require_verify_host=False,
          require_decode_residency=False, kv_tail_tiles=None, passage_seed=None, draft_prefix=None,
          router_seed=None, warm_attention=False, require_timeout_gpu=False, require_draft_index=False,
          followup_hash=None, require_discard=False, gpu_shared=False, require_tail_seed=False,
          mtp_seed=None, require_wait_split=False, hot_expert_slots=None, hot_expert_layers=40,
          require_recent_draft=False, consensus_min=None, early_reader=None,
          next_misses=None, next_hits=None, seed_limit=None, seed_percent=None,
          require_wait_prefix=False, shared_min_misses=None, require_gpu_chain=False, next_model=None, mtp=5,
          require_verb_hint=False, require_nax_verify=False, next_distance=None, draft_miss_cap=None,
          require_vacant=False, retain_tail=None, projection_views=None, parallel_demand=None, norm64=None,
          draft_drop_pct=None, diverse_slots=None, seed_lookahead=None, draft_forms=None,
          fp_grid=None, read_window=None, demand_fence=None, hit_pages=None, verify_cols=None):
    if require_verb_hint and not require_recent_draft:
        raise ValueError("verb hint requires recent draft checks")
    if require_recent_draft and draft_prefix is None:
        raise ValueError("recent draft check needs a draft prefix")
    if hot_expert_slots is None and hot_expert_layers != 40:
        raise ValueError("expert residency requires a slot count")
    if hot_expert_slots is not None:
        if (not 1 <= hot_expert_slots <= 128 or not 1 <= hot_expert_layers <= 40
                or hot_expert_slots * hot_expert_layers > 640 or decode_window_slots not in (None, 1)
                or require_decode_residency):
            raise ValueError("expert residency requires single-slot views and no dense residency request")
        decode_window_slots = 1
    log = path.read_text()
    metrics, separator, output = log.partition("[RUN1_COLD] TEXT:")
    if "[verify_tiles]" in metrics:
        raise ValueError("isolated verification projection test cannot count as an inference benchmark")
    if not separator or "ANEMLL-FORGE QWEN4-35B-A3B DONE" not in output or "ERROR" in metrics:
        raise ValueError("incomplete run or engine error")
    # Count three projections per layer, including the separate draft layer.
    # The preliminary build covered only IQ2_S, IQ3_XXS and IQ3_S (47).
    grids = re.findall(r"^\[q4h\] MoE FP16 grid projections=(47|108)/123$", metrics, re.M)
    if (log.count("[q4h] MoE FP16 grid") != len(grids) or len(grids) > 1 or
            (fp_grid is not None and grids != (["108"] if fp_grid else []))):
        raise ValueError("missing, unexpected or incomplete MoE FP16 grid")
    if grids:
        print(f"{path.name}  MoE FP16 grid {grids[0]}/123 projections")
    diverse, ordinary = verify_diverse_cache(metrics, diverse_slots)
    if diverse:
        if (mtp != 11 or seed_percent is not None or seed_limit not in (None, ordinary)
                or "retained experts layer=" in metrics):
            raise ValueError("incompatible diverse cache settings")
        seed_limit = ordinary
        router_seed = 4 if router_seed is None else router_seed
        print(f"{path.name}  diverse cache {diverse} slots  ordinary seed limit {ordinary}")
    norm_tag = "[q4h_m4] NAX norm64 "
    if norm64 not in (None, 0, 1, 2, 3) or (norm64 is not None and bool(norm64) != (norm_tag in output)):
        raise ValueError("missing or unexpected NAX norm64 mode")
    if norm_tag in output:
        require_wide_qk = require_nax_decode = True
    prefixes = re.findall(r"^\[q4h_m4\] wait prefix (.*)$", metrics, re.M)
    chains = re.findall(r"^\[q4h_m4\] verify chain (.*)$", metrics, re.M)
    if require_gpu_chain and not chains:
        raise ValueError("missing Metal chain profile")
    if chains:
        require_verify_host = gpu_shared = True
    require_wait_split = require_wait_split or require_wait_prefix or bool(prefixes)
    require_timeout_gpu = require_timeout_gpu or require_wait_split
    if "[CoreAICache] FALLBACK RECOMPILE" in metrics:
        # A runtime retry can emit two mode headers for one launch.
        raise ValueError("repeat after CoreAI compilation to measure inference")
    if early_reader is not None:
        if early_reader not in ("pread", "metal") or decode_window_slots not in (None, 1):
            raise ValueError("early reader requires pread or metal with single-slot views")
        if early_reader == "metal" and (require_discard or require_aligned_reads):
            raise ValueError("Metal IO cannot use discard or staging")
        decode_window_slots = 1
    # A general profile check should also validate the extra trailer.
    # An explicit cached control still requires a completely cold draft cache.
    if mtp_seed is None and draft_weights is None and "[q4h_hybrid_pf] MTP seed " in metrics:
        marker = re.search(r"^\[q4h_hybrid_pf\] MTP seed limit=(\d+) ", metrics, re.M)
        if not marker:
            raise ValueError("malformed MTP seed limit")
        mtp_seed = int(marker[1])
    if mtp_seed is not None:
        if draft_weights not in (None, "cached") or not 1 <= mtp_seed <= 128:
            raise ValueError("MTP seed requires 1 to 128 cached draft experts")
        draft_weights = "cached"
    if require_tail_seed and (router_seed is None or router_seed <= 4):
        raise ValueError("tail seed requires a router seed limit above four")
    if kv_tail_tiles is not None:
        if not 0 <= kv_tail_tiles <= 16:
            raise ValueError("expected 0 to 16 extra Accelerate tiles")
        require_hybrid_prefill = True
    require_wide_qk = require_wide_qk or require_head_order
    if (re.findall(r"^PROMPT_TOKENS: count=(\d+)", metrics, re.MULTILINE) != ["17847"]
            or re.findall(r"^\[ANE_MEM\] mode=(\d+)", metrics, re.MULTILINE) != ["2"]):
        raise ValueError("expected a single 17,847-token prompt and bonded mode 2")

    def row(label, regex):
        matches = re.findall(r"^\[RUN1_COLD\] " + regex, metrics, re.MULTILINE)
        if len(matches) != 1:
            raise ValueError(f"expected one {label} record")
        return matches[0]

    row("retrieval", r"PASSKEY PASS$")
    pf_ms, pf_calls, thermal = row(
        "prefill", r"prefill: 17847 tok in ([\d.]+) ms .*?ANE_calls=(\d+).*?thermal=(\w+)")
    dec_ms, end = row(
        "decode", r"DECODE .*? 47 tok in ([\d.]+) ms .*?thermal=(\w+)")
    dec_calls = row("Duo ANE", r"ANE_VERIFY .*?arch=h19p .*?calls=(\d+)")
    cycles, drafts, accepted = map(int, row(
        "speculation", rf"MTP{mtp} STATS .*?cycles=(\d+) drafted=(\d+) accepted=(\d+)"))
    retained = re.findall(r"^\[q4h_m4\] retained experts (.*)$", metrics, re.M)
    if retain_tail is not None and (retain_tail not in (0, 1, 2) or len(retained) != retain_tail):
        raise ValueError("wrong number of retained expert layers")
    if retained:
        records = [re.fullmatch(r"layer=(\d+) bytes=(\d+) batches=(\d+) rows=(\d+)", r)
                   for r in retained]
        if (len(records) > 2 or require_tail_seed or seed_percent is not None
                or any(not r or int(r[1]) != il or int(r[2]) != 346079232
                       or int(r[3]) != cycles or int(r[4]) != drafts + cycles
                       for il, r in enumerate(records, 40 - len(records)))):
            raise ValueError("inconsistent retained expert layers, size or verification counts")
        print(f"{path.name}  retained {len(records)} expert layers across {cycles} passes")
    cache_layers = 40 - len(retained)
    views = re.findall(r"^\[q4h_m4\] projection views (.*)$", metrics, re.M)
    if (views or projection_views) and (not retained or len(views) != len(retained)
                                       or projection_views is False):
        raise ValueError("missing or unexpected projection views")
    for il, line in enumerate(views, cache_layers):
        view = re.fullmatch(r"layer=(\d+) binds=(\d+) regions=(\d+) bytes=(\d+)", line)
        if not view or int(view[1]) != il or int(view[2]) != cycles:
            raise ValueError("missing projection views or fallback to full expert buffer")
        regions, size = int(view[3]), int(view[4])
        # Each unique expert uses three projections, rounded out to page boundaries.
        payload = (1236992 if il == 38 else 1351680) * (regions // 3)
        if (regions % 3 or not 24 * cycles <= regions <= 24 * (drafts + cycles)
                or size % 16384 or not payload <= size < payload + regions * 32768):
            raise ValueError("inconsistent projection views")
        print(f"{path.name}  layer {il} projection views {regions} regions, {size / 2**20:.2f} MiB")
    cpu_pf, cpu_dec, gb, mb, digest = row(
        "work", r"WORK .*?CPU_ms/tok prefill=([\d.]+) decode=([\d.]+).*?"
                r"prefill_read_GB=([\d.]+) decode_read_MB/tok=([\d.]+) .*?token_hash=([0-9a-f]+)$")
    if mtp not in range(5, 12):
        raise ValueError("expected a supported MTP mode")
    extra_accepts = []
    if mtp > 7:
        extra_accepts = list(map(int, row("wide verification",
            r"MTP_WIDE accepted8_onward=(\d+(?:,\d+)*)$").split(",")))
        if len(extra_accepts) != mtp - 7:
            raise ValueError("incomplete wide verification counts")
        floor = re.findall(r"^\[q4h\] verification floor=(\d+) slots per layer$", metrics, re.M)
        if floor != [str((mtp + 1) * 8)]:
            raise ValueError("missing or incorrect verification slot floor")
    elif "MTP_WIDE " in metrics:
        raise ValueError("unexpected wide verification")
    split_blocks = 0
    if mtp > 5:
        require_verify_host = gpu_shared = True
        split_blocks, split_tail, sixth, seventh = map(int, row("split verification",
            r"MTP_SPLIT blocks=(\d+) tail_rows=(\d+) accepted6=(\d+) accepted7=(\d+)$"))
        if (not 1 <= split_blocks <= cycles or not split_blocks <= split_tail <= (mtp - 5) * split_blocks
                or int(dec_calls) != cycles + split_blocks or decode_gdn_layers not in (None, 1)
                or not 0 <= seventh <= sixth <= split_blocks):
            raise ValueError("inconsistent split verification counts")
        decode_gdn_layers = 1
    elif "MTP_SPLIT " in metrics:
        raise ValueError("unexpected split verification")
    if digest != "32d08002dd963729":
        raise ValueError(f"output changed (hash {digest})")
    predictions = re.findall(r"^\[q4h_m4\] next (?:hits|reads) .*$", metrics, re.M)
    deadlines = re.findall(r"^\[q4h_m4\] read deadlines (.*)$", metrics, re.M)
    distance = 1
    if deadlines or next_distance is not None:
        timing = len(deadlines) == 1 and re.fullmatch(
            r"distance=([12]) ready=(\d+) late=(\d+) window_us=([\d.]+) early_us=([\d.]+) late_us=([\d.]+)",
            deadlines[0])
        if (not timing or next_distance not in (None, int(timing[1])) or len(predictions) != 1
                or "next reads " not in predictions[0]):
            raise ValueError("missing or inconsistent speculative read deadlines")
        distance, ready, late = map(int, timing.groups()[:3])
        window_us, early_us, late_us = map(float, timing.groups()[3:])
    forecasts = 40 - distance
    learned = re.findall(r"^\[q4h_m4\] history model (.*)$", metrics, re.M)
    if learned or next_model is not None:
        model = len(learned) == 1 and re.fullmatch(
            r"wide=([01]) predicted=(\d+) observed=(\d+) history=(\d+) observe_ms=(\d+\.\d+)"
            r"(?: fit_rows=(6|12)| fit=(d2_all18_mlp17))?", learned[0])
        # Unlabelled logs predate the twelve-row training run.
        policy = (("wide" if model[1] == "1" else "history") + ("_d2" if model[7] else "12" if model[6] == "12" else "")
                  if model else None)
        if (not model or not predictions or "next reads " not in predictions[0]
                or (model[7] and distance != 2)
                or next_model not in (None, policy)
                or int(model[2]) != forecasts * cycles or model[2] != model[3]
                or int(model[4]) != forecasts * (cycles - 1) or float(model[5]) > float(dec_ms)
                or int(dec_calls) != cycles + split_blocks or int(row("GDN layers", r"ANE_VERIFY .*?layers=(\d+)/40\b")) != 1):
            raise ValueError("inconsistent next-layer history model")
        gpu_shared = True
        print(f"{path.name}  history model {model[4]}/{model[2]} forecasts with earlier rows  policy {policy}")
    touches = re.findall(r"^\[q4h_m4\] seed lookahead (.*)$", metrics, re.M)
    if touches or seed_lookahead:
        if not learned or not deadlines or distance != 1 or retain_tail:
            raise ValueError("seed lookahead needs a learned one-layer predictor and no retained tail")
        warm_used, warm_count, on_time, warm_wait = verify_seed_lookahead(
            touches, seed_lookahead, cycles, float(dec_ms))
        print(f"{path.name}  seed lookahead used {warm_used}/{warm_count}  ready {on_time}  wait {warm_wait:.3f} ms")
    vacant = re.findall(r"^\[q4h_m4\] vacant slots (.*)$", metrics, re.M)
    demand = re.findall(r"^\[q4h_m4\] parallel demand (.*)$", metrics, re.M)
    windows = re.findall(r"^\[q4h_m4\] read window (.*)$", metrics, re.M)
    if (log.count("[q4h_m4] read window") != len(windows)
            or (windows or read_window) and (not learned or policy != "wide" or not demand
                                             or not deadlines or distance != 1 or retain_tail)):
        raise ValueError("read window requires a parallel wide D1 forecast and no retained tail")
    prepared = re.findall(r"^\[q4h_m4\] prepared trunks (.*)$", metrics, re.M)
    fences = re.findall(r"^\[q4h_m4\] demand fence (.*)$", metrics, re.M)
    gaps = re.findall(r"^\[q4h_m4\] wait gaps (.*)$", metrics, re.M)
    if (log.count("[q4h_m4] demand fence") != len(fences)
            or (demand_fence is not None and bool(fences) != demand_fence)
            or (fences and not (prepared and gaps and predictions))):
        raise ValueError("missing or incompatible demand fence")
    if log.count("[q4h_m4] wait gaps") != len(gaps) or (gaps and not (demand and chains)):
        raise ValueError("incompatible wait gaps")
    if gaps:
        before, between, rest = verify_wait_gaps(gaps, prefixes)
        print(f"{path.name}  wait gaps before prior {before:.3f} ms  between {between:.3f} ms  remaining {rest:.3f} ms")
    hits = verify_hit_pages(metrics, hit_pages)
    if hits:
        if (len(hits) != cycles or not (demand and chains and learned)
                or touches or retained or vacant or fences):
            raise ValueError("incompatible hit pages experiment")
        print(f"{path.name}  hit pages mode {hits[0]['mode']}  "
              f"scan {sum(p['scan_ms'] for p in hits):.3f} ms  join {sum(p['join_ms'] for p in hits):.3f} ms")
    if prepared and not (chains and demand):
        raise ValueError("prepared trunks require parallel demand and Metal chaining")
    if ((parallel_demand is not None and bool(demand) != parallel_demand) or
            demand and (len(demand) != 1 or not learned or not deadlines or early_reader or
                        "[q4h_m4] early decode reads " in output or "[q4h_m4] Metal IO " in metrics)):
        raise ValueError("missing or incompatible parallel demand record")
    if vacant or require_vacant:
        placement = len(vacant) == 1 and re.fullmatch(
            r"issued=(\d+) in_place=(\d+) bytes=(\d+) bypassed=(\d+)", vacant[0])
        if (not placement or not deadlines or distance != 1 or len(predictions) != 1
                or "next reads " not in predictions[0]):
            raise ValueError("missing or invalid vacant slot placement")
    if predictions or next_misses is not None or next_hits is not None:
        if (len(predictions) != 1 or decode_window_slots not in (None, 1)
                or (next_misses is not None and next_hits is not None)):
            raise ValueError("expected a single next-layer prediction record and single-slot windows")
        decode_window_slots = 1
        reads = re.fullmatch(
            r"\[q4h_m4\] next reads cap=(\d+) passes=(\d+) used=(\d+)/(\d+) requested=(\d+) "
            r"reused=(\d+) failures=0 join_ms=(\d+\.\d+) plan_ms=(\d+\.\d+)", predictions[0])
        hits = re.fullmatch(
            r"\[q4h_m4\] next hits cap=(\d+) passes=(\d+) batches=(\d+) used=(\d+)/(\d+) "
            r"bytes=(\d+) failures=0 (?:cpu|plan)_ms=(\d+\.\d+)", predictions[0])
        if reads and next_hits is None:
            cap, passes, used, total, requested, reused = map(int, reads.groups()[:6])
            misses = int(row("trunk misses", r"METAL/CYC .*decode_misses trunk=(\d+) draft=\d+$"))
            waste = requested - reused
            if (early_reader or require_discard or require_aligned_reads or not 1 <= cap <= (8 if deadlines else 3)
                    or next_misses not in (None, cap) or passes != cycles * forecasts
                    or not 0 <= used <= min(total, misses) or not 0 < total <= cap * passes
                    or not used <= reused <= used * 2**21 or not total-used <= waste <= (total-used)*2**21
                    or requested > 47 * (float(mb) + .0005) * 1e6
                    or max(map(float, reads.groups()[6:])) > float(dec_ms)):
                raise ValueError("inconsistent next-layer reads")
            if windows or read_window:
                if cap != 8:
                    raise ValueError("read window requires an eight-read cap")
                cutoff, trimmed, hit, extra, on_time, unused = verify_read_window(
                    windows, read_window, passes, used, total, ready, requested, reused)
                print(f"{path.name}  read window {cutoff}%  trimmed {trimmed}  "
                      f"extra ready {on_time}/{hit} useful of {extra}  extra waste {unused / 1e6:.3f} MB")
            if vacant:
                issued, placed, in_place, bypassed = map(int, placement.groups())
                if (not 0 < placed <= min(issued, used) or issued > total
                        or not placed <= in_place <= min(reused, placed * 2**21)
                        or not used - placed <= reused - in_place <= (used - placed) * 2**21
                        or bypassed > min(placed, passes)):
                    raise ValueError("inconsistent vacant slot counts")
                print(f"{path.name}  {placed}/{issued} vacant slots used in place  "
                      f"{in_place / 1e6:.3f} MB of copies avoided  {bypassed} fetch batches skipped")
            if demand:
                parallel = re.fullmatch(
                    r"batches=(\d+) misses=(\d+) bytes=(\d+) saved=(\d+) "
                    r"elapsed_ms=(\d+\.\d+) wait_ms=(\d+\.\d+) drain_ms=(\d+\.\d+)", demand[0])
                if not parallel:
                    raise ValueError("invalid parallel demand counters")
                batches, actual, fetched, saved = map(int, parallel.groups()[:4])
                elapsed, wait, drain = map(float, parallel.groups()[4:])
                # One ANE input, 40 router and 40 tail buffers, then a head.
                # The GPU also gets an early hit slice for every miss batch.
                submits = re.findall(r"^\[q4h_m4\] verify host rows=\d+ submit=(\d+)/", metrics, re.M)
                if chains:
                    count, elapsed_ms = verify_prepared_trunks(chains, prepared, batches, submits, float(dec_ms))
                    print(f"{path.name}  prepared trunks {count} batches  encode {elapsed_ms:.3f} ms")
                    if fences:
                        early, lead, signal = verify_demand_fence(fences, count, elapsed, float(dec_ms))
                        print(f"{path.name}  demand fence early {early}/{count}  lead {lead:.3f} ms  signal {signal:.3f} ms")
                elif submits and sum(map(int, submits)) != 82 * cycles + batches:
                    raise ValueError("parallel demand batches disagree with Metal submissions")
                trunk_mb, trunk_ms = map(float, row("trunk reads", r"READS/CYC trunk_MB=(\d+\.\d+) trunk_ms=(\d+\.\d+) .*"))
                # Trunk bytes include all speculative traffic, even wrong
                # guesses. The worker clock includes work overlapped by the
                # host. Waiting on unused reads in all-hit layers is separate.
                if (not 0 < batches <= min(cycles * cache_layers, misses) or actual != misses or saved != reused
                        or not misses - used <= fetched <= (misses - used) * 2**21
                        or abs(trunk_mb * cycles - (requested + fetched) / 1e6) > .00051 * cycles
                        or abs(trunk_ms * cycles - elapsed - drain) > .0011 + .00051 * cycles
                        or not 0 < elapsed <= float(dec_ms) + .005 or wait + drain > float(dec_ms) + .005):
                    raise ValueError("inconsistent parallel demand counters")
                print(f"{path.name}  parallel demand {batches} batches  {fetched / 1e6:.3f} MB  "
                      f"worker {elapsed:.3f} ms  wait {wait:.3f} ms  drain {drain:.3f} ms")
            if deadlines:
                if (ready + late != used or max(window_us, early_us, late_us) > float(dec_ms) * 1000
                        or early_us * ready > (window_us + .011) * used
                        or (not ready and early_us) or (not late and late_us)
                        or (not used and window_us) or (used and not window_us)):
                    raise ValueError("inconsistent speculative read deadlines")
                print(f"{path.name}  distance {distance}  ready {ready}/{used}  "
                      f"mean window {window_us:.2f} us  early {early_us:.2f} us  late {late_us:.2f} us")
            print(f"{path.name}  next-layer reads {used}/{total} useful across {misses} trunk misses  "
                  f"{waste / 1e6:.3f} MB unused  join {reads[7]} ms")
        elif hits and next_misses is None:
            cap, passes, batches, used, total, size = map(int, hits.groups()[:6])
            if (next_hits not in (None, cap) or not 1 <= cap <= 24 or passes != cycles * 39
                    or not 0 < batches <= passes or not batches <= total <= cap * batches
                    or not 0 <= used <= total or not 0 < size <= total * 2**21
                    or size % 16384 or float(hits[7]) > float(dec_ms)):
                raise ValueError("inconsistent next-layer hits")
            print(f"{path.name}  next-layer hits {used}/{total} used in {batches} batches")
        else:
            raise ValueError("missing or failed next-layer prediction")
    if followup_hash:
        verify_followup(output, followup_hash)
    if require_discard:
        records = re.findall(r"^\[q4h_m4\] discard victims slots=(\d+) advised_bytes=(\d+) "
                             r"errors=0 ms=(\d+\.\d+)$", metrics, re.M)
        misses = int(row("trunk misses", r"METAL/CYC .*decode_misses trunk=(\d+) draft=\d+$"))
        if len(records) != 1:
            raise ValueError("missing or unsuccessful victim discard")
        slots, advised = map(int, records[0][:2])
        ms = float(records[0][2])
        if (not 0 < slots <= misses or not 0 < advised <= 47 * (float(mb) + .0005) * 1e6
                or advised % 16384 or not 0 < ms <= float(dec_ms)):
            raise ValueError("inconsistent victim discard counters")
        print(f"{path.name}  discard advised on {slots} victims  {advised / 2**20:.1f} MiB in {ms:.2f} ms")
    if cycles + accepted != 47 or not 0 <= accepted <= drafts <= mtp * cycles:
        raise ValueError(f"expected 47 commits, got {cycles} cycles + {accepted} accepted drafts")
    if "[RUN1_COLD] MTP_FINISH " in metrics:
        tried, finished = map(int, row("final proposal", r"MTP_FINISH tried=(\d+) accepted=(\d+)$"))
        if (not 0 <= finished <= tried <= 1 or (tried and accepted < 10)
                or (finished and accepted != drafts)):
            raise ValueError("inconsistent final proposal counts")
        print(f"{path.name}  final proposal accepted {finished}/{tried}")
    neural, neural_accepted = drafts, accepted
    routers = re.findall(r"^\[q4h_m4\] draft router (.*)$", metrics, re.M)
    # Prompt lookup proposes tokens without running the draft experts.
    # Infer copies for counters that need the exact number of neural steps.
    # Older generic lookup logs lack the consensus fields.
    forms = re.findall(r"^\[q4h_m4\] draft forms (.*)$", metrics, re.M)
    infer_copies = (consensus_min is None and draft_prefix is None
                    and (forms or routers or require_draft_index or "[q4h_m4] MTP direct " in metrics
                         or "[q4h_m4] MTP resident " in metrics)
                    and "[RUN1_COLD] HISTORY " in metrics)
    if consensus_min is not None or infer_copies:
        records = re.findall(r"^\[RUN1_COLD\] HISTORY (.*)$", metrics, re.M)
        match = len(records) == 1 and re.fullmatch(
            r"drafted=(\d+) accepted=(\d+) min=(\d+) consensus=1", records[0])
        if (not match or not 3 <= int(match[3]) <= 16
                or not infer_copies and (int(match[3]) != consensus_min or draft_prefix is None)):
            raise ValueError("expected one history consensus record and a draft prefix")
        copied, retained = map(int, match.groups()[:2])
        neural -= copied
        neural_accepted -= retained
        # A perturbed draft trajectory can miss all lookup opportunities.
        # The baseline still needs evidence that a lookup actually ran.
        if ((not copied and not routers) or copied > drafts or retained > copied
                or not 0 <= neural_accepted <= neural):
            raise ValueError("inconsistent history consensus counts")
        print(f"{path.name}  history consensus accepted {retained}/{copied}  "
              f"neural drafts {neural_accepted}/{neural}")
    elif draft_prefix is not None and "[RUN1_COLD] HISTORY " in metrics:
        raise ValueError("unexpected history lookup in draft vocabulary control")
    if routers or draft_miss_cap is not None or draft_drop_pct is not None:
        if (len(routers) != 1 or mtp_seed is not None or draft_weights not in (None, "cached")
                or "[q4h_m4] MTP direct " in metrics or "[q4h_m4] MTP resident " in metrics):
            raise ValueError("expected one draft router record and an unseeded cache")
        fixed = re.fullmatch(
            r"cap=(\d+) steps=(\d+) reduced=(\d+) cold=(\d+) fetched=(\d+) startup=(\d+) failures=0",
            routers[0])
        mass = re.fullmatch(
            r"drop_pct=(\d+) steps=(\d+) reduced=(\d+) cold=(\d+) fetched=(\d+) "
            r"peak_ppm=(\d+) total_ppm=(\d+) failures=0", routers[0])
        if not (fixed or mass):
            raise ValueError("invalid draft router policy or failure count")
        limit, steps, reduced, cold, fetched, *counters = map(int, (fixed or mass).groups())
        missed = int(row("draft misses", r"METAL/CYC .*decode_misses trunk=\d+ draft=(\d+)$"))
        draft_mb = float(row("draft reads", r"READS/CYC .* draft_MB=(\d+\.\d+) "))
        if (not 0 < steps == neural or reduced >= steps or fetched != missed
                or not 8 <= fetched <= cold <= 8 * steps or not reduced <= cold - fetched <= reduced * 7
                or abs(draft_mb - fetched * 3 * 589824 / cycles / 1e6) > .00051):
            raise ValueError("inconsistent draft router counts, budget or read bytes")
        if fixed:
            startup, = counters
            if (draft_drop_pct is not None or not 1 <= limit < 8 or draft_miss_cap not in (None, limit)
                    or startup != 8 - limit or cold - fetched > reduced * (8 - limit)
                    or not 8 + reduced * limit <= fetched <= steps * limit + startup):
                raise ValueError("inconsistent draft router cap or startup")
            label = f"cap {limit}"
        else:
            peak, total = counters
            if (draft_miss_cap is not None or not 1 <= limit <= 50 or draft_drop_pct not in (None, limit)
                    or peak > limit * 10000 or not peak <= total <= reduced * peak):
                raise ValueError("inconsistent draft router weight limit or omitted mass")
            label = f"drop {limit}%  peak {peak/1e4:.3f}%  mean {total/steps/1e4:.3f}%"
        print(f"{path.name}  draft router {label}  changed {reduced}/{steps} proposals  "
              f"{fetched} reads  {cold - fetched} expert substitutions")
    if min(float(pf_ms), float(dec_ms), int(pf_calls), int(dec_calls)) <= 0:
        raise ValueError("missing timing or ANE calls")
    need_shared = require_hybrid_prefill or shared_layers or shared_block
    if "[CoreAICache] RECOMPILE REQUIRED" in metrics:
        print(f"{path.name}  CoreAI rebuilt its cache on this launch")
        if (require_target or require_prefill_target or require_wide_qk or need_shared
                or require_nax_decode or require_gdn_batch or decode_window_slots
                or draft_weights or warm_seed_slots or warm_attention or require_timeout_gpu or require_aligned_reads
                or shared_worker is not None or decode_gdn_layers is not None or require_verify_host
                or require_decode_residency or passage_seed or draft_prefix is not None or router_seed is not None
                or require_draft_index or followup_hash or require_discard or gpu_shared):
            raise ValueError("repeat after CoreAI compilation to measure inference")
    if require_decode_residency:
        prefix = "[q4h_m4] decode residency "
        entries = [line for line in metrics.splitlines() if line.startswith(prefix)]
        match = len(entries) == 1 and re.fullmatch(
            re.escape(prefix) + r"views=(\d+) bytes=(\d+) cap=(\d+) setup=(\d+\.\d+) ms", entries[0])
        if (not match or not 0 < int(match[1]) <= int(match[2]) <= int(match[3]) <= 512 * 2**20
                or float(match[4]) > float(pf_ms) + .055
                or metrics.index(prefix) > metrics.index("[RUN1_COLD] prefill:")):
            raise ValueError("expected a bounded Metal residency request before decode, without early release")
        print(f"{path.name}  Metal residency requested for {match[1]} views "
              f"({int(match[2]) / 2**20:.2f} MiB) in {match[4]} ms")
    profiled_core = "[RUN1_COLD] ANE_SHARED_COREAI " in metrics
    schedules = re.findall(r"^\[q4h_m4\] shared schedule (.*)$", metrics, re.M)
    shared_calls = cycles * 40
    if schedules or shared_min_misses is not None:
        record = len(schedules) == 1 and re.fullmatch(
            r"min_misses=(\d+) ane=(\d+) gpu=(\d+) ane_misses=(\d+) gpu_misses=(\d+)", schedules[0])
        if not record or gpu_shared or (shared_min_misses is None and shared_worker is not None):
            raise ValueError("missing or unexpected shared schedule")
        threshold, ane, metal, ane_misses, gpu_misses = map(int, record.groups())
        misses = int(row("trunk misses", r"METAL/CYC .*decode_misses trunk=(\d+) draft=\d+$"))
        if (not 1 <= threshold <= 48 or shared_min_misses not in (None, threshold)
                or ane + metal != shared_calls or ane_misses + gpu_misses != misses
                or not ane * threshold <= ane_misses <= 48 * ane
                or gpu_misses > metal * (threshold - 1)):
            raise ValueError("inconsistent shared schedule")
        shared_calls = ane
        print(f"{path.name}  shared schedule threshold {threshold}  ANE {ane}  GPU {metal}  "
              f"trunk misses {ane_misses}+{gpu_misses}")
    if shared_worker is not None or decode_gdn_layers is not None or gpu_shared or profiled_core or schedules:
        gdn = int(row("GDN layers", r"ANE_VERIFY .*?arch=h19p layers=(\d+)/40\b"))
        if gpu_shared:
            if (shared_worker is not None or profiled_core or "ANE_SHARED_VERIFY" in metrics or "ANE_SUBMIT" in metrics
                    or gdn > 40 or int(dec_calls) != gdn * cycles + split_blocks):
                raise ValueError("inconsistent GPU shared expert path")
            print(f"{path.name}  GPU shared experts  {dec_calls} GDN calls")
        else:
            worker, calls, wait = row("shared ANE decode", r"ANE_SHARED_VERIFY worker=([01]) "
                                      r"calls=(\d+) join_ms=(\d+\.\d+)$")
            if ((shared_worker is not None and int(worker) != shared_worker) or int(calls) != shared_calls or gdn > 40
                    or int(dec_calls) != gdn * cycles + shared_calls or float(wait) > float(dec_ms) + .055):
                raise ValueError("inconsistent shared ANE decode worker or call totals")
            print(f"{path.name}  shared ANE worker={worker}  {calls} calls  {wait} ms host wait")
            if profiled_core:
                mode, encode = row("ANE submission", r"ANE_SUBMIT mode=(task|worker|gcd) dispatch_ms=\d+\.\d+ "
                                   r"encode_ms=(\d+\.\d+) drain_ms=\d+\.\d+$")
                count, wall, thread = row("shared CoreAI", r"ANE_SHARED_COREAI calls=(\d+) "
                                          r"wall_ms=(\d+\.\d+) thread_cpu_ms=(\d+\.\d+)$")
                if (count != calls or (mode == "worker") != (worker == "1")
                        or not 0 < float(thread) <= float(wall) + .001
                        or float(wall) > float(encode) + .001 or float(encode) > float(dec_ms) + .051):
                    raise ValueError("inconsistent shared CoreAI timings")
                print(f"{path.name}  CoreAI encode {wall} ms inside call  {thread} ms submitting thread CPU")
        if decode_gdn_layers is not None:
            # The active prefill mask is temporarily expanded. Match the
            # resident T6 bundles against the Metal mask captured at init.
            mask = {1: "1", 3: "7", 6: "70007"}.get(decode_gdn_layers)
            resident = re.findall(
                r"^\[ANE_MEM\] mode=2 \| after (\d+) INT8 AIModels \((\d+)/40L mask=0x([0-9a-f]+)\)",
                metrics, re.M)
            gpu = re.findall(
                r"^\[ANEMLL-FORGE [^\]]+ Hybrid\] Metal4 NAX=1 \| gpu_gdn=(\d+)/30 "
                r"gpu_qsa=11/11 \(ane_mask=0x([0-9a-f]+)\)", metrics, re.M)
            if (gdn != decode_gdn_layers or not mask
                    or resident != [("2" if gdn == 6 else "1", str(gdn), mask)]
                    or gpu != [(str(30 - gdn), mask)]):
                raise ValueError("inconsistent GDN residency or Metal mask")
            print(f"{path.name}  decode GDN layers ANE={gdn} Metal={30-gdn} mask=0x{mask}")
    if require_wide_qk:
        # The depth marker is emitted before Metal compiles the shader. Also
        # require the active layout and a prefill pass that actually used NAX.
        if (re.findall(r"^\[q4h_m4\] NAX QK depth=(\d+)$", metrics, re.M) != ["256"]
                or re.findall(r"^\[q4h_m4\] NAX prefill attention keys=(\d+)\b", metrics, re.M) != ["64"]
                or not re.search(r"^\[q4h_hybrid_pf\] n_tok=17847 .*\bnax=1\b", metrics, re.M)):
            raise ValueError("expected 64-key NAX prefill with QK depth 256")
        print(f"{path.name}  NAX prefill 64 keys at QK depth 256")
        if require_head_order:
            if re.findall(r"^\[q4h_m4\] NAX prefill order=(\w+)$", metrics, re.M) != ["head_longest_first"]:
                raise ValueError("expected NAX prefill grouped by K/V head")
            print(f"{path.name}  NAX prefill grouped by K/V head, longest window first")
    # Parse only engine teardown records immediately preceding DONE.
    teardown = output.rsplit("=== ANEMLL-FORGE QWEN4-35B-A3B DONE", 1)[0]
    dense = re.findall(r"^\[q4h_m4\] NAX verify dense (.*)$", teardown, re.M)
    dense_record = len(dense) == 1 and re.search(
        r"^\[q4h_m4\] NAX verify dense calls=(\d+) heads=(\d+) rows=(\d+)\n"
        r"(?:\[q4h_m4\] [^\n]+\n)*\Z", teardown, re.M)
    if (dense or require_nax_verify) and (mtp <= 7 or not dense_record):
        raise ValueError("expected one NAX dense verification record on wide batches")
    tile_tag = "[q4h_m4] NAX verify tile "
    if verify_cols not in (None, 16, 64) or (verify_cols is not None and not dense_record):
        raise ValueError("expected a dense NAX tile with 16 or 64 output columns")
    if tile_tag in output or verify_cols == 16:
        tile = re.search(
            r"^\[q4h_m4\] NAX verify tile cols=16 k=128 calls=(\d+) heads=(\d+)\n"
            r"(?:\[q4h_m4\] [^\n]+\n)*\Z", teardown, re.M)
        if (verify_cols == 64 or output.count(tile_tag) != 1 or not dense_record or not tile
                or tile.groups() != dense_record.groups()[:2] or tile.start() < dense_record.start()):
            raise ValueError("missing, partial or unexpected 16-column NAX tile")
        print(f"{path.name}  16-column NAX tile on {tile[1]} projections, including {tile[2]} heads")
    if mtp_seed is not None:
        tag = "[q4h_hybrid_pf] MTP seed "
        lines = [line for line in metrics.splitlines() if line.startswith(tag)]
        loaded = len(lines) == 1 and re.fullmatch(
            re.escape(tag) + r"limit=(\d+) rows=(\d+) slots=(\d+) bytes=(\d+) "
            r"route_ms=(\d+\.\d+) load_ms=(\d+\.\d+)", lines[0])
        used = re.search(r"^\[q4h_m4\] MTP seed used=(\d+) slots=(\d+)\n\Z", teardown, re.M)
        if (not loaded or not used or teardown.count("[q4h_m4] MTP seed ") != 1
                or metrics.index(tag) > metrics.index("[RUN1_COLD] prefill:")):
            raise ValueError("missing or misplaced MTP seed counters")
        limit, rows, slots, size = map(int, loaded.groups()[:4])
        route_ms, load_ms = map(float, loaded.groups()[4:])
        hits, capacity = map(int, used.groups())
        missed = int(row("MTP seed misses", r"METAL/CYC .*decode_misses trunk=\d+ draft=(\d+)$"))
        per_cycle = float(row("MTP seed reads", r"READS/CYC .* draft_MB=(\d+\.\d+) "))
        # Two prefill passes read 20.178 GB before optional Q4_K loads.
        # WORK rounds both the baseline and the new total to 0.001 GB.
        stride = 3 * 589824
        if (limit != mtp_seed or rows != 17847 % 128 or not 0 < slots == capacity <= limit
                or size != slots * stride or abs(float(gb) - 20.178 - size / 1e9) > .00101
                or min(route_ms, load_ms) <= 0 or route_ms + load_ms > float(pf_ms) + .055
                or hits > slots or hits + missed > 8 * neural
                or abs(per_cycle - missed * stride / cycles / 1e6) > .00051):
            raise ValueError("inconsistent MTP seed counts, timing or read accounting")
        print(f"{path.name}  MTP seed used {hits}/{slots}  route {route_ms} ms  "
              f"load {load_ms} ms  {missed} draft misses  "
              f"{(size + missed * stride) / 1e6:.2f} MB including prefill")
        # The seed summary follows the normal ANE and Accelerate totals.
        teardown = teardown[:used.start()]
    elif draft_weights and ("[q4h_hybrid_pf] MTP seed " in metrics or "[q4h_m4] MTP seed " in teardown):
        raise ValueError("unexpected MTP seed in draft weight control")
    if require_aligned_reads:
        misses = int(row("trunk misses", r"METAL/CYC .*decode_misses trunk=(\d+) draft=\d+$"))
        record = re.search(
            r"\n\[q4h_m4\] aligned reads projections=(\d+) extra_bytes=(\d+) fallbacks=0\n"
            r"(?:\[q4h_m4\] [^\n]+\n)*\Z", teardown)
        if (not record or not misses or int(record[1]) != 3 * misses
                or int(record[2]) > 2 * (16384 - 1) * int(record[1])):
            raise ValueError("inconsistent aligned reads or unexpected fallback")
        print(f"{path.name}  {record[1]} aligned projections  {int(record[2]) / 1e6:.3f} MB padding")
    if draft_forms is not None and bool(forms) != draft_forms:
        raise ValueError("unexpected or missing draft forms")
    if forms and draft_prefix is None:
        # Generic log inspection infers this profile. Explicit controls
        # still reject additional recent-word hints unless requested.
        require_recent_draft = require_recent_draft or "[q4h_m4] draft recent " in metrics
        draft_prefix = 16384
    if draft_prefix is not None:
        tag = "[q4h_m4] draft vocabulary "
        records = [line for line in metrics.splitlines() if line.startswith(tag)]
        record = len(records) == 1 and re.fullmatch(
            re.escape(tag) + r"prefix=(\d+) prompt=(\d+) punctuation=(\d+) rows=(\d+) "
            r"calls=(\d+) extra_wins=(\d+) extra_accepted=(\d+) setup=(\d+\.\d+) ms", records[0])
        if not record or draft_prefix not in (16384, 32768, 73728):
            raise ValueError("expected one draft vocabulary summary and a valid prefix")
        prefix, prompt, punctuation, rows, calls, wins, kept = map(int, record.groups()[:7])
        if forms:
            info = len(forms) == 1 and re.fullmatch(r"exact=(\d+) variants=(\d+) budget=4096", forms[0])
            if (not info or prefix != 16384 or int(info[1])+int(info[2]) != prompt or int(info[2]) > 256
                    or prompt + punctuation > 4096):
                raise ValueError("invalid draft forms or extra row budget")
            print(f"{path.name}  draft forms {info[1]} exact and {info[2]} alternate rows")
        if (prefix != draft_prefix or rows != prefix + prompt + punctuation
                or not 0 < prompt <= 2048 or not 0 < punctuation <= (4096 - prompt if forms else 2048)
                or calls != neural or not 0 <= kept <= min(wins, neural_accepted)
                or wins > calls or wins - kept > neural - neural_accepted
                or float(record[8]) > float(pf_ms) + .055):
            raise ValueError("inconsistent draft vocabulary counters")
        mib = (prefix * 1152 + (rows - prefix) * 1408) / 2**20
        print(f"{path.name}  draft vocabulary {rows} rows  {mib:.2f} MiB per proposal  "
              f"{kept}/{wins} extra proposals accepted  {record[8]} ms setup")
        tag = "[q4h_m4] draft recent "
        hints = [line for line in metrics.splitlines() if line.startswith(tag)]
        if require_recent_draft:
            hint = len(hints) == 1 and re.fullmatch(
                re.escape(tag) + r"window=64 rows=(\d+) replacements=(\d+) accepted=(\d+)", hints[0])
            if not hint:
                raise ValueError("expected one recent draft summary")
            candidates, changed, retained = map(int, hint.groups())
            if (not 1 <= candidates <= 64 or not 1 <= changed <= calls
                    or retained > min(changed, neural_accepted) or changed - retained > neural - neural_accepted):
                raise ValueError("inconsistent recent draft counts")
            print(f"{path.name}  recent draft accepted {retained}/{changed} replacements "
                  f"from {candidates} candidates")
        elif hints:
            raise ValueError("unexpected recent draft hints in vocabulary control")
        verbs = re.findall(r"^\[q4h_m4\] draft verb (.*)$", metrics, re.M)
        if require_verb_hint:
            m = len(verbs) == 1 and re.fullmatch(r"replacements=(\d+) accepted=(\d+)", verbs[0])
            if not m:
                raise ValueError("expected one draft verb record")
            replaced, kept_verbs = map(int, m.groups())
            if (not 1 <= replaced <= neural - changed or kept_verbs > min(replaced, neural_accepted - retained)
                    or replaced - kept_verbs + changed - retained > neural - neural_accepted):
                raise ValueError("inconsistent draft verb counts")
            print(f"{path.name}  draft verb accepted {kept_verbs}/{replaced}")
        elif verbs:
            raise ValueError("unexpected draft verb hint in control")
    if seed_percent is not None and (router_seed is None or not 1 <= seed_percent <= 100):
        raise ValueError("proportional seed requires a router seed and percentage in 1..100")
    if passage_seed or router_seed is not None or seed_limit is not None:
        if seed_limit is None:
            seed_limit = 96
        seeded = re.findall(r"^\[q4h_hybrid_pf\] seeded ([\d.]+) MiB of decode experts "
                            r"\(last 40 tokens, reserve 1280 MiB\)$", metrics, re.M)
        limits = re.findall(r"^\[q4h_hybrid_pf\] cold seed limit=(\d+)$", metrics, re.M)
        if (not 1 <= seed_limit <= 128 or limits != [str(seed_limit)]
                or len(seeded) != 1 or not 0 < float(seeded[0]) <= 4160):
            raise ValueError("unexpected passage or router seed cache configuration")
    if router_seed is not None:
        prefix = "[q4h_hybrid_pf] proportional seed "
        fills = [line[len(prefix):] for line in metrics.splitlines() if line.startswith(prefix)]
        if seed_percent is not None:
            fill = len(fills) == 1 and re.fullmatch(
                r"percent=(\d+) filled=(\d+) cap=(\d+) overflow=0", fills[0])
            if (not fill or int(fill[1]) != seed_percent
                    or not 40 <= int(fill[2]) <= int(fill[3]) <= 40 * seed_limit):
                raise ValueError("missing or inconsistent proportional seed")
            print(f"{path.name}  proportional seed {fill[1]}%  {fill[2]}/{fill[3]} slots")
        elif fills:
            raise ValueError("unexpected proportional seed in router control")
        tag = "[q4h_hybrid_pf] router seed "
        records = [line for line in metrics.splitlines() if line.startswith(tag)]
        plan = len(records) == 1 and re.fullmatch(
            re.escape(tag) + r"limit=(\d+) layers=(\d+) extra_slots=(\d+) rank_ms=(\d+\.\d+)", records[0])
        # When recent top-eight routes fill the entire cap, ranks 9–16
        # can still change the order without adding a single slot. One
        # slot in each of the 40 layers occupies 4,806 units of 8 KiB.
        full_mib = seed_limit * (4806 - sum((165, 151)[:40 - cache_layers])) / 128
        saturated = abs(float(seeded[0]) - full_mib) <= .051
        regular = cache_layers - (3 if diverse else 0)
        max_extra = regular * min(router_seed, max(0, seed_limit - 8)) + 3 * max(0, diverse - 8)
        if (not plan or not 1 <= router_seed <= 16 or int(plan[1]) != router_seed
                or int(plan[2]) != cache_layers or int(plan[3]) > max_extra
                or (not int(plan[3]) and not saturated and not diverse)
                or not 0 < float(plan[4]) <= float(pf_ms) + .055):
            raise ValueError("missing or inconsistent router seed counters")
        print(f"{path.name}  router seed across {cache_layers} layers  {plan[3]} extra slots  "
              f"{seeded[0]} MiB seeded  ranking {plan[4]} ms")
        tail_tag = "[q4h_hybrid_pf] tail seed "
        if require_tail_seed or tail_tag in metrics:
            lines = [line for line in metrics.splitlines() if line.startswith(tail_tag)]
            tail = len(lines) == 1 and re.fullmatch(
                re.escape(tail_tag) + r"layers=(\d+) filled=(\d+) requested=(\d+) ms=(\d+\.\d+)", lines[0])
            last_shared = metrics.rfind("[ANE_SH] cumulative ")
            if (not tail or (router_seed <= 4 and not diverse) or not 1 <= int(tail[1]) <= 2
                    or not int(tail[1]) <= int(tail[2]) == int(tail[3]) <= seed_limit * int(tail[1]) + max(0, diverse - seed_limit)
                    or not 0 < float(tail[4]) <= float(pf_ms) + .055
                    or not metrics.index("[q4h_hybrid_pf] cold seed limit=") < metrics.index(tail_tag)
                    < metrics.index("[q4h_hybrid_pf] seeded ") < metrics.index(tag)
                    < metrics.index("[RUN1_COLD] prefill:")
                    or last_shared > metrics.index(tail_tag)):
                raise ValueError("incomplete or inconsistent tail seed")
            print(f"{path.name}  deferred {tail[1]} layers  filled {tail[2]} slots in {tail[4]} ms")
    if passage_seed:
        plan = re.findall(r"^\[q4h_hybrid_pf\] passage rerank_only=([01]) matches=(\d+) "
                          r"layers=(\d+) extra_slots=(\d+)$", metrics, re.M)
        if len(plan) != 1:
            raise ValueError("missing or duplicate passage seed counters")
        rerank, matches, layers, extra = map(int, plan[0])
        if (layers != 12 or not 4 <= matches <= 40 or (rerank and extra)
                or (not rerank and not 1 <= extra <= layers * 16)
                or bool(rerank) != (passage_seed == "rerank")):
            raise ValueError("unexpected passage seed coverage or extra slots")
        print(f"{path.name}  passage {passage_seed}  {matches} matched terms  "
              f"{layers} layers  {extra} extra slots  {seeded[0]} MiB seeded")
    if warm_attention:
        prefix = "[q4h_hybrid_pf] warm attention "
        lines = [line[len(prefix):] for line in metrics.splitlines() if line.startswith(prefix)]
        match = len(lines) == 1 and re.fullmatch(
            r"tokens=17847 layers=10 bytes=(\d+) elapsed=(\d+\.\d+) ms", lines[0])
        if (not match or int(match[1]) != 17847 * 10 * 2 * 2 * 256 * 2
                or not 0 < float(match[2]) <= float(pf_ms)):
            raise ValueError("incomplete attention warmup")
        print(f"{path.name}  warmed {int(match[1]) / 2**20:.1f} MiB of attention K/V in {match[2]} ms")
    if warm_seed_slots:
        warmed = re.findall(
            r"^\[q4h_hybrid_pf\] warm seed slots=(\d+) bytes=(\d+) elapsed=([\d.]+) ms$", metrics, re.M)
        seeded = re.findall(r"^\[q4h_hybrid_pf\] seeded ([\d.]+) MiB of decode experts", metrics, re.M)
        if (len(warmed) != 1 or len(seeded) != 1 or int(warmed[0][0]) != warm_seed_slots
                or not 0 < int(warmed[0][1]) <= (float(seeded[0]) + .05) * 1048576
                or float(warmed[0][2]) <= 0):
            raise ValueError("missing or inconsistent seed warmup")
        print(f"{path.name}  warmed up to {warm_seed_slots} slots per layer  "
              f"{int(warmed[0][1]) / 1048576:.1f} MiB in {warmed[0][2]} ms")
    # Direct routing bypasses CPU cache lookups. A low WORK byte count in
    # the mapped case excludes faults, so report projection accesses separately.
    direct = re.search(
        r"^\[q4h_m4\] MTP direct drafts=(\d+) routed_MB=([\d.]+) "
        r"\(logical projection accesses\)\n\Z", teardown, re.M)
    if draft_weights or direct:
        mapped = re.search(
            r"^\[q4h_m4\] MTP direct [\d.]+ MiB GGUF view, 589824 bytes/projection/expert$", metrics, re.M)
        resident = re.search(r"^\[q4h_m4\] MTP resident 432 MiB, 256 experts ready$", metrics, re.M)
        actual = "mapped" if mapped else "resident" if resident else "cached"
        if ((draft_weights and draft_weights != actual) or (mapped and resident)
                or bool(direct) != bool(mapped or resident)):
            raise ValueError("draft weight path did not match the requested mode")
        if direct:
            expected = neural * 8 * 3 * 589824 / 1e6
            if int(direct[1]) != neural or abs(float(direct[2]) - expected) > .0051:
                raise ValueError("draft expert count or projection bytes changed")
            print(f"{path.name}  {actual} draft experts  {neural} direct drafts  "
                  f"{direct[2]} MB logical projection accesses (excludes faults)")
            teardown = teardown[:direct.start()]
    if decode_window_slots:
        record = re.search(
            rf"\n\[q4h_m4\] decode windows slots={decode_window_slots} slices=(\d+) "
            r"buffers=(\d+) declared_MB=([\d.]+) fallbacks=0\n"
            r"(?:\[q4h_m4\] [^\n]+\n)*\Z", teardown)
        if not record:
            raise ValueError("missing decode window totals or unexpected fallback")
        # Each cached layer uses one slice or separate hit and miss slices.
        # A route can reference at most one window per selected expert.
        slices, buffers = int(record[1]), int(record[2])
        if (not cache_layers * cycles <= slices <= 2 * cache_layers * cycles or
                not slices <= buffers <= cache_layers * 8 * (drafts + cycles) or float(record[3]) <= 0):
            raise ValueError("inconsistent decode window totals")
        print(f"{path.name}  {decode_window_slots} slots/window  {slices} slices  "
              f"{buffers} buffer declarations covering {record[3]} MB")
        if early_reader is not None:
            early = re.search(
                r"\n\[q4h_m4\] early decode reads batches=(\d+) elapsed=(\d+\.\d+) ms join=(\d+\.\d+) ms\n"
                r"(?:\[q4h_m4\] [^\n]+\n)*\Z", teardown)
            if not early or teardown.count("[q4h_m4] early decode reads ") != 1:
                raise ValueError("missing or duplicate early decode reads")
            batches, elapsed_ms, join_ms = int(early[1]), float(early[2]), float(early[3])
            misses = int(row("trunk misses", r"METAL/CYC .*decode_misses trunk=(\d+) draft=\d+$"))
            trunk_ms = float(row("trunk reads", r"READS/CYC .*?trunk_ms=(\d+\.\d+) "))
            if (not 0 < batches <= min(40 * cycles, misses)
                    or abs(trunk_ms * cycles - elapsed_ms) > .0051 + .00051 * cycles
                    or not 0 < elapsed_ms <= float(dec_ms) + .055 or join_ms > float(dec_ms) + .055):
                raise ValueError("inconsistent early decode reads")
            print(f"{path.name}  early reads {batches} batches  {elapsed_ms} ms  join {join_ms} ms")
            tag = "[q4h_m4] Metal IO "
            if early_reader == "metal":
                lines = [line for line in metrics.splitlines() if line.startswith(tag)]
                io = len(lines) == 1 and re.fullmatch(
                    re.escape(tag) + r"batches=(\d+) experts=(\d+) bytes=(\d+) errors=0", lines[0])
                trunk_mb = float(row("trunk bytes", r"READS/CYC trunk_MB=(\d+\.\d+) "))
                if (not io or int(io[1]) != batches or int(io[2]) != misses or not int(io[3])
                        or abs(trunk_mb * cycles - int(io[3]) / 1e6) > .00051 * cycles
                        or join_ms > elapsed_ms + .01):
                    raise ValueError("missing or inconsistent Metal IO counts")
                print(f"{path.name}  Metal IO {misses} experts  {io[3]} bytes")
            elif tag in metrics:
                raise ValueError("unexpected Metal IO in pread control")
        if hot_expert_slots is not None:
            setup = "[q4h_m4] expert residency "
            done = "[q4h_m4] hot windows "
            request = re.search(r"^" + re.escape(setup) +
                                r"views=(\d+) bytes=(\d+) cap=(\d+) setup=(\d+\.\d+) ms$", metrics, re.M)
            usage = re.search(r"^" + re.escape(done) +
                              r"slots=(\d+)(?: layers=(\d+))? references=(\d+)/(\d+)$", metrics, re.M)
            if (not request or not usage or metrics.count(setup) != 1 or metrics.count(done) != 1
                    or "[q4h_m4] decode residency " in metrics
                    or int(request[1]) != hot_expert_slots * hot_expert_layers
                    or not 0 < int(request[2]) <= int(request[3]) <= 512 * 2**20
                    or not 0 < float(request[4]) <= float(pf_ms) + .055
                    or int(usage[1]) != hot_expert_slots or int(usage[2] or 40) != hot_expert_layers
                    or int(usage[4]) != buffers or not 0 < int(usage[3]) <= min(buffers, cycles * int(request[1]))
                    or not request.start() < metrics.index("[RUN1_COLD] prefill:")
                    < metrics.rfind("[RUN1_COLD] CYCLE ") < usage.start() < metrics.index("[RUN1_COLD] DECODE ")):
                raise ValueError("inconsistent expert residency or early release")
            print(f"{path.name}  expert residency requested {int(request[2]) / 2**20:.1f} MiB  "
                  f"{usage[3]}/{buffers} references to those windows")
        elif "[q4h_m4] expert residency " in metrics or "[q4h_m4] hot windows " in metrics:
            raise ValueError("unexpected expert residency in window control")
    if require_gdn_batch:
        # Both passes pack and consume every complete p128 block on 30
        # layers. Per pass, the first two inputs each pack once. The other
        # 28 inputs and all 30 outputs each have three tiled dispatches.
        batches = 2 * (2 + (28 + 30) * 3)
        blocks = (8960 // 128 + 8887 // 128) * 30 * 2
        if ("step_cap=8960 seq_pf=1" not in metrics or not re.search(
                rf"\n\[q4h_m4\] GDN surface batches={batches} blocks={blocks}\n"
                r"(?:\[q4h_m4\] [^\n]+\n)*\Z", teardown)):
            raise ValueError("missing or incomplete GDN surface batches")
        print(f"{path.name}  GDN {blocks} surface transfers in {batches} dispatches")
    if require_nax_decode:
        record = re.search(
            r"\n\[q4h_m4\] NAX split decode calls=(\d+) token_layers=(\d+)\n"
            r"(?:\[q4h_m4\] [^\n]+\n)*\Z", teardown)
        if not record or teardown.count("[q4h_m4] NAX split decode ") != 1:
            raise ValueError("missing NAX split decode totals")
        calls, rows = map(int, record.groups())
        # Ten attention layers per verification cycle. One- and two-row
        # batches stay on SIMD, so only the larger cycles count here.
        omitted = cycles - calls // 10
        other_rows = drafts + cycles - rows // 10
        if (not calls or calls % 10 or rows % 10 or not 3 * calls <= rows <= (mtp + 1) * calls
                or not 0 <= omitted <= other_rows <= 2 * omitted):
            raise ValueError("inconsistent NAX split decode totals")
        print(f"{path.name}  NAX split decode {calls} calls over {rows} token-layers")
        if norm_tag in output:
            batches = [int(n) for n in re.findall(r"^\[q4h_m4\] verify host rows=(\d+) ", metrics, re.M)]
            active = [n for n in batches if n >= 3]
            if batches and (calls != 10 * len(active) or rows != 10 * sum(active)):
                raise ValueError("NAX norm64 verification counts disagree with Metal rows")
            norm = re.search(
                r"\n\[q4h_m4\] NAX norm64 mask=([123]) prefill_calls=(\d+) prefill_rows=(\d+) "
                r"verify_calls=(\d+) verify_rows=(\d+)\n(?:\[q4h_m4\] [^\n]+\n)*\Z", teardown)
            if not norm or output.count(norm_tag) != 1:
                raise ValueError("missing or duplicate NAX norm64 totals")
            mask, pf_count, pf_rows, count, total = map(int, norm.groups())
            # Ten attention layers over the 8,960 and 8,887 prefill rows.
            expected_pf = (20, 178470) if mask & 1 else (0, 0)
            expected_verify = (calls, rows) if mask & 2 else (0, 0)
            if (norm64 not in (None, mask) or "step_cap=8960 seq_pf=1" not in metrics
                    or (pf_count, pf_rows) != expected_pf or (count, total) != expected_verify):
                raise ValueError("inconsistent NAX norm64 mode, calls or rows")
            print(f"{path.name}  NAX norm64 mask={mask}  {pf_count} prefill and {count} verification calls")
    if need_shared:
        # Six tiles over two passes, six p512 calls or one p3072 per tile.
        # The last QSA layer is not tiled.
        stream = re.findall(r"^\[ANE_SH\] cumulative p(\d+) calls=(\d+) join=[\d.]+ ms$", metrics, re.M)
        if len(stream) != 2 or stream[0][0] != stream[1][0] or stream[0][0] not in ("512", "3072"):
            raise ValueError("expected two ANE shared-expert passes with a fixed block size")
        block = int(stream[0][0])
        if shared_block and block != shared_block:
            raise ValueError(f"expected p{shared_block}, found p{block}")
        calls = [count for _, count in stream]
        per_layer = 6 * (3072 // block)
        layers = shared_layers or (39 if int(pf_calls) == 4320 + 39 * per_layer else 30)
        blocks = per_layer * layers
        rows = 17847 * layers
        if (calls != [str(blocks // 2), str(blocks)] or int(pf_calls) != 4320 + blocks
                or "NAX prefill attention keys=" not in metrics
                or "step_cap=8960 seq_pf=1" not in metrics or "nax=1" not in metrics
                or "[ANE_SH] Prefill fell back" in metrics):
            raise ValueError(f"expected two p{block} passes over {layers} shared experts and NAX prefill")
        # The first 8,960 rows are aligned. Only the second 8,887 rows
        # have an incomplete tile, once per attention layer.
        tail_rows = 10 * (55 + 128 * (kv_tail_tiles or 0))
        match = re.search(
            rf"\n\[q4h_m4\] ANE shared prefill tiles={6 * layers} p{block}_calls={blocks} token_layers={rows}\n"
            rf"(\[q4h_m4\] Accelerate KV tail calls=20 token_layers={tail_rows} convert\+gemm=(\d+\.\d+) ms"
            r"(?: prepare_k=(\d+\.\d+) ms prefix_wait=(\d+\.\d+) ms"
            r"(?: projection_gpu=(\d+\.\d+) ms gap=(\d+\.\d+) ms samples=(\d+))?)?\n)?"
            # One PLE projection per prefill pass and one per verification batch.
            rf"\[q4h_m4\] Accelerate PLE calls={2 + cycles} gemm=[\d.]+ ms join=[\d.]+ ms\n\Z", teardown)
        if not match or (require_hybrid_prefill and not match[1]):
            raise ValueError("missing ANE shared-expert or Accelerate tail totals")
        if match[3] is not None:
            if not 0 < float(match[3]) <= float(match[2]) or float(match[4]) > float(pf_ms):
                raise ValueError("inconsistent Accelerate tail timing")
            print(f"{path.name}  K preparation {match[3]} ms of {match[2]} ms conversion and SGEMM  "
                  f"prefix wait {match[4]} ms")
        if kv_tail_tiles is not None and match[5] is None:
            raise ValueError("missing Accelerate projection timing")
        if match[5] is not None:
            gpu, gap, samples = float(match[5]), float(match[6]), int(match[7])
            if (samples > 10 or gpu + gap > float(pf_ms) + .061
                    or (samples == 0 and gpu + gap > 0) or (samples and gpu == 0)):
                raise ValueError("inconsistent Accelerate projection timing")
            print(f"{path.name}  GPU projections {gpu} ms  gap to tail copy {gap} ms  samples {samples}/10")
        tail = f"Accelerate KV {tail_rows} token-layers" if match[1] else "NAX KV"
        print(f"{path.name}  ANE shared experts p{block} {rows} token-layers  NAX active  {tail}")
    cycle_summary = ""
    # The app prints cycle timings even when detailed profiling is off.
    # Keep the first cycle in the throughput calculation, including cold stalls.
    decode_line = row("decode summary", r"DECODE (.*)$")
    timings = None
    if "first_cyc=" in decode_line:
        match = re.search(r"med_cyc=([\d.]+) ms.*?first_cyc=([\d.]+) ms max_cyc=([\d.]+) ms", decode_line)
        if not match:
            raise ValueError("incomplete cycle timing summary")
        median, first_ms, maximum = timings = tuple(map(float, match.groups()))
        if not (0 < min(median, first_ms) <= max(median, first_ms) <= maximum <= float(dec_ms)):
            raise ValueError("invalid cycle timing summary")
        cycle_summary = f"  first cycle {first_ms:.1f} ms"
    counters = re.findall(r"^\[RUN1_COLD\] TASK (.*)$", metrics, re.MULTILINE)
    if counters:
        if len(counters) != 2:
            raise ValueError("expected one TASK record per stage")
        for stage, line in zip(("prefill", "decode"), counters):
            if line == f"{stage} unavailable":
                continue
            if not re.fullmatch(stage + r" interrupt_wakeups=(?:\d+|n/a) idle_wakeups=(?:\d+|n/a) "
                                r"gpu_raw=(?:[1-9]\d*|n/a) energy_raw=(?:[1-9]\d*|n/a)", line):
                raise ValueError(f"invalid {stage} task counters")
    details = re.findall(r"^\[RUN1_COLD\] CYCLE (.*)$", metrics, re.MULTILINE)
    host = re.findall(r"^\[q4h_m4\] verify host (.*)$", metrics, re.M)
    gpu = re.findall(r"^\[q4h_m4\] timeout gpu (.*)$", metrics, re.M)
    splits = re.findall(r"^\[q4h_m4\] timeout wait (.*)$", metrics, re.M)
    if splits and not gpu:
        raise ValueError("Metal wait split without GPU timestamps")
    if (gpu or require_timeout_gpu) and not host:
        raise ValueError("missing Metal host profile for timeout GPU data")
    if (host or require_verify_host) and not details:
        raise ValueError("missing detailed cycles for Metal host profile")
    if "READS/CYC" in metrics and not details:
        raise ValueError("missing detailed cycles for read accounting")
    if require_draft_index and not details:
        raise ValueError("missing detailed cycles for draft index checks")
    if details:
        rows = [re.fullmatch(r"(\d+) tokens=(\d+) wall=([\d.]+) cpu=([\d.]+) "
                             r"io=([\d.]+) read_MB=([\d.]+) draft=([\d.]+)", line)
                for line in details]
        if len(rows) != cycles or any(not r or int(r[1]) != i or not 1 <= int(r[2]) <= mtp + 1
                                      for i, r in enumerate(rows, start=1)):
            raise ValueError("missing or invalid verification cycle")
        if sum(int(r[2]) for r in rows) != 47:
            raise ValueError("cycle token counts do not sum to 47")
        if require_draft_index:
            calls, visible, selected = verify_draft_index(metrics, rows, neural, accepted - neural_accepted, mtp)
            print(f"{path.name}  draft index {calls} proposals  {selected}/{visible} keys")
        if host or require_verify_host:
            layers = int(row("GDN layers", r"ANE_VERIFY .*?arch=h19p layers=(\d+)/40\b"))
            submit, wait, fallback = verify_host_times(host, rows, drafts, layers, chains, mtp + 1)
            if split_blocks:
                lengths = [int(line.split()[0].split("=")[1]) for line in host]
                if (sum(n > 6 for n in lengths) != split_blocks or sum(max(0, n - 6) for n in lengths) != split_tail
                        or sum(int(r[2]) >= 7 for r in rows) != sixth or sum(int(r[2]) >= 8 for r in rows) != seventh
                        or any(n != sum(int(r[2]) > k for r in rows)
                               for k, n in enumerate(extra_accepts, start=8))):
                    raise ValueError("split verification and Metal rows disagree")
                print(f"{path.name}  MTP{mtp} split {split_blocks} batches, {split_tail} extra ANE rows")
                if dense_record:
                    calls, heads, tokens = map(int, dense_record.groups())
                    wide = [n for n in lengths if n > 8]
                    if (not wide or heads != len(wide) or tokens != sum(wide)
                            or calls != 249 * heads):
                        raise ValueError("NAX dense verification counts disagree with Metal rows")
                    print(f"{path.name}  NAX dense verification {calls} projections, {heads} heads over {tokens} rows")
            if chains:
                count = sum(int(x.split("=")[1].split()[0]) for x in chains)
                print(f"{path.name}  Metal chained {count} expert buffers across {cycles} cycles")
            print(f"{path.name}  Metal host submit {submit:.2f} ms  wait {wait:.2f} ms "
                  f"including {fallback:.2f} ms after timeout")
            if gpu or require_timeout_gpu:
                samples, falls, elapsed = verify_gpu_times(gpu, host)
                if require_timeout_gpu and samples != falls:
                    raise ValueError("missing timeout GPU timestamps")
                print(f"{path.name}  GPU intervals for {samples}/{falls} timeout buffers sum to {elapsed:.2f} ms")
                if splits or require_wait_split:
                    before, inside, after = verify_wait_split(splits, host, gpu)
                    print(f"{path.name}  blocking waits before GPU {before:.2f} ms  "
                          f"inside {inside:.2f} ms  after {after:.2f} ms")
                    if prefixes or require_wait_prefix:
                        prior, kernel, both, other = verify_wait_prefix(prefixes, splits)
                        print(f"{path.name}  wait prefix prior {prior:.2f} ms  kernel {kernel:.2f} ms  "
                              f"both {both:.2f} ms  other {other:.2f} ms")
        # Each cycle is rounded to 0.01 MB and WORK is rounded to 0.001 MB/token.
        if abs(sum(float(r[6]) for r in rows) - 47 * float(mb)) > 0.005 * cycles + 0.024:
            raise ValueError("cycle read totals do not agree with WORK")
        if "READS/CYC" in metrics:
            # WORK includes the PLE gather. Only the expert reads belong in
            # the numerator and denominator of the SSD throughput estimate.
            trunk, t_ms, draft, d_ms, other = map(float, row(
                "read breakdown", r"READS/CYC trunk_MB=([\d.]+) trunk_ms=([\d.]+) "
                r"draft_MB=([\d.]+) draft_ms=([\d.]+) other_MB=([\d.]+)$"))
            io, size, rate = map(float, row(
                "read profile", r"PROFILE/CYC .*?SSD=([\d.]+) \(([\d.]+) MB, ([\d.]+) GB/s\)"))
            # The breakdown rounds to .001, cycles to .01 and profile to .1.
            if (abs((trunk + draft + other) * cycles - 47 * float(mb)) > .0015 * cycles + .024
                    or abs((t_ms + d_ms) * cycles - sum(float(r[5]) for r in rows)) > .0061 * cycles
                    or abs(trunk + draft - size) > .0511 or abs(t_ms + d_ms - io) > .0511
                    or abs(rate * (t_ms + d_ms) - trunk - draft)
                    > .0051 * (t_ms + d_ms) + .0011 * (1 + rate)):
                raise ValueError("inconsistent read accounting")
            print(f"{path.name}  per cycle trunk {trunk} MB in {t_ms} ms  "
                  f"draft {draft} MB in {d_ms} ms  expert reads {rate:.2f} GB/s")
        if sum(float(r[3]) for r in rows) > float(dec_ms) + 0.005 * cycles + 0.051:
            raise ValueError("cycle wall times exceed decode time")
        first = rows[0]
        cycle_summary = f"  first cycle {first[3]} ms ({first[2]} tokens, {first[6]} MB)"
        if timings:
            # Swift takes the upper middle element after sorting. CYCLE rounds
            # to 0.01 ms, while each DECODE statistic rounds to 0.1 ms.
            times = sorted(float(r[3]) for r in rows)
            actual = (times[cycles // 2], float(first[3]), times[-1])
            if any(abs(a - b) > 0.0551 for a, b in zip(timings, actual)):
                raise ValueError("cycle timing summary disagrees with CYCLE records")
    if timings:
        cycle_summary += (f"  median {median:.1f} ms  max {maximum:.1f} ms"
                          f"  first cycle share {100 * first_ms / float(dec_ms):.1f}%")
    prefill = 17847000 / float(pf_ms)
    decode = 47000 / float(dec_ms)
    cpu = (17847 * float(cpu_pf) + 47 * float(cpu_dec)) / 1000
    elapsed = (float(pf_ms) + float(dec_ms)) / 1000
    read_total = float(gb) + 47 * float(mb) / 1000
    start = re.search(r"^OS: .*?thermal=(\w+)", metrics, re.MULTILINE)
    print(f"{path.name}  thermal {start[1] if start else '?'} -> {thermal} -> {end}  "
          f"prefill {prefill:.2f} tok/s  decode {decode:.2f} tok/s  "
          f"ANE calls {pf_calls}+{dec_calls}  elapsed {elapsed:.3f} s  CPU {cpu:.2f} s  "
          f"logical reads {read_total:.2f} GB ({gb} GB + {mb} MB/decoded token)  "
          f"drafts {accepted}/{drafts}{cycle_summary}")
    for line in counters:
        print(f"  task {line}")
    if require_target and (prefill < 700 or decode < 80):
        raise ValueError("throughput below 700 prefill or 80 decode tok/s")
    if require_prefill_target and prefill < 700:
        raise ValueError("prefill throughput below 700 tok/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--require-target", action="store_true", help="require 700 prefill and 80 decode tok/s")
    parser.add_argument("--require-wait-prefix", action="store_true",
                        help="verify timing of earlier GPU work during waits before GPU execution")
    parser.add_argument("--early-reader", choices=("pread", "metal"),
                        help="verify early trunk read batches and the selected reader")
    prediction = parser.add_mutually_exclusive_group()
    parser.add_argument("--parallel-demand", action="store_true", default=None,
                        help="Require read prediction plus concurrent demand fetching")
    parser.add_argument("--hit-pages", type=int, choices=range(7),
                        help="Require a specific expert hit residency mode, or 0 for no probe")
    parser.add_argument("--verify-cols", type=int, choices=(16, 64),
                        help="Require the specified NAX tile width for every wide verification projection")
    parser.add_argument("--demand-fence", action="store_true", default=None,
                        help="require CPU-signaled Metal waits for chained demand reads")
    parser.add_argument("--next-model", choices=("history", "wide", "history12", "wide12", "history_d2", "wide_d2"),
                        help="require learned next-layer reads and one observation per prediction")
    parser.add_argument("--next-distance", type=int, choices=(1, 2),
                        help="require measured completion deadlines at this lookahead distance")
    prediction.add_argument("--next-misses", type=int, choices=range(1, 9),
                            help="check speculative reads for the next layer and their limit")
    prediction.add_argument("--next-hits", type=int, choices=range(1, 25), metavar="1..24",
                            help="check advance declarations of cached experts and their limit")
    parser.add_argument("--require-recent-draft", action="store_true",
                        help="require a proposal changed by the recent prompt window with --draft-prefix")
    parser.add_argument("--consensus-min", type=int, choices=range(3, 17), metavar="3..16",
                        help="verify consensus lookup threshold and neural counts with --draft-prefix")
    parser.add_argument("--require-draft-index", action="store_true",
                        help="check top-2048 proposal counts with Q4H_DUO_VM and Q4H_PROFILE_CYCLES")
    parser.add_argument("--require-discard", action="store_true", help="verify whole-page victim advice")
    parser.add_argument("--require-verb-hint", action="store_true",
                        help="check the separate question-tense tie breaker with --require-recent-draft")
    parser.add_argument("--require-nax-verify", action="store_true",
                        help="require NAX projections and the full output head for every 9..12 row batch")
    parser.add_argument("--mtp", type=int, choices=range(5, 12), default=5,
                        help="expected draft cap, requiring split ANE verification above five")
    parser.add_argument("--gpu-shared", action="store_true", help="require GDN-only ANE calls in decode")
    parser.add_argument("--shared-min-misses", type=int, choices=range(1, 49), metavar="1..48",
                        help="verify per-layer shared ANE calls at the indicated trunk miss threshold")
    parser.add_argument("--followup-hash", help="verify the retained-context follow-up against this token hash")
    parser.add_argument("--require-prefill-target", action="store_true",
                        help="require 700 prefill tok/s while still verifying decode correctness")
    parser.add_argument("--require-wide-qk", action="store_true",
                        help="require 64-key NAX prefill with QK depth 256")
    parser.add_argument("--require-head-order", action="store_true",
                        help="require wide NAX prefill ordered by K/V head, longest window first")
    parser.add_argument("--require-hybrid-prefill", action="store_true",
                        help="require cached ANE shared experts, NAX and Accelerate K/V tail counters")
    parser.add_argument("--shared-layers", type=int, choices=(30, 39),
                        help="check the expected shared layer count with or without the K/V tail")
    parser.add_argument("--shared-block", type=int, choices=(512, 3072),
                        help="check the ANE shared-expert block size and pass totals")
    parser.add_argument("--require-nax-decode", action="store_true",
                        help="cross-check the NAX attention dispatches with verification batches")
    parser.add_argument("--require-gdn-batch", action="store_true",
                        help="require both passes to batch all full p128 GDN surfaces")
    parser.add_argument("--decode-window-slots", type=int, choices=(1, 2, 4, 8),
                        help="require this active expert window size with zero fallbacks")
    parser.add_argument("--draft-weights", choices=("cached", "mapped", "resident"),
                        help="verify the draft weight backend and direct routing totals")
    parser.add_argument("--warm-seed-slots", type=int, choices=range(1, 129), metavar="1..128",
                        help="require a measured warmup of the selected cached experts")
    parser.add_argument("--warm-attention", action="store_true",
                        help="require all ten trunk K/V prefixes to be warmed")
    parser.add_argument("--require-timeout-gpu", action="store_true",
                        help="require GPU intervals for every verification buffer that timed out")
    parser.add_argument("--require-wait-split", action="store_true",
                        help="require every blocking wait to reconcile with the Metal execution interval")
    parser.add_argument("--hot-expert-slots", type=int, choices=range(1, 129), metavar="1..128",
                        help="check the bounded expert residency request and window references")
    parser.add_argument("--hot-expert-layers", type=int, choices=range(1, 41), default=40, metavar="1..40",
                        help="check the number of initial layers in the expert residency request")
    parser.add_argument("--passage-seed", choices=("expand", "rerank"),
                        help="require the matched passage to contribute to all twelve early layers")
    parser.add_argument("--draft-prefix", type=int, choices=(16384, 32768, 73728),
                        help="require the specified draft prefix plus prompt and punctuation rows")
    parser.add_argument("--fp-grid", action="store_true", default=None,
                        help="Require FP16 codebooks for the 108 IQ2 and IQ3 expert projections")
    parser.add_argument("--draft-forms", action="store_true", default=None,
                        help="Require alternate spacing and a shared extra row budget with prefix 16384")
    parser.add_argument("--seed-limit", type=int, choices=range(1, 129), metavar="1..128",
                        help="verify the requested cold seed cap per layer (default 96 with router or passage checks)")
    parser.add_argument("--seed-percent", type=int, choices=range(1, 101), metavar="1..100",
                        help="require the indicated proportional fill with --router-seed")
    parser.add_argument("--router-seed", type=int, choices=range(1, 17), metavar="1..16",
                        help="check the extra slot limit and near-cutoff candidates on all 40 layers")
    parser.add_argument("--require-vacant", action="store_true",
                        help="Check direct speculative reads into unoccupied expert slots")
    parser.add_argument("--draft-miss-cap", type=int, choices=range(1, 8),
                        help="Verify the cold read cap on the draft router after its first eight reads")
    parser.add_argument("--read-window", type=int, choices=(0, 40, 55),
                        help="Check the adaptive D1 read cutoff, or 0 to require the fixed cap")
    parser.add_argument("--seed-lookahead", type=int, choices=range(25), metavar="0..24",
                        help="Check the cap on first-use expert page touches, or 0 to require off")
    parser.add_argument("--diverse-slots", type=int, choices=(0, 144, 160, 192),
                        help="Check the slot capacity at layers 0, 14 and 39 (0 for the original layout)")
    parser.add_argument("--draft-drop-pct", type=int, choices=range(1, 51), metavar="1..50",
                        help="Check the maximum percentage of draft router weight replaced per token")
    parser.add_argument("--mtp-seed", type=int, choices=range(1, 129), metavar="1..128",
                        help="require prompt-ranked draft weights and include preload bytes in the check")
    parser.add_argument("--require-tail-seed", action="store_true",
                        help="require deferred final layers and a complete fill before decode")
    parser.add_argument("--retain-tail", type=int, choices=(0, 1, 2),
                        help="verify how many complete final expert layers were reused from prefill")
    parser.add_argument("--projection-views", action="store_true", default=None,
                        help="require selected projection views on every retained layer and pass")
    parser.add_argument("--require-aligned-reads", action="store_true",
                        help="check all three staged reads per main-model miss, including padding")
    parser.add_argument("--shared-worker", type=int, choices=(0, 1),
                        help="check shared ANE worker selection, waits and decode call totals")
    parser.add_argument("--decode-gdn-layers", type=int, choices=(1, 3, 6),
                        help="check the resident GDN mask, Metal layers and all shared calls")
    parser.add_argument("--require-gpu-chain", action="store_true",
                        help="require GPU shared experts and verify chained submissions on every batch")
    parser.add_argument("--require-verify-host", action="store_true",
                        help="cross-check host submission and completion times on all verifier batches")
    parser.add_argument("--require-decode-residency", action="store_true",
                        help="check the Metal residency request and reject early release")
    parser.add_argument("--kv-tail-tiles", type=int, choices=range(17), metavar="0..16",
                        help="require this many full Accelerate tiles before the partial K/V tile")
    parser.add_argument("--power", action="store_true",
                        help="also read <log stem>-ProcessSubsystemPowerImpact.xml beside each log")
    parser.add_argument("--norm64", type=int, choices=(0, 1, 2, 3),
                        help="Require 64-key normalization in neither stage (0), prefill (1), decode (2) or both (3)")
    args = parser.parse_args()
    failed = False
    for path in args.logs:
        try:
            check(path, args.require_target, args.require_hybrid_prefill, args.shared_layers,
                  args.shared_block, args.require_nax_decode, args.require_gdn_batch,
                  args.decode_window_slots, args.require_prefill_target, args.require_wide_qk,
                  args.draft_weights, args.warm_seed_slots, args.require_aligned_reads,
                  args.shared_worker, args.require_head_order, args.decode_gdn_layers, args.require_verify_host,
                  args.require_decode_residency, args.kv_tail_tiles, args.passage_seed, args.draft_prefix,
                  args.router_seed, args.warm_attention, args.require_timeout_gpu, args.require_draft_index,
                  args.followup_hash, args.require_discard, args.gpu_shared, args.require_tail_seed,
                  args.mtp_seed, args.require_wait_split, args.hot_expert_slots, args.hot_expert_layers,
                  args.require_recent_draft, args.consensus_min, args.early_reader,
                  args.next_misses, args.next_hits, args.seed_limit, args.seed_percent, args.require_wait_prefix,
                  args.shared_min_misses, args.require_gpu_chain, args.next_model, args.mtp,
                  args.require_verb_hint, args.require_nax_verify, args.next_distance, args.draft_miss_cap,
                  args.require_vacant, args.retain_tail, args.projection_views, args.parallel_demand, args.norm64,
                  args.draft_drop_pct, args.diverse_slots, args.seed_lookahead, args.draft_forms, args.fp_grid,
                  args.read_window, args.demand_fence, args.hit_pages, args.verify_cols)
            if args.power:
                power_impact(path.with_name(path.stem + "-ProcessSubsystemPowerImpact.xml"))
        except (OSError, ValueError, ET.ParseError) as exc:
            print(f"{path.name} failed — {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
