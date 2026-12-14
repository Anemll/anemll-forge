"""Run or verify one 17,847-token read-ahead benchmark on a configured Duo."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from capture import BONDED, BUNDLE

LEARNED = ("history", "wide", "history12", "wide12", "history_d2", "wide_d2")
POLICIES = ("none", "margin", *LEARNED)
# Q4H_CACHE_MIB overrides the expert cache size for sweeps (default 4160).
CACHE_MIB = os.environ.get("Q4H_CACHE_MIB", "4160")
# Q4H_N_GEN and Q4H_RUNS lengthen the reply or repeat it warm; the strict verifier only accepts the defaults.
N_GEN = os.environ.get("Q4H_N_GEN", "48")
RUNS = os.environ.get("Q4H_RUNS", "1")


def settings(policy, verb_hint=False, nax_verify=False, match_slots=False, read_cap=3, distance=None,
             poll_lead_us=0, draft_miss_cap=None, vacant=False, resident_draft=False, retain_tail=0,
             projection_views=False, parallel_demand=False, seed_limit=96, norm64=0, draft_drop_pct=None,
             diverse_slots=0, gpu_chain=False, seed_lookahead=0, draft_prefix=32768, draft_forms=False,
             fp_grid=False, read_window=0, demand_fence=False, hit_pages=0, verify_cols=None,
             preempt=0, preempt_chunk_kb=128, preempt_workers=6, preempt_iopol=2):
    if policy not in POLICIES:
        raise ValueError(f"Unsupported policy {policy}")
    env = {**BONDED, "Q4H_PROFILE_CYCLES": "1", "Q4H_DEBUG_MEM": "1", "Q4H_PROFILE_SH": "1"}
    if type(hit_pages) is not int or hit_pages not in range(7):
        raise ValueError("Expected hit pages mode 0 through 6")
    if hit_pages:
        if (policy not in LEARNED or not parallel_demand or not gpu_chain or
                demand_fence or vacant or retain_tail or seed_lookahead):
            raise ValueError("The hit pages test needs a learned GPU chain with parallel demand and ordinary slots")
        env["Q4H_HIT_PAGES"] = str(hit_pages)
    if demand_fence:
        if policy not in LEARNED or not parallel_demand or not gpu_chain:
            raise ValueError("The demand fence needs learned reads, parallel demand and a GPU chain")
        env["Q4H_DEMAND_FENCE"] = "1"
    if fp_grid:
        env["Q4H_MOE_FP_GRID"] = "1"
    if type(read_window) is not int or read_window not in (0, 40, 55):
        raise ValueError("Expected a read window cutoff of 40 or 55, or zero to disable")
    if read_window:
        if policy != "wide" or distance == 2 or read_cap != 8 or not parallel_demand or retain_tail:
            raise ValueError("The read window requires wide D1 with eight parallel reads and no retained tail")
        env["Q4H_NEXT_WINDOW"] = str(read_window)
    if type(draft_prefix) is not int or draft_prefix not in (16384, 32768, 73728):
        raise ValueError("Unsupported draft vocabulary prefix")
    if draft_prefix != 32768:
        env["Q4H_DRAFT_PREFIX"] = str(draft_prefix)
    if draft_forms:
        if draft_prefix != 16384:
            raise ValueError("Draft forms require --draft-prefix 16384")
        env["Q4H_DRAFT_FORMS"] = "1"
    if not 1 <= read_cap <= 8 or distance not in (None, 1, 2):
        raise ValueError("Expected one to eight reads and one or two layers of lookahead")
    if policy == "none" and (read_cap != 3 or distance is not None):
        raise ValueError("Select an active policy before setting a read cap or lookahead distance")
    if policy.endswith("_d2") and distance != 2:
        raise ValueError("Dedicated D2 weights require --distance 2")
    if not isinstance(seed_limit, int) or isinstance(seed_limit, bool) or not 1 <= seed_limit <= 128:
        raise ValueError("Expected a cold cache seed limit between 1 and 128")
    if seed_limit != 96:
        env["Q4H_PREFILL_SEED"] = str(seed_limit)
    if type(diverse_slots) is not int or diverse_slots not in (0, 144, 160, 192):
        raise ValueError("Choose 144, 160 or 192 diverse slots, or 0 for the original layout")
    if diverse_slots:
        if retain_tail:
            raise ValueError("The diverse cache cannot retain separate tail layers")
        env["Q4H_DIVERSE_SLOTS"] = str(diverse_slots)
    if type(norm64) is not int or norm64 not in range(4):
        raise ValueError("Expected a norm64 stage mask from 0 to 3")
    if norm64:
        env["Q4H_QSA_NORM64"] = str(norm64)
    if draft_drop_pct is not None:
        if type(draft_drop_pct) is not int or not 1 <= draft_drop_pct <= 50:
            raise ValueError("Expected a draft weight limit between 1 and 50 percent")
        if draft_miss_cap is not None or resident_draft:
            raise ValueError("Draft weight limit requires ordinary cached draft experts without a miss cap")
        env["Q4H_MTP_DROP_PCT"] = str(draft_drop_pct)
    if parallel_demand:
        if policy not in LEARNED:
            raise ValueError("Parallel demand reads require a learned predictor")
        env["Q4H_NEXT_OVERLAP"] = "1"
    if gpu_chain:
        env["Q4H_CHAIN_GPU_TRUNK"] = "1"
    if type(seed_lookahead) is not int or not 0 <= seed_lookahead <= 24:
        raise ValueError("Expected a seed lookahead limit from 0 to 24")
    if seed_lookahead:
        if policy not in LEARNED or distance == 2 or retain_tail:
            raise ValueError("Seed lookahead requires one-layer learned reads without a retained tail")
        env["Q4H_SEED_LOOKAHEAD"] = str(seed_lookahead)
    if retain_tail not in (0, 1, 2):
        raise ValueError("Expected zero, one or two retained expert layers")
    if projection_views:
        if not retain_tail:
            raise ValueError("Projection views require a retained expert layer")
        env["Q4H_RETAIN_EXPERT_VIEWS"] = "1"
    if retain_tail:
        env["Q4H_RETAIN_EXPERT_TAIL"] = str(retain_tail)
    if vacant:
        if distance == 2 or policy == "none":
            raise ValueError("Direct slot placement requires one-layer prediction")
        env["Q4H_NEXT_VACANT"] = "1"
    if resident_draft:
        if draft_miss_cap is not None:
            raise ValueError("A resident draft has no misses to cap")
        env["Q4H_MTP_DIRECT"] = "2"
    if not 0 <= poll_lead_us <= 500:
        raise ValueError("Polling delay must be between zero and 500 microseconds")
    if poll_lead_us:
        env["Q4H_POLL_LEAD_US"] = str(poll_lead_us)
    if draft_miss_cap is not None:
        if not 1 <= draft_miss_cap < 8:
            raise ValueError("Draft miss cap must be between one and seven")
        env["Q4H_MTP_MISS_CAP"] = str(draft_miss_cap)
    if policy != "none":
        env["Q4H_NEXT_MISSES"] = str(read_cap)
        env["Q4H_NEXT_DISTANCE"] = str(distance or 1)
    if preempt:
        if policy == "none":
            raise ValueError("Preemptible speculative I/O requires an active read policy")
        if preempt not in (1, 2):
            raise ValueError("Expected preempt mode 1 (pause/resume) or 2 (abort)")
        env["Q4H_NEXT_PREEMPT"] = str(preempt)
        env["Q4H_NEXT_CHUNK_KB"] = str(preempt_chunk_kb)
        env["Q4H_NEXT_WORKERS"] = str(preempt_workers)
        env["Q4H_NEXT_IOPOL"] = str(preempt_iopol)
    if policy in LEARNED:
        env["Q4H_NEXT_MODEL"] = policy
    if verb_hint:
        env["Q4H_DRAFT_VERB"] = "1"
    if nax_verify:
        env["Q4H_NAX_VERIFY"] = "1"
    if verify_cols is not None:
        if not nax_verify or type(verify_cols) is not int or verify_cols not in (16, 64):
            raise ValueError("Verification columns require --nax-verify and a width of 16 or 64")
        env["Q4H_NAX_VERIFY_COLS"] = str(verify_cols)
    if match_slots:
        env["Q4H_VERIFY_ROWS"] = "12"
    return env


def launch(device, policy, log, mtp=5, verb_hint=False, nax_verify=False, match_slots=False,
           read_cap=3, distance=None, poll_lead_us=0, draft_miss_cap=None, vacant=False, resident_draft=False,
           retain_tail=0, projection_views=False, parallel_demand=False, seed_limit=96, norm64=0,
           draft_drop_pct=None, diverse_slots=0, gpu_chain=False, seed_lookahead=0, draft_prefix=32768,
           draft_forms=False, fp_grid=False, read_window=0, demand_fence=False, hit_pages=0, verify_cols=None,
           preempt=0, preempt_chunk_kb=128, preempt_workers=6, preempt_iopol=2):
    if diverse_slots and mtp != 11:
        raise ValueError("The diverse cache requires MTP11")
    cmd = ["xcrun", "devicectl", "device", "process", "launch", "--device", device,
           "--terminate-existing", "--console", "--environment-variables",
           # Q4H_EXTRA_ENV holds a JSON object of additional experiment switches.
           json.dumps({**settings(policy, verb_hint, nax_verify, match_slots, read_cap, distance,
                               poll_lead_us, draft_miss_cap, vacant, resident_draft, retain_tail, projection_views,
                               parallel_demand, seed_limit, norm64, draft_drop_pct, diverse_slots, gpu_chain,
                               seed_lookahead, draft_prefix, draft_forms, fp_grid, read_window, demand_fence,
                               hit_pages, verify_cols, preempt, preempt_chunk_kb, preempt_workers, preempt_iopol),
                       **json.loads(os.environ.get("Q4H_EXTRA_ENV", "{}"))}),
           "--timeout", os.environ.get("Q4H_TIMEOUT", "160"), BUNDLE, "--", "-hybrid_full",
           "-max_ctx", "32768", "-moe_cache_mib", CACHE_MIB, "-prompt", os.environ.get("Q4H_PROMPT", "prefill18k"),
           "-n_gen", N_GEN, "-runs", RUNS, "-long_prefill", "duoRetrieval",
           "-ane_shexp", "0", "-ane_mask", "0x1", "-mtp", str(mtp),
           *os.environ.get("Q4H_EXTRA_ARGS", "").split(), "-autoexit"]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x") as stream:
        subprocess.run(cmd, env={**os.environ, **BONDED}, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def verify(log, policy, require_target=False, mtp=5, verb_hint=False, nax_verify=False, match_slots=False,
           read_cap=3, distance=None, poll_lead_us=0, draft_miss_cap=None, vacant=False, resident_draft=False,
           retain_tail=0, projection_views=False, parallel_demand=False, seed_limit=96, norm64=0,
           draft_drop_pct=None, diverse_slots=0, gpu_chain=False, seed_lookahead=0, draft_prefix=32768,
           draft_forms=False, fp_grid=False, read_window=0, demand_fence=False, hit_pages=0, verify_cols=None,
           preempt=0, preempt_chunk_kb=128, preempt_workers=6, preempt_iopol=2):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios_qwen4_verify"))
    from verify_duo_benchmark import check
    text = log.read_text()
    if (f"moe_cache={CACHE_MIB} MiB max_ctx=32768" not in text or "Duo Accelerate tail profile" not in text
            or "route trace batches=" in text
            or "proportional seed percent=" in text or "[q4h_m4] next hits " in text):
        raise ValueError("Wrong device profile or incompatible diagnostics")
    if ("[q4h_m4] verify chain " in text) != gpu_chain:
        raise ValueError("Wrong Metal chain setting")
    if ("NAX verify dense " in text) != nax_verify or "CHECKPOINT_TEST" in text:
        raise ValueError("Wrong dense kernel or diagnostic binary")
    if ("[q4h_m4] draft router " in text) != (draft_miss_cap is not None or draft_drop_pct is not None):
        raise ValueError("Wrong draft router policy")
    if ("[q4h_m4] vacant slots " in text) != vacant:
        raise ValueError("Wrong vacant slot policy")
    if resident_draft and ("prefill_read_GB=20.631 " not in text
                           or not re.search(r"decode_misses trunk=\d+ draft=0$", text, re.M)
                           or "draft_MB=0.000 draft_ms=0.000 " not in text):
        raise ValueError("Resident draft load or decode reads missing or inconsistent")
    expected = (mtp + 1) * 8 if mtp > 7 else 96 if match_slots else None
    floors = re.findall(r"^\[q4h\] verification floor=(\d+) slots per layer$", text, re.M)
    if floors != ([str(expected)] if expected else []):
        raise ValueError("Wrong verification slot floor")
    env = settings(policy, nax_verify=nax_verify, verify_cols=verify_cols,
                   read_cap=read_cap, distance=distance, poll_lead_us=poll_lead_us,
                   draft_miss_cap=draft_miss_cap, vacant=vacant, resident_draft=resident_draft,
                   retain_tail=retain_tail, projection_views=projection_views, parallel_demand=parallel_demand,
                   seed_limit=seed_limit, norm64=norm64, draft_drop_pct=draft_drop_pct,
                   diverse_slots=diverse_slots, gpu_chain=gpu_chain, seed_lookahead=seed_lookahead,
                   draft_prefix=draft_prefix, draft_forms=draft_forms, fp_grid=fp_grid, read_window=read_window,
                   demand_fence=demand_fence, hit_pages=hit_pages)
    delays = re.findall(r"^\[q4h_m4\] poll lead_us=(\d+) waits=(\d+)$", text, re.M)
    if poll_lead_us:
        if len(delays) != 1 or int(delays[0][0]) != poll_lead_us or not int(delays[0][1]):
            raise ValueError("Wrong or missing initial polling delay")
    elif "poll lead_us=" in text:
        raise ValueError("Unexpected initial polling delay")
    if "read deadlines " in text and distance is None:
        distance = 1  # archived logs predate the deadline counter
    if (("next reads cap=" in text) != ("Q4H_NEXT_MISSES" in env)
            or ("history model wide=" in text) != ("Q4H_NEXT_MODEL" in env)):
        raise ValueError(f"Expected read policy {policy}")
    check(log, require_target, mtp=mtp, require_verb_hint=verb_hint, next_model=env.get("Q4H_NEXT_MODEL"),
          next_misses=read_cap if policy != "none" else None, next_distance=distance, require_hybrid_prefill=True,
          shared_block=3072, shared_layers=30, require_nax_decode=True, require_gdn_batch=True,
          decode_gdn_layers=1, require_head_order=True, require_verify_host=True,
          require_wait_split=True, kv_tail_tiles=0, draft_prefix=draft_prefix, router_seed=4,
          passage_seed="rerank", draft_weights="resident" if resident_draft else "cached",
          decode_window_slots=1, gpu_shared=True, require_vacant=vacant,
          require_recent_draft=True, consensus_min=3, seed_limit=seed_limit, require_wait_prefix=True,
          require_nax_verify=nax_verify, draft_miss_cap=draft_miss_cap, retain_tail=retain_tail,
          projection_views=projection_views, parallel_demand=parallel_demand, norm64=norm64,
          draft_drop_pct=draft_drop_pct, diverse_slots=diverse_slots, require_gpu_chain=gpu_chain,
          seed_lookahead=seed_lookahead, draft_forms=draft_forms, fp_grid=fp_grid, read_window=read_window,
          demand_fence=demand_fence, hit_pages=hit_pages, verify_cols=(verify_cols or 64) if nax_verify else None)
    for line in re.findall(r"^\[q4h_m4\] (?:history model|next reads|read deadlines|preempt reads) .+$", text, re.M):
        print(line)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@",
                                  epilog="Use @duo013.args in place of policy and tuning flags "
                                         "to reproduce the 0.1.3 Duo reference run.")
    cli.add_argument("policy", choices=POLICIES)
    cli.add_argument("log", type=Path, help="New log for --device, existing log for offline checks")
    cli.add_argument("--device", help="Launch the benchmark, terminating any running app instance")
    cli.add_argument("--require-target", action="store_true", help="Also enforce 700/80 tok/s")
    cli.add_argument("--passes", action="store_true", help="Print per-pass memory and timeout counters")
    cli.add_argument("--read-cap", type=int, choices=range(1, 9), default=3, help="Maximum early reads per layer")
    cli.add_argument("--distance", type=int, choices=(1, 2), help="Layers ahead, require measured deadlines")
    cli.add_argument("--poll-lead-us", type=int, default=0, help="Initial sleep before polling (0–500 μs)")
    cli.add_argument("--mtp", type=int, choices=range(5, 12), default=5, help="Draft cap for verification")
    cli.add_argument("--vacant", action="store_true", help="Stage predictions in unoccupied cache slots")
    cli.add_argument("--parallel-demand", action="store_true", help="Overlap missing expert reads and GPU preparation")
    cli.add_argument("--read-window", type=int, choices=(0, 40, 55), default=0,
                     help="Limit D1 reads using observed time and bandwidth, with a 40 or 55 percent cutoff")
    cli.add_argument("--seed-lookahead", type=int, choices=range(25), default=0, metavar="0..24",
                     help="Touch pages of predicted first-use cached experts one layer early")
    cli.add_argument("--hit-pages", type=int, choices=range(7), default=0,
                     help="Probe all pages (1/2) or one per hit (3/4). Modes 2 and 4 warm cold hits. "
                          "Restrict 4 to layers 0–17 from pass three (5) or after a 5 ms stall (6).")
    cli.add_argument("--demand-fence", action="store_true",
                     help="submit the chained expert buffer before the demand worker joins, gated by a shared event")
    cli.add_argument("--gpu-chain", action="store_true",
                     help="Submit the expert tail and next GPU trunk together during verification")
    cli.add_argument("--norm64", type=int, choices=(0, 1, 2, 3), default=0,
                     help="64-key NAX normalization for prefill (1), decode (2), both (3), or neither (0)")
    cli.add_argument("--seed-limit", type=int, default=96, metavar="1..128",
                     help="Cold prefill seed cap per layer, leaving cache capacity fixed (default 96)")
    cli.add_argument("--diverse-slots", type=int, choices=(0, 144, 160, 192), default=0,
                     help="Redistribute slots to layers 0, 14 and 39, seeding up to their capacity")
    cli.add_argument("--resident-draft", action="store_true", help="Load all draft experts at prefill")
    cli.add_argument("--draft-prefix", type=int, choices=(16384, 32768, 73728), default=32768,
                     help="Cached draft vocabulary rows before adding prompt and punctuation rows")
    cli.add_argument("--fp-grid", action="store_true",
                     help="Expand IQ2 and IQ3 lookup tables to half precision at Metal compile time")
    cli.add_argument("--draft-forms", action="store_true",
                     help="Include word spacing variants and fill spare rows with punctuation at prefix 16384")
    cli.add_argument("--retain-tail", type=int, choices=(0, 1, 2), default=0,
                     help="Keep complete final expert layers from prefill for direct Metal access")
    cli.add_argument("--projection-views", action="store_true",
                     help="Expose only selected projections of the retained layers to Metal")
    cli.add_argument("--draft-miss-cap", type=int, choices=range(1, 8),
                     help="Limit cold reads per neural proposal after the first step")
    cli.add_argument("--draft-drop-pct", type=int, choices=range(1, 51), metavar="1..50",
                     help="Replace weak missing draft experts within a percentage of original top-eight weight")
    cli.add_argument("--nax-verify", action="store_true", help="Use 16-row NAX projections on batches over eight")
    cli.add_argument("--verify-cols", type=int, choices=(16, 64),
                     help="Output columns per NAX verification tile (default 64)")
    cli.add_argument("--match-slots", action="store_true", help="Give a narrow control the MTP11 slot floor")
    cli.add_argument("--verb-hint", action="store_true", help="Require a question-tense substitution")
    cli.add_argument("--preempt", type=int, choices=(0, 1, 2), default=0,
                     help="Preemptible chunked speculative I/O: 0=off, 1=pause/resume D2, 2=abort D2")
    cli.add_argument("--preempt-chunk-kb", type=int, default=128,
                     help="Speculative pread chunk size in KiB when --preempt > 0 (default 128)")
    cli.add_argument("--preempt-workers", type=int, choices=range(0, 9), default=6,
                     help="Priority-ordered speculative worker pool size when --preempt > 0 (default 6)")
    cli.add_argument("--preempt-iopol", type=int, choices=(0, 1, 2), default=2,
                     help="Speculative QoS/IOPOL when --preempt > 0: 0=interactive, 1=initiated, 2=utility")
    args = cli.parse_args(argv)
    if args.nax_verify and args.mtp < 8:
        cli.error("--nax-verify needs at least eight proposals")
    if args.match_slots and args.mtp > 7:
        cli.error("--match-slots applies to controls with at most seven proposals")
    options = dict(mtp=args.mtp, verb_hint=args.verb_hint, nax_verify=args.nax_verify,
                   match_slots=args.match_slots, read_cap=args.read_cap, distance=args.distance,
                   poll_lead_us=args.poll_lead_us, draft_miss_cap=args.draft_miss_cap,
                   vacant=args.vacant, resident_draft=args.resident_draft, retain_tail=args.retain_tail,
                   projection_views=args.projection_views, parallel_demand=args.parallel_demand,
                   seed_limit=args.seed_limit, norm64=args.norm64, draft_drop_pct=args.draft_drop_pct,
                   diverse_slots=args.diverse_slots, gpu_chain=args.gpu_chain, seed_lookahead=args.seed_lookahead,
                   draft_prefix=args.draft_prefix, draft_forms=args.draft_forms, fp_grid=args.fp_grid,
                   read_window=args.read_window, demand_fence=args.demand_fence, hit_pages=args.hit_pages,
                   verify_cols=args.verify_cols, preempt=args.preempt, preempt_chunk_kb=args.preempt_chunk_kb,
                   preempt_workers=args.preempt_workers, preempt_iopol=args.preempt_iopol)
    if args.device:
        launch(args.device, args.policy, args.log, **options)
    verify(args.log, args.policy, args.require_target, **options)
    if args.passes:
        from analyze_duo_vm import verification_windows
        text = args.log.read_text()
        rows = verification_windows(text)
        if args.hit_pages:
            from verify_duo_benchmark import verify_hit_pages
            passes = verify_hit_pages(text.split("[RUN1_COLD] TEXT:")[0], args.hit_pages)
            if len(passes) != len(rows):
                raise ValueError("Inconsistent pass counts for hit pages and memory snapshots")
            for row, probe in zip(rows, passes):
                row.update(hit_mode=probe["mode"], hit_scan_ms=probe["scan_ms"], hit_join_ms=probe["join_ms"])
                for field in ("slots", "cold", "pages", "absent", "out", "touched", "before", "inside", "after"):
                    row["hit_" + field] = round(sum(layer[field] for layer in probe["layers"]), 3)
                if args.hit_pages >= 5:
                    row["probed_layers"] = sum(layer["pages"] > 0 for layer in probe["layers"])
                    row["stall_layers"] = sum(layer["inside"] >= 5 for layer in probe["layers"])
                    longest = max((layer["join_ns"] for layer in probe["layers"]), default=0)
                    row["max_hit_join_ms"] = round(longest / 1e6, 3)
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
