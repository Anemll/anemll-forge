"""Synthetic fixtures for the benchmark log and Instruments export readers."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from verify_duo_benchmark import check, power_impact, verify_diverse_cache, verify_prepared_trunks, verify_seed_lookahead
from verify_duo_benchmark import verify_demand_fence, verify_hit_pages, verify_wait_gaps


class BenchmarkChecks(unittest.TestCase):
    def test_selective_hit_pages(self):
        def batch(i, mode, specs):
            hits = []
            for layer, probe, gap in specs:
                n = int(probe)
                hits.append(f"[q4h_m4] hit L{layer} slots=2 cold={n} pages={2*n} absent={n} out={n}"
                            f" touched={42*n} to_gpu=7.000 kernel=6.000 gap=0.000/{gap:.3f}/0.000"
                            f" join_ns={n*1000000}\n")
            total = sum(int(probe) for _, probe, _ in specs)
            return (f"[q4h_m4] verify chain folded=38 split={len(specs)}\n"
                    "[q4h_m4] verify host rows=12 submit=46/0.5\n"
                    "[q4h_m4] wait gaps before_prior_ms=12.000 between_ms=0.000\n"
                    f"[q4h_m4] hit pages mode={mode} page=16384 scan_ms={total}.000 join_ms={total}.000 failures=0\n"
                    + "".join(hits) + f"[RUN1_COLD] CYCLE {i} tokens=12 wall=15.00\n")

        fixed = "".join(batch(i, 5, [(17, i >= 3, 6.), (18, False, 0.)]) for i in range(1, 5))
        self.assertEqual([x["join_ms"] for x in verify_hit_pages(fixed, 5)], [0, 0, 1, 1])
        adaptive = (batch(1, 6, [(0, False, 4.999), (1, False, 5.), (2, True, 0.), (18, False, 0.)])
                    + batch(2, 6, [(0, True, 0.), (17, True, 0.)]) + batch(3, 6, [(0, False, 0.)]))
        self.assertEqual([x["join_ms"] for x in verify_hit_pages(adaptive, 6)], [1, 2, 0])
        for bad in (adaptive.replace("/5.000/", "/4.999/"), adaptive.replace("join_ns=1000000", "join_ns=0"),
                    adaptive.replace("L18", "L17"), adaptive.replace(" join_ns=0", ""),
                    adaptive + batch(4, 6, [(0, True, 0.)]), fixed + batch(5, 5, [(18, True, 0.)]),
                    batch(1, 5, [(1, True, 0.)]), fixed.replace("scan_ms=0.000", "scan_ms=1.000")):
            with self.assertRaisesRegex(ValueError, "hit pages"):
                verify_hit_pages(bad)

    def test_hit_pages(self):
        block = (
            "[q4h_m4] verify chain folded=38 split=1\n"
            "[q4h_m4] verify host rows=12 submit=45/0.5\n"
            "[q4h_m4] wait gaps before_prior_ms=5.000 between_ms=0.000\n"
            "[q4h_m4] hit pages mode=4 page=16384 scan_ms=1.500 join_ms=2.000 failures=0\n"
            "[q4h_m4] hit L7 slots=6 cold=2 pages=6 absent=2 out=1 touched=92 "
            "to_gpu=6.000 kernel=4.000 gap=0.500/4.000/0.500\n"
            "[RUN1_COLD] CYCLE 1 tokens=12 wall=10.00\n")
        self.assertEqual(verify_hit_pages("", 0), [])
        self.assertEqual(verify_hit_pages(block, 4)[0]["layers"][0]["touched"], 92)
        full = block.replace("mode=4", "mode=2").replace("pages=6", "pages=276").replace(" touched=92", "")
        self.assertEqual(verify_hit_pages(full)[0]["layers"][0]["touched"], 2)
        for bad in ("", block + full, block + "[q4h_m4] hit L0", block.split("CYCLE")[0]):
            with self.assertRaisesRegex(ValueError, "hit pages"):
                verify_hit_pages(bad, 4)
        for old, new in (("split=1", "split=2"), ("failures=0", "failures=1"), ("mode=4", "mode=3"),
                         ("L7", "L40"), ("pages=6", "pages=7"), ("cold=2", "cold=3"),
                         ("out=1", "out=3"), (" touched=92", ""), ("touched=92", "touched=1"),
                         ("kernel=4", "kernel=3"), ("to_gpu=6", "to_gpu=4"), ("prior_ms=5", "prior_ms=4")):
            with self.subTest(old=old), self.assertRaisesRegex(ValueError, "hit pages"):
                verify_hit_pages(block.replace(old, new))
        with self.assertRaisesRegex(ValueError, "hit pages"):
            verify_hit_pages(block, 0)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.log"
        cycles = "".join(
            f"[RUN1_COLD] CYCLE {i} tokens={n} wall=50.00 cpu=5.00 io=4.00 "
            f"read_MB={n}.00 draft=1.00\n"
            for i, n in enumerate([6] * 7 + [5], 1))
        self.log = (
            "[ANE_MEM] mode=2 | after 2 INT8 AIModels\n"
            "PROMPT_TOKENS: count=17847\n"
            "[RUN1_COLD] prefill: 17847 tok in 25000.0 ms | ANE_calls=4320 thermal=serious\n"
            f"{cycles}"
            "[RUN1_COLD] ANE_VERIFY | arch=h19p layers=6/40 | calls=368\n"
            "[RUN1_COLD] DECODE (MTP5): 47 tok in 500.0 ms | thermal=serious\n"
            "[RUN1_COLD] MTP5 STATS | cycles=8 drafted=40 accepted=39\n"
            "[RUN1_COLD] WORK | CPU_ms/tok prefill=0.2 decode=1.0 | "
            "prefill_read_GB=20.178 decode_read_MB/tok=1.000 | token_hash=32d08002dd963729\n"
            "[RUN1_COLD] PASSKEY PASS\n[RUN1_COLD] TEXT:\n700 tok/s and 80 tok/s\n"
            "=== ANEMLL-FORGE QWEN4-35B-A3B DONE ===\n")

    def report(self, reader, *args, **kwargs):
        with redirect_stdout(StringIO()) as stream:
            reader(self.path, *args, **kwargs)
        return stream.getvalue()

    def test_draft_index(self):
        lengths = [17847 + 6 * i + k + 1 for i in range(8) for k in range(5)]
        counts = f"calls=40 visible={sum(lengths)} selected={sum(2048 + v % 4 for v in lengths)}"
        line = f"[q4h_m4] draft index {counts}\n"
        sync = "[q4h_m4] draft sync steps=5 waits=10 route_ms=0.500 output_ms=0.200\n"
        log = line + sync * 8 + self.log
        self.path.write_text(log)
        self.assertIn("draft index 40 proposals", self.report(check, False, require_draft_index=True))
        for bad in (line + log, self.log, log.replace(sync, "", 1), log.replace("steps=5", "steps=4", 1),
                    log.replace("calls=40", "calls=39"), log.replace("visible=", "visible=1"),
                    log.replace("selected=", "selected=1")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "draft index"):
                self.report(check, False, require_draft_index=True)

    def test_retained_turn(self):
        followup = (
            "[FOLLOWUP] retained=17894 append=38\n"
            "[FOLLOWUP] prefill: 38 tok in 800.0 ms -> 47.5 t/s\n"
            "[FOLLOWUP] CYCLE 1 tokens=4 wall=100.00\n"
            "[FOLLOWUP] ANE_VERIFY | arch=h19p layers=6/40 (2/10 chunks) | calls=46 (session=5012)\n"
            "[FOLLOWUP] DECODE (MTP5): 4 tok in 100.0 ms -> 40.0 tok/s\n"
            "[FOLLOWUP] MTP5 STATS | cycles=1 drafted=5 accepted=3\n"
            "[FOLLOWUP] PROFILE/CYC | SLRU=94.7%\n"
            "[FOLLOWUP] WORK | decode_read_MB/tok=11.000 | token_hash=1234567890abcdef\n"
            "[FOLLOWUP] PASSKEY PASS\n[FOLLOWUP] TEXT:\n")
        log = self.log.replace("=== ANEMLL", followup + "=== ANEMLL")
        def validate(data):
            self.path.write_text(data)
            return self.report(check, False, followup_hash="1234567890abcdef")
        self.assertIn("4 decode tokens at 40.00", validate(log))
        for bad in (self.log, log.replace("17894", "17893"), log.replace("append=38", "append=37"),
                    log.replace("12345678", "24315678"), log.replace("calls=46", "calls=45"),
                    log.replace("tokens=4 ", "tokens=3 "), log.replace("FOLLOWUP] PASSKEY PASS", "FOLLOWUP] PASSKEY MISSING")):
            with self.assertRaisesRegex(ValueError, "follow-up"):
                validate(bad)

    def test_discard(self):
        line = "[q4h_m4] discard victims slots=2 advised_bytes=1638400 errors=0 ms=0.5\n"
        log = line + "[RUN1_COLD] METAL/CYC | decode_misses trunk=3 draft=1\n" + self.log
        self.path.write_text(log)
        self.assertIn("2 victims", self.report(check, False, require_discard=True))
        for bad in (line + log, log.replace("slots=2", "slots=4"), log.replace("errors=0", "errors=1"),
                    log.replace("1638400", "1638401"), log.replace("ms=0.5", "ms=600.0")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "victim discard"):
                self.report(check, False, require_discard=True)

    def test_rates_from_timers(self):
        self.path.write_text(self.log)
        self.assertIn("prefill 713.88 tok/s  decode 94.00 tok/s", self.report(check, True))
        for a, b in (("25000.0 ms", "26000.0 ms"), ("in 500.0 ms", "in 600.0 ms")):
            self.path.write_text(self.log.replace(a, b))
            self.report(check, False)
            with self.assertRaisesRegex(ValueError, "throughput"):
                self.report(check, True)

    def test_prefill_threshold_keeps_decode_checks(self):
        log = self.log.replace("in 500.0 ms", "in 1300.0 ms")
        self.path.write_text(log)
        self.report(check, False, require_prefill_target=True)
        with self.assertRaisesRegex(ValueError, "throughput"):
            self.report(check, True, require_prefill_target=True)
        for bad in (log.replace("25000.0 ms", "26000.0 ms"),
                    log.replace("32d08002", "deadc0de"),
                    log.replace("47 tok", "46 tok"),
                    "[CoreAICache] RECOMPILE REQUIRED\n" + log):
            self.path.write_text(bad)
            with self.assertRaises(ValueError):
                self.report(check, False, require_prefill_target=True)

    def test_decode_residency(self):
        line = "[q4h_m4] decode residency views=2 bytes=2097152 cap=3145728 setup=0.12 ms\n"
        log = line + self.log
        self.path.write_text(log)
        self.assertIn("2.00 MiB", self.report(check, True, require_decode_residency=True))
        for broken in (self.log, line + log, log.replace("views=2", "views=0"),
                       log.replace("2097152", "3145729"), log.replace("3145728", "536870913"),
                       log.replace("0.12", "25001.00"),
                       log.replace("[RUN1_COLD] WORK", "[q4h_m4] decode residency released under memory pressure\n[RUN1_COLD] WORK"),
                       self.log.replace("[RUN1_COLD] WORK", line + "[RUN1_COLD] WORK")):
            self.path.write_text(broken)
            with self.assertRaisesRegex(ValueError, "residency"):
                self.report(check, False, require_decode_residency=True)

    def test_gpu_shared(self):
        gpu = self.log.replace("calls=368", "calls=48")
        self.path.write_text(gpu)
        self.assertIn("48 GDN calls", self.report(check, True, gpu_shared=True))
        for log in (self.log, "[RUN1_COLD] ANE_SHARED_VERIFY worker=0 calls=320 join_ms=5.50\n" + gpu):
            self.path.write_text(log)
            with self.assertRaisesRegex(ValueError, "GPU shared expert"):
                self.report(check, False, gpu_shared=True)

    def test_shared_schedule(self):
        schedule = "[q4h_m4] shared schedule min_misses=3 ane=150 gpu=170 ane_misses=645 gpu_misses=121\n"
        shared = "[RUN1_COLD] ANE_SHARED_VERIFY worker=0 calls=150 join_ms=5.50\n"
        misses = "[RUN1_COLD] METAL/CYC gpu_ms=2.0 decode_misses trunk=766 draft=90\n"
        log = schedule + misses + shared + self.log.replace("calls=368", "calls=198")
        self.path.write_text(log)
        opts = dict(shared_min_misses=3, shared_worker=0)
        self.assertIn("ANE 150  GPU 170", self.report(check, True, **opts))
        for bad in (log.replace(schedule, ""), schedule + log, log.replace("min_misses=3", "min_misses=4"),
                    log.replace("calls=198", "calls=368"), log.replace("calls=150", "calls=151"),
                    log.replace("gpu=170", "gpu=169"), log.replace("trunk=766", "trunk=765"),
                    log.replace("645", "425").replace("121", "341"),
                    log.replace("645", "449").replace("121", "317")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "shared"):
                self.report(check, False, **opts)
        self.path.write_text(log)
        for opt in (dict(shared_worker=0), dict(gpu_shared=True)):
            with self.assertRaisesRegex(ValueError, "shared schedule"):
                self.report(check, False, **opt)

    def test_shared_worker_matches_ane_totals(self):
        marker = "[RUN1_COLD] ANE_SHARED_VERIFY worker=1 calls=320 join_ms=5.50\n"
        log = self.log.replace("[RUN1_COLD] WORK", marker + "[RUN1_COLD] WORK")
        self.path.write_text(log)
        self.assertIn("320 calls", self.report(check, True, shared_worker=1))
        with self.assertRaisesRegex(ValueError, "shared ANE"):
            self.report(check, False, shared_worker=0)
        for bad in (self.log, log.replace(marker, marker * 2), log.replace("320", "319"),
                    log.replace("368", "367"), log.replace("5.50", "500.10")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "shared ANE"):
                self.report(check, False, shared_worker=1)
        self.path.write_text(log.replace("worker=1", "worker=0"))
        self.report(check, False, shared_worker=0)

    def test_final_proposal_counts(self):
        line = "[RUN1_COLD] MTP_FINISH tried=1 accepted=1\n"
        full = self.log.replace("drafted=40", "drafted=39")
        self.path.write_text(line + full)
        self.assertIn("final proposal accepted 1/1", self.report(check, True))
        self.path.write_text(line.replace("accepted=1", "accepted=0") + self.log)
        self.assertIn("final proposal accepted 0/1", self.report(check, True))
        for bad in (line + self.log, line + line + full, line.replace("tried=1", "tried=2") + full,
                    line.replace("tried=1", "tried=0") + full):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "final proposal"):
                self.report(check, False)

    def test_shared_coreai_profile(self):
        shared = "[RUN1_COLD] ANE_SHARED_VERIFY worker=0 calls=320 join_ms=9.00\n"
        submit = "[RUN1_COLD] ANE_SUBMIT mode=task dispatch_ms=2.10 encode_ms=20.31 drain_ms=3.21\n"
        detail = "[RUN1_COLD] ANE_SHARED_COREAI calls=320 wall_ms=20.11 thread_cpu_ms=6.07\n"
        log = shared + submit + detail + self.log
        self.path.write_text(log)
        self.assertIn("6.07 ms submitting thread CPU", self.report(check, True))
        for bad in (log.replace(submit, ""), log.replace("mode=task", "mode=worker"),
                    detail + log, log.replace(detail, detail.replace("320", "319")),
                    log.replace("20.11", "20.40"), log.replace("6.07", "22.00")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "shared CoreAI|ANE submission"):
                self.report(check, False)

    def test_resident_gdn_mask(self):
        for gdn, mask, models in ((1, "1", 1), (3, "7", 1), (6, "70007", 2)):
            marker = ("[ANEMLL-FORGE Qwen4 M4 V15 Hybrid] Metal4 NAX=1 | "
                      f"gpu_gdn={30-gdn}/30 gpu_qsa=11/11 (ane_mask=0x{mask}) Ready\n"
                      "[RUN1_COLD] ANE_SHARED_VERIFY worker=0 calls=320 join_ms=2.00\n")
            log = marker + self.log.replace("2 INT8 AIModels", f"{models} INT8 AIModels ({gdn}/40L mask=0x{mask})")
            log = log.replace("layers=6", f"layers={gdn}").replace("calls=368", f"calls={8*(40+gdn)}")
            self.path.write_text(log)
            self.assertIn(f"ANE={gdn} Metal={30-gdn}", self.report(check, True, decode_gdn_layers=gdn))
            for bad in (log.replace("ane_mask=0x", "ane_mask=0xf"), log.replace("gpu_gdn=", "gpu_gdn=1"),
                        log.replace("40L mask=0x", "40L mask=0xf"), log.replace("calls=320", "calls=319"),
                        log.replace("AIModels", "missing")):
                self.path.write_text(bad)
                with self.assertRaises(ValueError):
                    self.report(check, False, decode_gdn_layers=gdn)

    def test_host_timing_includes_fallback(self):
        trace = ("[q4h_m4] verify host rows=6 submit=103/5.200 wait=47/40.150 fallback=3/25.200 "
                 "max_submit=L3/1.400 max_wait=L40/10.500 ms\n")
        log = self.log.replace("[RUN1_COLD] CYCLE", trace + "[RUN1_COLD] CYCLE")
        self.path.write_text(log)
        self.assertIn("wait 321.20 ms including 201.60 ms",
                      self.report(check, False, require_verify_host=True))
        for bad in (self.log, log.replace(trace, "", 1), log.replace("rows=6", "rows=7", 1),
                    log.replace("rows=6", "rows=5"), log.replace("wait=47", "wait=46"),
                    log.replace("3/25.200", "3/41.200"), log.replace("L40", "L41"),
                    log.replace("5.200 wait", "15.200 wait"), log.replace("103/5", "41/5"),
                    log.replace("3/25.200", "0/25.200"), log.replace("drafted=40", "drafted=39")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "Metal host"):
                self.report(check, False, require_verify_host=True)

    def test_split_ane_verification(self):
        startup = ("[ANE_MEM] mode=2 | after 1 INT8 AIModels (1/40L mask=0x1)\n"
                   "[ANEMLL-FORGE Test Hybrid] Metal4 NAX=1 | gpu_gdn=29/30 gpu_qsa=11/11 (ane_mask=0x1)\n")
        counts = "[RUN1_COLD] MTP_SPLIT blocks=6 tail_rows=11 accepted6=5 accepted7=5\n"
        records = ""
        for i, (n, kept) in enumerate([(8, 8)] * 4 + [(7, 6), (8, 8), (1, 1)], 1):
            records += (f"[q4h_m4] verify host rows={n} submit=102/1.000 wait=42/30.000 "
                        "fallback=0/0.000 max_submit=L0/0.123 max_wait=L1/1.234 ms\n"
                        f"[RUN1_COLD] CYCLE {i} tokens={kept} wall=50.00 cpu=5.00 io=4.00 "
                        f"read_MB={kept}.00 draft=1.00\n")
        log = (startup + "PROMPT_TOKENS: count=17847\n"
               "[RUN1_COLD] prefill: 17847 tok in 25000.0 ms | ANE_calls=4500 thermal=fair\n"
               + records + counts + "[RUN1_COLD] ANE_VERIFY | arch=h19p layers=1/40 | calls=13\n"
               "[RUN1_COLD] DECODE (MTP7): 47 tok in 500.0 ms | thermal=fair\n"
               "[RUN1_COLD] MTP7 STATS | cycles=7 drafted=41 accepted=40\n"
               + self.log[self.log.index("[RUN1_COLD] WORK"):])
        self.path.write_text(log)
        self.assertIn("MTP7 split 6 batches", self.report(check, False, mtp=7))
        with self.assertRaises(ValueError):
            self.report(check, False)
        for bad in (log.replace(counts, ""), counts + log, log.replace("calls=13", "calls=7"),
                    log.replace("tail_rows=11", "tail_rows=12"), log.replace("blocks=6", "blocks=5"),
                    log.replace("accepted7=5", "accepted7=4"), log.replace("MTP7", "MTP6"),
                    log.replace("mask=0x1", "mask=0x7"), log.replace("rows=8", "rows=9", 1)):
            self.path.write_text(bad)
            with self.assertRaises(ValueError):
                self.report(check, False, mtp=7)

    def test_two_full_ane_blocks(self):
        log = ("[ANE_MEM] mode=2 | after 1 INT8 AIModels (1/40L mask=0x1)\n"
               "[ANEMLL-FORGE Test Hybrid] Metal4 NAX=1 | gpu_gdn=29/30 gpu_qsa=11/11 (ane_mask=0x1)\n"
               "[q4h] verification floor=96 slots per layer\nPROMPT_TOKENS: count=17847\n"
               "[RUN1_COLD] prefill: 17847 tok in 25000.0 ms | ANE_calls=4500 thermal=fair\n")
        for i, n in enumerate([12, 12, 12, 11], 1):
            log += (f"[q4h_m4] verify host rows={n} submit=102/1.000 wait=42/30.000 "
                    "fallback=0/0.000 max_submit=L0/0.123 max_wait=L1/1.234 ms\n"
                    f"[RUN1_COLD] CYCLE {i} tokens={n} wall=50.00 cpu=5.00 io=4.00 "
                    f"read_MB={n}.00 draft=1.00\n")
        log += ("[RUN1_COLD] MTP_SPLIT blocks=4 tail_rows=23 accepted6=4 accepted7=4\n"
                "[RUN1_COLD] MTP_WIDE accepted8_onward=4,4,4,3\n"
                "[RUN1_COLD] ANE_VERIFY | arch=h19p layers=1/40 | calls=8\n"
                "[RUN1_COLD] DECODE (MTP11): 47 tok in 500.0 ms | thermal=fair\n"
                "[RUN1_COLD] MTP11 STATS | cycles=4 drafted=43 accepted=43\n"
                + self.log[self.log.index("[RUN1_COLD] WORK"):])
        self.path.write_text(log)
        self.assertIn("MTP11 split 4 batches", self.report(check, False, mtp=11))
        with self.assertRaisesRegex(ValueError, "NAX dense"):
            self.report(check, False, mtp=11, require_nax_verify=True)
        record = "[q4h_m4] NAX verify dense calls=996 heads=4 rows=47\n"
        nax = log.replace("=== ANEMLL", record + "=== ANEMLL")
        self.path.write_text(nax)
        self.assertIn("996 projections", self.report(check, False, mtp=11, require_nax_verify=True))
        self.assertIn("996 projections", self.report(check, False, mtp=11, verify_cols=64))
        self.path.write_text("[verify_tiles] PASS pairs=28 projections=13944 narrow=6972\n" + nax)
        with self.assertRaisesRegex(ValueError, "isolated verification"):
            self.report(check, False, mtp=11)
        self.path.write_text(nax)
        with self.assertRaisesRegex(ValueError, "NAX tile"):
            self.report(check, False, mtp=11, verify_cols=16)
        tile = "[q4h_m4] NAX verify tile cols=16 k=128 calls=996 heads=4\n"
        narrow = nax.replace(record, record + tile)
        self.path.write_text(narrow)
        self.assertIn("16-column NAX tile", self.report(check, False, mtp=11, verify_cols=16))
        with self.assertRaisesRegex(ValueError, "NAX tile"):
            self.report(check, False, mtp=11, verify_cols=64)
        for bad in (tile * 2, tile.replace("996", "995"), tile.replace("heads=4", "heads=3"),
                    tile.replace("128", "64"), tile.replace("16", "32")):
            self.path.write_text(narrow.replace(tile, bad))
            with self.assertRaisesRegex(ValueError, "NAX tile"):
                self.report(check, False, mtp=11)
        for bad in (nax.replace("heads=4", "heads=3"), nax.replace("rows=47", "rows=48"),
                    nax.replace("996", "992"), nax.replace(record, record * 2),
                    nax.replace(record, record + "generated text\n")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "NAX dense"):
                self.report(check, False, mtp=11, require_nax_verify=True)
        for before, after in (("4,4,4,3", "4,4,4,4"), ("4,4,4,3", "4,4,3"),
                              ("floor=96", "floor=95"), ("blocks=4", "blocks=3"),
                              ("rows=12", "rows=13"), ("calls=8", "calls=7")):
            self.path.write_text(log.replace(before, after))
            with self.assertRaises(ValueError):
                self.report(check, False, mtp=11)

    def test_seed_lookahead(self):
        record = ("cap=3 passes=195 batches=100 used=186/200 ready=180 bytes=170000000 "
                  "plan_ms=1.000 worker_ms=10.000 wait_ms=0.200 failures=0")
        self.assertEqual(verify_seed_lookahead([record], 3, 5, 1000), (186, 200, 180, .2))
        for bad in ([], [record, record], [record + ' extra']):
            with self.assertRaisesRegex(ValueError, "seed lookahead"):
                verify_seed_lookahead(bad, 3, 5, 1000)
        for old, new in (("3 ", "4 "), ("195", "194"), ("100 ", "65 "), ("186/", "201/"),
                         ("180 ", "187 "), ("170000000", "500000000"), ("10.000", "1001.000"),
                         ("failures=0", "failures=1")):
            with self.assertRaisesRegex(ValueError, "seed lookahead"):
                verify_seed_lookahead([record.replace(old, new)], 3, 5, 1000)
        with self.assertRaisesRegex(ValueError, "seed lookahead"):
            verify_seed_lookahead([record], 0, 5, 1000)
        self.path.write_text("[q4h_m4] seed lookahead " + record + "\n" + self.log)
        with self.assertRaisesRegex(ValueError, "seed lookahead"):
            self.report(check, False)

    def test_prepared_trunks(self):
        chains = ["folded=38 split=40", "folded=38 split=1"]
        detail = "batches=39 encode_ms=1.452"
        submits = ["84", "45"]
        self.assertEqual(verify_prepared_trunks(chains, [detail], 41, submits, 100), (39, 1.452))
        for records in ([], [detail, detail], ["batches=37 encode_ms=1.452"],
                        ["batches=40 encode_ms=1.452"], ["batches=39 encode_ms=101.000"]):
            with self.assertRaisesRegex(ValueError, "prepared trunks"):
                verify_prepared_trunks(chains, records, 41, submits, 100)
        for counts, jobs in ((["83", "46"], 41), (submits, 42), (submits[:1], 41)):
            with self.assertRaisesRegex(ValueError, "prepared trunks"):
                verify_prepared_trunks(chains, [detail], jobs, counts, 100)
        self.path.write_text("[q4h_m4] prepared trunks " + detail + "\n" + self.log)
        with self.assertRaisesRegex(ValueError, "prepared trunks"):
            self.report(check, False)

    def test_demand_fence(self):
        line = "batches=177 early=166 lead_ms=212.120 signal_ms=0.720 completed=177"
        self.assertEqual(verify_demand_fence([line], 177, 300., 1000.), (166, 212.12, .72))
        for old, new in (("177", "176"), ("166", "178"), ("166", "0"), ("212.", "301."),
                         ("0.720", "701.720"), ("completed=177", "completed=175")):
            with self.assertRaisesRegex(ValueError, "demand fence"):
                verify_demand_fence([line.replace(old, new)], 177, 300., 1000.)
        for rows in ([], [line, line], ["bad"]):
            with self.assertRaisesRegex(ValueError, "demand fence"):
                verify_demand_fence(rows, 177, 300., 1000.)
        self.path.write_text(self.log)
        with self.assertRaisesRegex(ValueError, "demand fence"):
            self.report(check, False, demand_fence=True)
        self.path.write_text("[q4h_m4] demand fence " + line + "\n" + self.log)
        with self.assertRaisesRegex(ValueError, "demand fence"):
            self.report(check, False, demand_fence=False)

    def test_wait_gaps(self):
        gap = "before_prior_ms=5.250 between_ms=0.100 remaining_ms=0.400 peak=L11/4.700"
        prefix = "prior=8/8 kernel=1 prior_ms=2.0 kernel_ms=0.5 both_ms=0.0 other_ms=5.750"
        self.assertEqual(verify_wait_gaps([gap]*2, [prefix]*2), [10.5, .2, .8])
        for old, new in (("L11", "L41"), ("4.700", "5.9"), ("5.250", "6.0"), ("0.100", "0.0"),
                         ("remaining", "tail"), ("8/8", "1/8")):
            with self.assertRaisesRegex(ValueError, "wait gaps"):
                verify_wait_gaps([gap.replace(old, new)], [prefix.replace(old, new)])
        with self.assertRaisesRegex(ValueError, "wait gaps"):
            verify_wait_gaps([gap], [prefix]*2)

    def test_gpu_chain_accounting(self):
        chain = "[q4h_m4] verify chain folded=32 split=21\n"
        host = ("[q4h_m4] verify host rows=6 submit=71/5.200 wait=47/40.150 fallback=3/25.200 "
                "max_submit=L3/1.400 max_wait=L40/10.500 ms\n")
        gpu = self.log.replace("calls=368", "calls=48")
        log = gpu.replace("[RUN1_COLD] CYCLE", chain + host + "[RUN1_COLD] CYCLE")
        self.path.write_text(log)
        self.assertIn("chained 256 expert buffers", self.report(check, False, require_gpu_chain=True))
        for bad in (gpu, log.replace(chain, "", 1), log.replace("folded=32", "folded=31"),
                    log.replace("split=21", "split=20"), log.replace("submit=71", "submit=70"),
                    log.replace("submit=71", "submit=91").replace("split=21", "split=41"),
                    log.replace("calls=48", "calls=368"), log.replace("folded=", "missing=")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "Metal chain|GPU shared"):
                self.report(check, False, require_gpu_chain=True)

    def test_timeout_gpu_profile(self):
        host = ("[q4h_m4] verify host rows=6 submit=103/5.200 wait=47/40.150 fallback=3/25.200 "
                "max_submit=L3/1.400 max_wait=L40/10.500 ms\n")
        gpu = "[q4h_m4] timeout gpu samples=3/3 sum=26.000 max=L7/10.000 ms\n"
        log = self.log.replace("[RUN1_COLD] CYCLE", host + gpu + "[RUN1_COLD] CYCLE")
        self.path.write_text(log)
        self.assertIn("24/24 timeout buffers sum to 208.00 ms",
                      self.report(check, False, require_timeout_gpu=True))
        split = "[q4h_m4] timeout wait samples=3 before=1.200 inside=20.000 after=4.000 ms\n"
        timed = log.replace(gpu, gpu + split)
        self.path.write_text(timed)
        self.assertIn("before GPU 9.60 ms  inside 160.00 ms  after 32.00 ms",
                      self.report(check, False, require_wait_split=True))
        prefix = ("[q4h_m4] wait prefix prior=2/3 kernel=1 prior_ms=0.900 kernel_ms=0.300 "
                  "both_ms=0.200 other_ms=0.200\n")
        detailed = timed.replace(split, split + prefix)
        self.path.write_text(detailed)
        self.assertIn("prior 7.20 ms  kernel 2.40 ms  both 1.60 ms  other 1.60 ms",
                      self.report(check, False, require_wait_prefix=True))
        for bad in (timed, detailed.replace(prefix, "", 1), detailed.replace(prefix, prefix*2, 1),
                    detailed.replace("other_ms=0.200", "other_ms=0.190"),
                    detailed.replace("prior=2/3", "prior=4/3"), detailed.replace("kernel=1", "kernel=0"),
                    detailed.replace("both_ms=0.200 other_ms=0.200", "both_ms=0.400 other_ms=0.400")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "Metal wait prefix"):
                self.report(check, False, require_wait_prefix=True)
        for bad in (log, timed.replace(split, "", 1), timed.replace("samples=3 before", "samples=2 before"),
                    timed.replace("1.200", "1.220"), timed.replace("sum=26.000", "sum=19.000"),
                    timed.replace(split, "").replace("TEXT:\n", "TEXT:\n" + split * 8)):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "Metal wait split"):
                self.report(check, False, require_wait_split=True)
        partial = log.replace("3/3 sum=26", "2/3 sum=16", 1)
        self.path.write_text(partial)
        self.assertIn("23/24 timeout buffers", self.report(check, False))
        empty = log.replace("3/25.200", "0/0.000").replace("3/3 sum=26.000 max=L7/10", "0/0 sum=0.000 max=L-1/0")
        self.path.write_text(empty)
        self.assertIn("0/0 timeout buffers", self.report(check, False, require_timeout_gpu=True))
        for bad in (log.replace(gpu, ""), log.replace(gpu, "", 1), log.replace(host, ""),
                    log.replace("3/3", "3/4"), log.replace("3/3", "4/3"), log.replace("L7", "L41"),
                    log.replace("26.000", "31.000"), log.replace("26.000", "9.000"),
                    empty.replace("L-1", "L1"), partial):
            self.path.write_text(bad)
            with self.assertRaises(ValueError):
                self.report(check, False, require_timeout_gpu=True)

    def test_attention_warmup(self):
        line = "[q4h_hybrid_pf] warm attention tokens=17847 layers=10 bytes=365506560 elapsed=50.13 ms\n"
        log = line + self.log
        self.path.write_text(log)
        self.assertIn("attention K/V in 50.13 ms", self.report(check, True, warm_attention=True))
        for bad in (self.log, line + log, log.replace("tokens=17847", "tokens=17848"),
                    log.replace("layers=10", "layers=11"), log.replace("365506560", "365506559"),
                    log.replace("50.13", "0.00"), log.replace("50.13", "25000.01"),
                    "[CoreAICache] RECOMPILE REQUIRED\n" + log):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "attention warmup|repeat after"):
                self.report(check, False, warm_attention=True)

    def test_wide_qk_requires_active_nax(self):
        prefix = ("[q4h_m4] NAX QK depth=256\n"
                  "[q4h_m4] NAX prefill attention keys=64 duo=1 layer_views=1\n"
                  "[q4h_hybrid_pf] n_tok=17847 step_cap=8960 seq_pf=1 (bufs=2, nax=1, avail=5000 MiB)\n")
        self.path.write_text(prefix + self.log)
        self.assertIn("QK depth 256", self.report(check, False, require_wide_qk=True))
        with self.assertRaisesRegex(ValueError, "K/V head"):
            self.report(check, False, require_head_order=True)
        marker = "[q4h_m4] NAX prefill order=head_longest_first\n"
        self.path.write_text(marker + prefix + self.log)
        self.assertIn("K/V head", self.report(check, False, require_head_order=True))
        self.path.write_text(marker + prefix.replace("nax=1", "nax=0") + self.log)
        with self.assertRaisesRegex(ValueError, "QK depth"):
            self.report(check, False, require_head_order=True)
        for bad in (prefix.replace("depth=256", "depth=64") + self.log,
                    prefix.replace("keys=64", "keys=128") + self.log,
                    prefix.replace("nax=1", "nax=0") + self.log,
                    self.log.replace("700 tok/s", prefix)):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "QK depth"):
                self.report(check, False, require_wide_qk=True)

    def test_cold_stall_in_summary_and_profile(self):
        log = self.log.replace("500.0 ms", "1300.0 ms (med_cyc=50.0 ms) | first_cyc=900.0 ms max_cyc=900.0 ms")
        log = log.replace("wall=50.00", "wall=900.00", 1)
        simple = "".join(line for line in log.splitlines(keepends=True) if " CYCLE " not in line)
        for text in (log, simple):
            self.path.write_text(text)
            report = self.report(check, False)
            self.assertIn("first cycle share 69.2%", report)
            self.assertIn("decode 36.15 tok/s", report)
            with self.assertRaisesRegex(ValueError, "throughput"):
                self.report(check, True)
        for key, value in (("med_cyc=50", "med_cyc=51"), ("first_cyc=900", "first_cyc=890"),
                           ("max_cyc=900", "max_cyc=1301")):
            self.path.write_text(log.replace(key, value))
            with self.assertRaisesRegex(ValueError, "cycle timing"):
                self.report(check, False)

    def test_hybrid_prefill_requires_inference_counters(self):
        head = ("[q4h_m4] NAX prefill attention keys=64\n"
                "[q4h_hybrid_pf] n_tok=17847 step_cap=8960 seq_pf=1 (nax=1)\n"
                "[ANE_SH] cumulative p512 calls=540 join=10.2 ms\n"
                "[ANE_SH] cumulative p512 calls=1080 join=20.3 ms\n")
        tail = ("[q4h_m4] ANE shared prefill tiles=180 p512_calls=1080 token_layers=535410\n"
                "[q4h_m4] Accelerate KV tail calls=20 token_layers=550 convert+gemm=21.0 ms\n"
                "[q4h_m4] Accelerate PLE calls=10 gemm=120.3 ms join=0.0 ms\n")
        log = head + self.log.replace("4320", "5400").replace("=== ANEMLL", tail + "=== ANEMLL")
        self.path.write_text(log)
        self.assertIn("535410 token-layers", self.report(check, True, True))
        self.path.write_text(log.replace("PLE calls=10", "PLE calls=13"))
        with self.assertRaisesRegex(ValueError, "Accelerate tail totals"):
            self.report(check, False, True)
        overlap = log.replace("21.0 ms", "21.0 ms prepare_k=5.32 ms prefix_wait=100.78 ms")
        self.path.write_text(overlap)
        self.assertIn("K preparation 5.32 ms", self.report(check, True, True))
        extended_tail = overlap.replace("550 ", "21030 ").replace(
            "100.78 ms", "100.78 ms projection_gpu=290.76 ms gap=5.60 ms samples=10")
        self.path.write_text(extended_tail)
        self.assertIn("21030 token-layers", self.report(check, True, kv_tail_tiles=16))
        with self.assertRaises(ValueError):
            self.report(check, True, True)
        for bad in (extended_tail.replace("21030", "550"), extended_tail.replace("samples=10", "samples=11"),
                    extended_tail.replace("5.60 ms", "25000.00 ms"), extended_tail.replace("samples=10", "samples=0"),
                    overlap.replace("550 ", "21030 ")):
            self.path.write_text(bad)
            with self.assertRaises(ValueError):
                self.report(check, True, kv_tail_tiles=16)
        for bad in (overlap.replace("5.32 ms", "25.32 ms"), overlap.replace(" prefix_wait=100.78 ms", "")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "Accelerate tail"):
                self.report(check, True, True)
        extended = (log.replace("5400", "5724").replace("540 ", "702 ")
                    .replace("1080", "1404").replace("180 ", "234 ").replace("535410", "696033"))
        self.path.write_text(extended)
        self.assertIn("696033 token-layers", self.report(check, True, True, 39))
        with self.assertRaises(ValueError):
            self.report(check, False, False, 30)
        no_tail = extended.replace(tail.splitlines(keepends=True)[1], "")
        self.path.write_text(no_tail)
        self.assertIn("NAX KV", self.report(check, True, False, 39))
        with self.assertRaises(ValueError):
            self.report(check, False, True, 39)
        for bad in ("[CoreAICache] RECOMPILE REQUIRED\n" + log,
                    log.replace("5400", "4320"), log.replace("550", "5500"),
                    log.replace("nax=1", "nax=0"), log.replace(tail, ""),
                    log.replace(head, "").replace("700 tok/s", head)):
            self.path.write_text(bad)
            with self.assertRaises(ValueError):
                self.report(check, False, True)

    def test_large_ane_and_nax_decode(self):
        head = ("[q4h_m4] NAX prefill attention keys=64\n"
                "[q4h_hybrid_pf] n_tok=17847 step_cap=8960 seq_pf=1 (nax=1)\n"
                "[ANE_SH] cumulative p3072 calls=90 join=10.2 ms\n"
                "[ANE_SH] cumulative p3072 calls=180 join=20.3 ms\n")
        tail = ("[q4h_m4] NAX split decode calls=80 token_layers=480\n"
                "[q4h_m4] ANE shared prefill tiles=180 p3072_calls=180 token_layers=535410\n"
                "[q4h_m4] Accelerate PLE calls=10 gemm=120.3 ms join=0.0 ms\n")
        log = head + self.log.replace("4320", "4500").replace("=== ANEMLL", tail + "=== ANEMLL")
        self.path.write_text(log)
        self.assertIn("p3072", self.report(check, True, False, 30, 3072, True))
        with self.assertRaises(ValueError):
            self.report(check, False, False, 30, 512, True)
        for old, new in (("calls=80", "calls=70"), ("calls=80", "calls=81"),
                         ("token_layers=480", "token_layers=479"), ("p3072_calls", "p512_calls"),
                         ("calls=90", "calls=540"), ("4500", "5400"),
                         ("NAX split decode", "Other")):
            self.path.write_text(log.replace(old, new))
            with self.assertRaises(ValueError):
                self.report(check, False, False, 30, 3072, True)

    def test_nax_normalization_stage(self):
        head = ("[q4h_m4] NAX QK depth=256\n"
                "[q4h_m4] NAX prefill attention keys=64\n"
                "[q4h_hybrid_pf] n_tok=17847 step_cap=8960 seq_pf=1 (nax=1)\n")
        split = "[q4h_m4] NAX split decode calls=80 token_layers=480\n"
        log = head + self.log.replace("=== ANEMLL", split + "=== ANEMLL")
        self.path.write_text(log)
        self.report(check, True, norm64=0)
        with self.assertRaisesRegex(ValueError, "norm64"):
            self.report(check, False, norm64=1)
        for mask in (1, 2, 3):
            line = (f"[q4h_m4] NAX norm64 mask={mask} prefill_calls={20 if mask & 1 else 0} "
                    f"prefill_rows={178470 if mask & 1 else 0} verify_calls={80 if mask & 2 else 0} "
                    f"verify_rows={480 if mask & 2 else 0}\n")
            run = log.replace(split, split + line)
            self.path.write_text(run)
            self.assertIn(f"norm64 mask={mask}", self.report(check, True, norm64=mask))
            for other in set(range(4)) - {mask}:
                with self.assertRaisesRegex(ValueError, "norm64"):
                    self.report(check, False, norm64=other)
            for bad in (run.replace(line, line*2), run.replace("verify_rows=", "verify_rows=1"),
                        run.replace("prefill_calls=", "prefill_calls=1"), run.replace("8960", "6016"),
                        run.replace(split + line, line + "some generated text\n" + split)):
                self.path.write_text(bad)
                with self.assertRaisesRegex(ValueError, "norm64"):
                    self.report(check, False)

    def test_complete_gdn_batches(self):
        head = "[q4h_hybrid_pf] n_tok=17847 step_cap=8960 seq_pf=1 (nax=1)\n"
        tail = ("[q4h_m4] GDN surface batches=352 blocks=8340\n"
                "[q4h_m4] NAX split decode calls=80 token_layers=480\n")
        log = head + self.log.replace("=== ANEMLL", tail + "=== ANEMLL")
        self.path.write_text(log)
        self.assertIn("8340 surface transfers", self.report(check, True, False, None, None, True, True))
        for bad in (log.replace("352", "350"), log.replace("8340", "8339"),
                    log.replace("8960", "6016"), log.replace(tail, ""),
                    log.replace("=== ANEMLL", "generated text\n=== ANEMLL"),
                    "[CoreAICache] RECOMPILE REQUIRED\n" + log):
            self.path.write_text(bad)
            with self.assertRaises(ValueError):
                self.report(check, False, False, None, None, False, True)

    def test_decode_windows(self):
        tail = ("[q4h_m4] decode windows slots=1 slices=528 buffers=9264 "
                "declared_MB=9740.15 fallbacks=0\n")
        log = self.log.replace("=== ANEMLL", tail + "=== ANEMLL")
        self.path.write_text(log)
        self.assertIn("528 slices", self.report(check, True, False, None, None, False, False, 1))
        for old, new in (("slots=1", "slots=2"), ("slices=528", "slices=319"),
                         ("slices=528", "slices=641"), ("buffers=9264", "buffers=100"),
                         ("buffers=9264", "buffers=15361"), ("fallbacks=0", "fallbacks=1"),
                         ("9740.15", "0.00"), (tail, "")):
            self.path.write_text(log.replace(old, new))
            with self.assertRaisesRegex(ValueError, "decode window"):
                check(self.path, False, decode_window_slots=1)

    def test_next_layer_prediction(self):
        reads = ("[q4h_m4] next reads cap=3 passes=312 used=7/9 requested=9000000 reused=7000000 "
                 "failures=0 join_ms=1.000 plan_ms=7.000\n")
        hits = ("[q4h_m4] next hits cap=12 passes=312 batches=10 used=34/40 bytes=39321600 "
                "failures=0 plan_ms=2.000\n")
        window = "[q4h_m4] decode windows slots=1 slices=338 buffers=9264 declared_MB=9740.15 fallbacks=0\n"
        base = ("[RUN1_COLD] METAL/CYC gpu_ms=1.0 decode_misses trunk=32 draft=8\n"
                + self.log.replace("=== ANEMLL", window + "=== ANEMLL"))
        self.path.write_text(reads + base)
        self.assertIn("2.000 MB unused", self.report(check, True, next_misses=3))
        model = "[q4h_m4] history model wide=0 predicted=312 observed=312 history=273 observe_ms=0.330\n"
        one = (reads + base).replace("layers=6", "layers=1").replace("calls=368", "calls=8")
        self.path.write_text(model + one)
        self.assertIn("273/312 forecasts", self.report(check, True, next_model="history"))
        with self.assertRaisesRegex(ValueError, "history model"):
            self.report(check, True, next_model="history12")
        self.path.write_text(model.rstrip() + " fit_rows=12\n" + one)
        self.assertIn("policy history12", self.report(check, True, next_model="history12"))
        with self.assertRaisesRegex(ValueError, "history model"):
            self.report(check, True, next_model="history")
        timing = ("[q4h_m4] read deadlines distance=2 ready=6 late=1 window_us=2500.00 "
                  "early_us=1500.00 late_us=5.00\n")
        two = (model + one).replace("312", "304").replace("history=273", "history=266").replace("cap=3", "cap=8")
        vacant = "[q4h_m4] vacant slots issued=6 in_place=5 bytes=5000000 bypassed=2\n"
        near = timing.replace("distance=2", "distance=1") + model + one
        self.path.write_text(vacant + near)
        self.assertIn("5.000 MB of copies avoided", self.report(check, True, require_vacant=True))
        for bad in ("", vacant * 2, vacant.replace("issued=6", "issued=4"),
                    vacant.replace("in_place=5", "in_place=9"), vacant.replace("5000000", "7000001"),
                    vacant.replace("5000000", "1000000"), vacant.replace("bypassed=2", "bypassed=6")):
            self.path.write_text(bad + near)
            with self.assertRaisesRegex(ValueError, "vacant slot"):
                self.report(check, False, require_vacant=True)
        self.path.write_text(vacant + timing + two)
        with self.assertRaisesRegex(ValueError, "vacant slot"):
            self.report(check, False)
        self.path.write_text(timing + two)
        self.assertIn("ready 6/7", self.report(check, True, next_distance=2, next_misses=8, next_model="history"))
        dedicated = two.replace("observe_ms=0.330", "observe_ms=0.330 fit=d2_all18_mlp17")
        self.path.write_text(timing + dedicated)
        self.assertIn("policy history_d2", self.report(check, True, next_distance=2, next_model="history_d2"))
        for policy in ("wide_d2", "history", "history12"):
            with self.assertRaisesRegex(ValueError, "history model"):
                self.report(check, True, next_model=policy)
        self.path.write_text(near.replace("observe_ms=0.330", "observe_ms=0.330 fit=d2_all18_mlp17"))
        with self.assertRaisesRegex(ValueError, "history model"):
            self.report(check, True)
        for bad in ("", timing*2, timing.replace("distance=2", "distance=1"),
                    timing.replace("ready=6", "ready=5"), timing.replace("early_us=1500", "early_us=4000"),
                    timing.replace("ready=6 late=1", "ready=7 late=0")):
            self.path.write_text(bad + two)
            with self.assertRaisesRegex(ValueError, "deadlines"):
                self.report(check, True, next_distance=2, next_misses=8, next_model="history")
        for bad in (two.replace("cap=8", "cap=9"), two.replace("passes=304", "passes=312"),
                    two.replace("history=266", "history=273")):
            self.path.write_text(timing + bad)
            with self.assertRaisesRegex(ValueError, "next-layer"):
                self.report(check, True, next_distance=2)
        for bad in ("", model + model, model.replace("observed=312", "observed=311"),
                    model.replace("history=273", "history=274"), model.replace("wide=0", "wide=1")):
            self.path.write_text(bad + one)
            with self.assertRaisesRegex(ValueError, "history model"):
                self.report(check, True, next_model="history")
        self.path.write_text(reads + base)
        with self.assertRaisesRegex(ValueError, "next-layer"):
            self.report(check, True, next_hits=12)
        self.path.write_text(hits + base)
        self.assertIn("34/40 used", self.report(check, True, next_hits=12))
        for bad in ("", reads + hits, reads.replace("passes=312", "passes=311"),
                    reads.replace("7/9", "10/9"), reads.replace("reused=700", "reused=920"),
                    reads.replace("failures=0", "failures=1"), reads.replace("cap=3", "cap=2")):
            self.path.write_text(bad + base)
            with self.assertRaisesRegex(ValueError, "next-layer"):
                self.report(check, True, next_misses=3)
        for bad in (hits.replace("34/40", "41/40"), hits.replace("batches=10", "batches=3"),
                    hits.replace("bytes=39321600", "bytes=39321601")):
            self.path.write_text(bad + base)
            with self.assertRaisesRegex(ValueError, "next-layer"):
                self.report(check, True)

    def test_early_reader(self):
        io = "[q4h_m4] Metal IO batches=18 experts=32 bytes=32000000 errors=0\n"
        early = "[q4h_m4] early decode reads batches=18 elapsed=24.00 ms join=9.20 ms\n"
        window = "[q4h_m4] decode windows slots=1 slices=338 buffers=9264 declared_MB=9740.15 fallbacks=0\n"
        reads = ("[RUN1_COLD] METAL/CYC gpu_ms=1.0 decode_misses trunk=32 draft=8\n"
                 "[RUN1_COLD] READS/CYC trunk_MB=4.000 trunk_ms=3.000 draft_MB=1.875 draft_ms=1.000 other_MB=0.000\n"
                 "[RUN1_COLD] PROFILE/CYC | SSD=4.0 (5.9 MB, 1.47 GB/s)\n")
        control = reads + self.log.replace("=== ANEMLL", early + window + "=== ANEMLL")
        log = io + control
        self.path.write_text(log)
        self.assertIn("Metal IO 32 experts", self.report(check, True, early_reader="metal"))
        with self.assertRaisesRegex(ValueError, "unexpected Metal IO"):
            self.report(check, False, early_reader="pread")
        self.path.write_text(control)
        self.assertIn("18 batches", self.report(check, True, early_reader="pread"))
        prediction = ("[q4h_m4] history model wide=1 predicted=312 observed=312 history=273 observe_ms=0.330\n"
                      "[q4h_m4] read deadlines distance=1 ready=6 late=1 window_us=100.00 early_us=80.00 late_us=5.00\n"
                      "[q4h_m4] next reads cap=8 passes=312 used=7/9 requested=9000000 reused=7000000 "
                      "failures=0 join_ms=1.000 plan_ms=7.000\n")
        worker = ("[q4h_m4] parallel demand batches=18 misses=32 bytes=23000000 saved=7000000 "
                  "elapsed_ms=23.800 wait_ms=13.200 drain_ms=0.200\n")
        single = control.replace(early, "").replace("layers=6", "layers=1").replace("calls=368", "calls=8")
        combined = worker + prediction + single
        adaptive = ("[q4h_m4] read window cutoff=40 samples=8 selected=13 trimmed=4 limited=3 "
                    "extra=2/3 ready=1 extra_bytes=3000000 saved=2000000 "
                    "gdn_us=1410.70 qsa_us=2360.10 GBps=3.987\n")
        self.path.write_text(adaptive + combined)
        self.assertIn("extra ready 1/2", self.report(check, True, read_window=40))
        for cutoff in (0, 55):
            with self.assertRaisesRegex(ValueError, "read window"):
                self.report(check, True, read_window=cutoff)
        ordinary = adaptive.replace("cutoff=40", "cutoff=55").replace("extra=2/3 ready=1", "extra=0/0 ready=0")
        ordinary = ordinary.replace("3000000", "0").replace("2000000", "0")
        self.path.write_text(ordinary + combined)
        self.assertIn("read window 55%", self.report(check, True, read_window=55))
        for prefix in ("", adaptive * 2, adaptive.replace("limited=3", "limited=0"),
                       adaptive.replace("samples=8", "samples=1"), adaptive.replace("trimmed=4", "trimmed=2"),
                       adaptive.replace("extra=2/3", "extra=4/6"), adaptive.replace("ready=1", "ready=3"),
                       adaptive.replace("3000000", "9999999"), adaptive.replace("saved=2000000", "saved=0"),
                       adaptive.replace("qsa_us=2360", "qsa_us=3500"), adaptive.replace("3.987", "4.999")):
            self.path.write_text(prefix + combined)
            with self.assertRaisesRegex(ValueError, "read window"):
                self.report(check, True, read_window=40)
        self.path.write_text(adaptive.replace("cutoff=40", "cutoff=55") + combined)
        with self.assertRaisesRegex(ValueError, "read window"):
            self.report(check, True)
        self.path.write_text(combined)
        self.assertIn("parallel demand 18 batches", self.report(check, True, parallel_demand=True))
        with self.assertRaisesRegex(ValueError, "parallel demand"):
            self.report(check, False, parallel_demand=False)
        for bad in (prediction + single, worker + combined, combined.replace("misses=32", "misses=33"),
                    combined.replace("bytes=23000000", "bytes=24000000"),
                    combined.replace("saved=7000000", "saved=8000000"),
                    combined.replace("batches=18", "batches=33"), combined.replace("23.800", "23.900"),
                    combined.replace("13.200", "500.000"), combined.replace(prediction, "")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "parallel demand"):
                self.report(check, False, parallel_demand=True)
        for bad in (control, io + log, log.replace("errors=0", "errors=1"),
                    log.replace("experts=32", "experts=31"), log.replace("32000000", "31990000"),
                    log.replace(io, io.replace("batches=18", "batches=17")),
                    log.replace("9.20 ms", "25.00 ms"),
                    log.replace(early, ""), log.replace(early, early + early),
                    log.replace("24.00 ms", "25.00 ms"), log.replace("batches=18", "batches=36")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "Metal IO|early decode reads"):
                self.report(check, False, early_reader="metal")

    def test_runtime_cache_rebuild(self):
        retry = "[CoreAICache] FALLBACK RECOMPILE: rebuilding\n"
        for log in [retry + self.log, self.log.splitlines(keepends=True)[0] + retry + self.log]:
            self.path.write_text(log)
            with self.assertRaisesRegex(ValueError, "repeat after CoreAI compilation"):
                self.report(check, True)

    def test_hot_windows(self):
        request = "[q4h_m4] expert residency views=480 bytes=470000000 cap=536870912 setup=8.54 ms\n"
        usage = "[q4h_m4] hot windows slots=12 references=2080/9264\n"
        summary = "[q4h_m4] decode windows slots=1 slices=528 buffers=9264 declared_MB=9740.15 fallbacks=0\n"
        log = request + self.log.replace("[RUN1_COLD] DECODE", usage + "[RUN1_COLD] DECODE")
        log = log.replace("=== ANEMLL", summary + "=== ANEMLL")
        self.path.write_text(log)
        self.assertIn("2080/9264 references", self.report(check, True, hot_expert_slots=12))
        self.path.write_text(log.replace("slots=12 references", "slots=40 layers=12 references"))
        self.assertIn("2080/9264 references", self.report(check, True, hot_expert_slots=40, hot_expert_layers=12))
        with self.assertRaisesRegex(ValueError, "expert residency"):
            self.report(check, False, hot_expert_slots=12)
        self.path.write_text(log)
        for kwargs in (dict(hot_expert_slots=11), dict(hot_expert_slots=17),
                       dict(hot_expert_slots=12, require_decode_residency=True),
                       dict(hot_expert_slots=12, decode_window_slots=2), dict(decode_window_slots=1)):
            with self.assertRaisesRegex(ValueError, "expert residency"):
                self.report(check, False, **kwargs)
        for bad in (log.replace(request, ""), request + log, log.replace(usage, ""),
                    log.replace("480", "479"), log.replace("470000000", "537000000"),
                    log.replace("slots=12", "slots=11"), log.replace("2080/9264", "0/9264"),
                    log.replace("2080/9264", "4200/9264"), log.replace("2080/9264", "2080/9263"),
                    log.replace(usage, usage * 2), log.replace(usage, "").replace("[RUN1_COLD] CYCLE 8",
                                                                               usage + "[RUN1_COLD] CYCLE 8")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "expert residency"):
                self.report(check, False, hot_expert_slots=12)

    def test_reject_bad_run(self):
        for old, new in (("mode=2", "mode=0"), ("h19p", "other"), ("count=17847", "count=1024"),
                         ("CYCLE 2 ", "CYCLE 3 "), ("tokens=5", "tokens=4"),
                         ("read_MB=5", "read_MB=4"), ("wall=50", "wall=80"),
                         ("accepted=39", "accepted=40"), ("32d08002", "12345678"),
                         ("PASSKEY PASS", "PASSKEY MISSING"), ("DONE", "ERROR")):
            with self.subTest(old=old):
                self.path.write_text(self.log.replace(old, new))
                with self.assertRaises(ValueError):
                    check(self.path, False)

    def test_draft_reads_in_profile(self):
        records = ("[RUN1_COLD] PROFILE/CYC (50.0 ms) | SSD=4.0 (5.8 MB, 1.45 GB/s) | PLE=0.1\n"
                   "[RUN1_COLD] READS/CYC trunk_MB=4.800 trunk_ms=3.000 "
                   "draft_MB=1.000 draft_ms=1.000 other_MB=0.075\n")
        log = self.log.replace("[RUN1_COLD] WORK", records + "[RUN1_COLD] WORK")
        self.path.write_text(log)
        self.assertIn("expert reads 1.45 GB/s", self.report(check, True))
        for old, new in (("1.45 GB/s", "1.93 GB/s"), ("draft_ms=1", "draft_ms=0"),
                         ("io=4.00", "io=3.00"), ("other_MB=0.075", "other_MB=0.000"),
                         ("SSD=4.0", "SSD=3.0"), ("5.8 MB", "5.9 MB")):
            self.path.write_text(log.replace(old, new))
            with self.assertRaisesRegex(ValueError, "read accounting"):
                self.report(check, False)

    def test_diverse_cache(self):
        header = ("[q4h] diverse cache slots=160 layers=0,14,39 min=96 total=4439 bytes=4361601024\n"
                  "ClassLRU=96..160/layer (4439 total, 4159.5 MiB exact-slab, HL=128 water-fill)\n"
                  "[q4h_hybrid_pf] cold seed limit=84\n")
        seed = "[q4h_hybrid_pf] diverse seed slots=160 layer0=160 layer14=160 layer39=155 regular=2973 overflow=0\n"
        log = header + seed
        self.assertEqual(verify_diverse_cache(log), (160, 84))
        self.assertEqual(verify_diverse_cache(log, 160), (160, 84))
        self.assertEqual(verify_diverse_cache(self.log, 0), (0, None))
        for n in (0, 144, 192):
            with self.assertRaisesRegex(ValueError, "diverse cache"):
                verify_diverse_cache(log, n)
        for bad in (self.log, seed, header, log+seed, seed+header, log.replace("min=96", "min=95"),
                    log.replace("4361601024", "4361601025"), log.replace("4159.5", "4159.6"),
                    log.replace("layer0=160", "layer0=161"), log.replace("layer14=160", "layer14=0"),
                    log.replace("layer39=155", "layer39=84"), log.replace("2973", "3109"),
                    log.replace("overflow=0", "overflow=1"), log.replace("0,14,39","0,13,39")):
            with self.assertRaisesRegex(ValueError, "diverse cache"):
                verify_diverse_cache(bad, 160)

    def test_draft_mass_budget(self):
        line = ("[q4h_m4] draft router drop_pct=15 steps=31 reduced=4 cold=32 fetched=16 "
                "peak_ppm=150000 total_ppm=455000 failures=0\n")
        reads = ("[RUN1_COLD] METAL/CYC stats | decode_misses trunk=32 draft=16\n"
                 "[RUN1_COLD] PROFILE/CYC (50.0 ms) | SSD=4.0 (5.8 MB, 1.45 GB/s) | PLE=0.1\n"
                 "[RUN1_COLD] READS/CYC trunk_MB=2.261 trunk_ms=3.000 "
                 "draft_MB=3.539 draft_ms=1.000 other_MB=0.075\n")
        history = "[RUN1_COLD] HISTORY drafted=9 accepted=9 min=3 consensus=1\n"
        log = line + reads + history + self.log
        self.path.write_text(log)
        self.assertIn("peak 15.000%", self.report(check, True, draft_drop_pct=15))
        self.assertIn("changed 4/31", self.report(check, False))
        for kwargs in (dict(draft_drop_pct=14), dict(draft_miss_cap=2), dict(draft_weights="resident"),
                       dict(draft_drop_pct=15, draft_miss_cap=2)):
            with self.assertRaisesRegex(ValueError, "draft router"):
                self.report(check, False, **kwargs)
        for bad in (line + log, reads + self.log, log.replace("failures=0", "failures=1"),
                    log.replace("steps=31", "steps=40"), log.replace("reduced=4", "reduced=1"),
                    log.replace("150000", "150001"), log.replace("455000", "149999"),
                    log.replace("455000", "600001"), log.replace("3.539", "3.53"),
                    log.replace("cold=32", "cold=45"), log.replace("fetched=16", "fetched=10"),
                    log.replace("drop_pct=15", "cap=2")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "draft router"):
                self.report(check, False, draft_drop_pct=15)
        self.path.write_text(log.replace("reduced=4 cold=32", "reduced=0 cold=16")
                             .replace("150000", "0").replace("455000", "0"))
        self.assertIn("changed 0/31", self.report(check, True, draft_drop_pct=15))

    def test_draft_only_router(self):
        line = "[q4h_m4] draft router cap=2 steps=40 reduced=4 cold=32 fetched=16 startup=6 failures=0\n"
        reads = ("[RUN1_COLD] METAL/CYC stats | decode_misses trunk=32 draft=16\n"
                 "[RUN1_COLD] PROFILE/CYC (50.0 ms) | SSD=4.0 (5.8 MB, 1.45 GB/s) | PLE=0.1\n"
                 "[RUN1_COLD] READS/CYC trunk_MB=2.261 trunk_ms=3.000 "
                 "draft_MB=3.539 draft_ms=1.000 other_MB=0.075\n")
        log = line + reads + self.log
        self.path.write_text(log)
        self.assertIn("16 expert substitutions", self.report(check, True, draft_miss_cap=2))
        with self.assertRaisesRegex(ValueError, "draft router"):
            self.report(check, False, draft_miss_cap=3)
        with self.assertRaisesRegex(ValueError, "draft router"):
            self.report(check, False, draft_weights="resident")
        for bad in (line + log, reads + self.log, log.replace("failures=0", "failures=1"),
                    log.replace("steps=40", "steps=39"), log.replace("reduced=4", "reduced=5"),
                    log.replace("cold=32", "cold=48"), log.replace("draft=16", "draft=12"),
                    log.replace("startup=6", "startup=5"), log.replace("3.539", "3.53")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "draft router"):
                self.report(check, False, draft_miss_cap=2)
        history = "[RUN1_COLD] HISTORY drafted=9 accepted=9 min=3 consensus=1\n"
        self.path.write_text(history + log.replace("steps=40", "steps=31"))
        self.assertIn("changed 4/31", self.report(check, True))
        self.path.write_text(history + log)
        with self.assertRaisesRegex(ValueError, "draft router"):
            self.report(check, False)
        self.path.write_text(history.replace("=9", "=0") + log)
        self.assertIn("changed 4/40", self.report(check, True))
        self.path.write_text(history.replace("drafted=9", "drafted=0") + log)
        with self.assertRaisesRegex(ValueError, "consensus counts"):
            self.report(check, False)

    def test_ranked_draft_experts(self):
        seed = ("[q4h_hybrid_pf] MTP seed limit=48 rows=55 slots=48 bytes=84934656 "
                "route_ms=2.010 load_ms=34.501\n")
        reads = ("[RUN1_COLD] METAL/CYC stats | decode_misses trunk=32 draft=8\n"
                 "[RUN1_COLD] PROFILE/CYC (50.0 ms) | SSD=4.0 (5.8 MB, 1.45 GB/s) | PLE=0.1\n"
                 "[RUN1_COLD] READS/CYC trunk_MB=4.031 trunk_ms=3.000 "
                 "draft_MB=1.769 draft_ms=1.000 other_MB=0.075\n")
        used = "[q4h_m4] MTP seed used=27 slots=48\n"
        log = seed + self.log.replace("20.178", "20.263").replace("[RUN1_COLD] WORK", reads + "[RUN1_COLD] WORK")
        log = log.replace("=== ANEMLL", used + "=== ANEMLL")
        self.path.write_text(log)
        self.assertIn("MTP seed used 27/48", self.report(check, True, mtp_seed=48))
        head = ("[q4h_m4] NAX prefill attention keys=64\n"
                "[q4h_hybrid_pf] n_tok=17847 step_cap=8960 seq_pf=1 (nax=1)\n"
                "[ANE_SH] cumulative p3072 calls=90 join=10.2 ms\n"
                "[ANE_SH] cumulative p3072 calls=180 join=20.3 ms\n")
        totals = ("[q4h_m4] ANE shared prefill tiles=180 p3072_calls=180 token_layers=535410\n"
                  "[q4h_m4] Accelerate KV tail calls=20 token_layers=550 convert+gemm=10.2 ms\n"
                  "[q4h_m4] Accelerate PLE calls=10 gemm=120.3 ms join=0.0 ms\n")
        self.path.write_text(head + log.replace("4320", "4500").replace(used, totals + used))
        self.assertIn("MTP seed used 27/48", self.report(check, True, require_hybrid_prefill=True))
        self.assertIn("Accelerate KV 550", self.report(check, True, require_hybrid_prefill=True, mtp_seed=48))
        for kwargs in (dict(mtp_seed=47), dict(mtp_seed=129), dict(draft_weights="cached"),
                       dict(mtp_seed=48, draft_weights="resident")):
            with self.assertRaisesRegex(ValueError, "MTP seed"):
                self.report(check, False, **kwargs)
        for bad in (log.replace(seed, ""), log.replace(used, ""), seed + log,
                    log.replace(used, used * 2), log.replace(used, used + totals),
                    log.replace("rows=55", "rows=54"),
                    log.replace("used=27", "used=49"), log.replace("84934656", "84934655"),
                    log.replace("20.263", "20.178"), log.replace("34.501", "25000.000"),
                    log.replace("slots=48", "slots=47", 1), log.replace("draft=8", "draft=7"),
                    log.replace(seed, "").replace("TEXT:\n", "TEXT:\n" + seed)):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "MTP seed"):
                self.report(check, False, mtp_seed=48)

    def test_direct_draft_accesses(self):
        mapped = "[q4h_m4] MTP direct 432.1 MiB GGUF view, 589824 bytes/projection/expert\n"
        resident = "[q4h_m4] MTP resident 432 MiB, 256 experts ready\n"
        tail = "[q4h_m4] MTP direct drafts=40 routed_MB=566.23 (logical projection accesses)\n"
        log = self.log.replace("=== ANEMLL", tail + "=== ANEMLL")
        history = "[RUN1_COLD] HISTORY drafted=6 accepted=6 min=3 consensus=1\n"
        self.path.write_text("[RUN1_COLD] HISTORY drafted=6 accepted=6\n" + self.log)
        self.report(check, False)
        with self.assertRaisesRegex(ValueError, "consensus record"):
            self.report(check, False, draft_prefix=32768, consensus_min=3)
        mixed = history + resident + log.replace("drafts=40 routed_MB=566.23", "drafts=34 routed_MB=481.30")
        self.path.write_text(mixed)
        self.assertIn("34 direct drafts", self.report(check, False))
        self.path.write_text(history + resident + log)
        with self.assertRaisesRegex(ValueError, "draft expert count"):
            self.report(check, False)
        for mode, marker in (("mapped", mapped), ("resident", resident)):
            self.path.write_text(marker + log)
            self.assertIn("40 direct drafts", self.report(check, False, draft_weights=mode))
            for bad in (log, marker + self.log, mapped + resident + log,
                        marker + log.replace("566.23", "560.23"), marker + log.replace("drafts=40", "drafts=39")):
                self.path.write_text(bad)
                with self.assertRaisesRegex(ValueError, "draft"):
                    self.report(check, False, draft_weights=mode)
        self.path.write_text(self.log)
        self.report(check, True, draft_weights="cached")

    def test_draft_prefix(self):
        line = ("[q4h_m4] draft vocabulary prefix=32768 prompt=75 punctuation=625 rows=33468 "
                "calls=40 extra_wins=3 extra_accepted=2 setup=1.50 ms\n")
        log = line + self.log
        self.path.write_text(log)
        self.assertIn("2/3 extra proposals accepted", self.report(check, True, draft_prefix=32768))
        for broken in (self.log, line + log, log.replace("prefix=32768", "prefix=73728"),
                       log.replace("33468", "33467"), log.replace("calls=40", "calls=39"),
                       log.replace("wins=3", "wins=4"), log.replace("extra_accepted=2", "extra_accepted=4"),
                       log.replace("1.50 ms", "25001.00 ms"),
                       log.replace("prompt=75", "prompt=0").replace("33468", "33393"),
                       self.log.replace("TEXT:\n", "TEXT:\n" + line)):
            self.path.write_text(broken)
            with self.assertRaisesRegex(ValueError, "draft vocabulary"):
                self.report(check, False, draft_prefix=32768)

    def test_expert_grids(self):
        marker = "[q4h] MoE FP16 grid projections=108/123\n"
        self.path.write_text(marker + self.log)
        self.assertIn("108/123", self.report(check, True, fp_grid=True))
        with self.assertRaisesRegex(ValueError, "FP16 grid"):
            self.report(check, True, fp_grid=False)
        for bad in ("", marker * 2, marker.replace("108", "47"), marker.replace("123", "120"),
                    marker.replace("108", "109"), marker.replace("projections", "unsupported")):
            self.path.write_text(bad + self.log)
            with self.assertRaisesRegex(ValueError, "FP16 grid"):
                self.report(check, True, fp_grid=True)
        self.path.write_text(marker.replace("108", "47") + self.log)
        self.assertIn("47/123", self.report(check, True))
        self.path.write_text(self.log + marker)
        with self.assertRaisesRegex(ValueError, "FP16 grid"):
            self.report(check, True)

    def test_draft_forms(self):
        vocab = ("[q4h_m4] draft vocabulary prefix=16384 prompt=80 punctuation=2500 rows=18964 "
                 "calls=40 extra_wins=3 extra_accepted=2 setup=1.50 ms\n")
        forms = "[q4h_m4] draft forms exact=40 variants=40 budget=4096\n"
        log = vocab + forms + self.log
        self.path.write_text(log)
        self.assertIn("40 alternate", self.report(check, True, draft_prefix=16384, draft_forms=True))
        hints = "[q4h_m4] draft recent window=64 rows=35 replacements=3 accepted=2\n"
        self.path.write_text(hints + log)
        self.assertIn("recent draft accepted 2/3", self.report(check, True))
        with self.assertRaisesRegex(ValueError, "unexpected recent"):
            self.report(check, True, draft_prefix=16384, draft_forms=True)
        with self.assertRaisesRegex(ValueError, "draft forms"):
            self.report(check, True, draft_prefix=16384, draft_forms=False)
        for bad in (vocab+self.log, forms+log, log.replace("exact=40", "exact=39"),
                    log.replace("prefix=16384", "prefix=32768"),
                    log.replace("2500", "4017").replace("18964", "20481"),
                    log.replace("variants=40", "variants=257").replace("prompt=80", "prompt=297")
                    .replace("18964", "19181")):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "draft forms"):
                self.report(check, True, draft_prefix=16384, draft_forms=True)

    def test_recent_drafts(self):
        vocab = ("[q4h_m4] draft vocabulary prefix=32768 prompt=75 punctuation=625 rows=33468 "
                 "calls=40 extra_wins=3 extra_accepted=2 setup=1.50 ms\n")
        line = "[q4h_m4] draft recent window=64 rows=35 replacements=3 accepted=2\n"
        log = vocab + line + self.log
        opts = dict(draft_prefix=32768, require_recent_draft=True)
        self.path.write_text(log)
        self.assertIn("recent draft accepted 2/3", self.report(check, True, **opts))
        verb = "[q4h_m4] draft verb replacements=1 accepted=1\n"
        self.path.write_text(verb + log)
        self.assertIn("draft verb accepted 1/1", self.report(check, False, require_verb_hint=True, **opts))
        with self.assertRaisesRegex(ValueError, "unexpected draft verb"):
            self.report(check, False, **opts)
        for bad in (log, verb * 2 + log, verb.replace("accepted=1", "accepted=0") + log,
                    verb.replace("accepted=1", "accepted=2") + log,
                    verb.replace("1 accepted=1", "38 accepted=38") + log):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "draft verb"):
                self.report(check, False, require_verb_hint=True, **opts)
        self.path.write_text(log)
        with self.assertRaisesRegex(ValueError, "unexpected recent draft"):
            self.report(check, False, draft_prefix=32768)
        with self.assertRaisesRegex(ValueError, "needs a draft prefix"):
            self.report(check, False, require_recent_draft=True)
        for bad in (vocab + self.log, line + log, log.replace("rows=35", "rows=65"),
                    log.replace("rows=35", "rows=0"), log.replace("window=64", "window=128"),
                    log.replace("3 accepted=2", "3 accepted=1"), log.replace("3 accepted=2", "3 accepted=4"),
                    log.replace("3 accepted=2", "41 accepted=40"), log.replace("3 accepted=2", "0 accepted=0"),
                    vocab + self.log.replace("TEXT:\n", "TEXT:\n" + line)):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "recent draft"):
                self.report(check, False, **opts)

    def test_consensus_drafts(self):
        vocab = ("[q4h_m4] draft vocabulary prefix=32768 prompt=75 punctuation=625 rows=33468 "
                 "calls=31 extra_wins=3 extra_accepted=2 setup=1.50 ms\n")
        line = "[RUN1_COLD] HISTORY drafted=9 accepted=9 min=3 consensus=1\n"
        log = vocab + line + self.log
        opts = dict(draft_prefix=32768, consensus_min=3)
        self.path.write_text(log)
        self.assertIn("neural drafts 30/31", self.report(check, True, **opts))
        with self.assertRaisesRegex(ValueError, "unexpected history"):
            self.report(check, True, draft_prefix=32768)
        for bad in (line + log, vocab + self.log, log.replace("min=3", "min=4"),
                    log.replace("consensus=1", "consensus=0"), log.replace("calls=31", "calls=40"),
                    log.replace("accepted=9", "accepted=7"), log.replace("accepted=9", "accepted=10"),
                    log.replace("accepted=9", "accepted=8"), log.replace("drafted=9", "drafted=41"),
                    vocab + self.log.replace("TEXT:\n", "TEXT:\n" + line)):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "history|draft vocabulary"):
                self.report(check, False, **opts)
        self.path.write_text(log.replace("accepted=9", "accepted=8").replace("extra_accepted=2", "extra_accepted=3"))
        self.assertIn("neural drafts 31/31", self.report(check, True, **opts))
        # The final cycle can reject a copied token. Index positions advance
        # by committed tokens, while only neural calls scan the context.
        steps = [4] * 7 + [3]
        lengths = [17847 + 6 * i + k + 1 for i, n in enumerate(steps) for k in range(n)]
        index = (f"[q4h_m4] draft index calls=31 visible={sum(lengths)} "
                 f"selected={sum(2048 + v % 4 for v in lengths)}\n")
        sync = "".join(f"[q4h_m4] draft sync steps={n} waits={2*n} route_ms=0.5 output_ms=0.2\n"
                       for n in steps)
        self.path.write_text(index + sync + self.path.read_text())
        self.assertIn("draft index 31 proposals", self.report(check, True, require_draft_index=True, **opts))
        self.path.write_text(index + sync + log)
        with self.assertRaisesRegex(ValueError, "draft index"):
            self.report(check, True, require_draft_index=True, **opts)

    def test_retained_experts(self):
        seed = ("[q4h_hybrid_pf] cold seed limit=96\n"
                "[q4h_hybrid_pf] seeded 3000.0 MiB of decode experts (last 40 tokens, reserve 1280 MiB)\n"
                "[q4h_hybrid_pf] router seed limit=4 layers=38 extra_slots=110 rank_ms=3.55\n")
        one = "[q4h_m4] retained experts layer=39 bytes=346079232 batches=8 rows=48\n"
        both = one.replace("39", "38") + one
        self.path.write_text(seed + both + self.log)
        self.assertIn("retained 2 expert layers", self.report(check, True, retain_tail=2, router_seed=4))
        for count in (0, 1, 3):
            with self.assertRaisesRegex(ValueError, "retained expert"):
                self.report(check, False, retain_tail=count)
        self.path.write_text(seed.replace("layers=38", "layers=39") + one + self.log)
        self.report(check, True, retain_tail=1, router_seed=4)
        view = "[q4h_m4] projection views layer=39 binds=8 regions=192 bytes=87031808\n"
        self.path.write_text(view + one + self.log)
        self.assertIn("192 regions", self.report(check, True, retain_tail=1, projection_views=True))
        with self.assertRaisesRegex(ValueError, "projection views"):
            self.report(check, False, retain_tail=1, projection_views=False)
        for bad in ("", view * 2, view.replace("39", "38"), view.replace("binds=8", "binds=7"),
                    view.replace("192", "193"), view.replace("87031808", "16384")):
            self.path.write_text(bad + one + self.log)
            with self.assertRaisesRegex(ValueError, "projection views"):
                self.report(check, False, retain_tail=1, projection_views=True)
        for bad in ("", one, one * 2, both.replace("rows=48", "rows=47"),
                    both.replace("batches=8", "batches=7"), both.replace("346079232", "0")):
            self.path.write_text(seed + bad + self.log)
            with self.assertRaisesRegex(ValueError, "retained expert"):
                self.report(check, False, retain_tail=2, router_seed=4)
        self.path.write_text(seed.replace("layers=38", "layers=40") + both + self.log)
        with self.assertRaisesRegex(ValueError, "router seed"):
            self.report(check, False, retain_tail=2, router_seed=4)

    def test_router_seed(self):
        base = ("[q4h_hybrid_pf] cold seed limit=96\n"
                "[q4h_hybrid_pf] seeded 3235.7 MiB of decode experts (last 40 tokens, reserve 1280 MiB)\n")
        line = "[q4h_hybrid_pf] router seed limit=4 layers=40 extra_slots=118 rank_ms=3.55\n"
        log = base + line + self.log
        self.path.write_text(log)
        self.assertIn("118 extra slots", self.report(check, True, router_seed=4))
        full = log.replace("limit=96", "limit=48").replace("3235.7", "1802.2").replace("extra_slots=118", "extra_slots=0")
        self.path.write_text(full)
        self.assertIn("0 extra slots", self.report(check, True, router_seed=4, seed_limit=48))
        self.path.write_text(full.replace("1802.2", "1801.8"))
        with self.assertRaisesRegex(ValueError, "router seed"):
            self.report(check, True, router_seed=4, seed_limit=48)
        wide = log.replace("limit=4", "limit=16").replace("extra_slots=118", "extra_slots=640")
        self.path.write_text(wide)
        self.assertIn("640 extra slots", self.report(check, True, router_seed=16))
        self.path.write_text(wide.replace("limit=96", "limit=128"))
        self.assertIn("640 extra slots", self.report(check, True, router_seed=16, seed_limit=128))
        for limit in (None, 96, 127, 129):
            with self.assertRaisesRegex(ValueError, "router seed"):
                self.report(check, False, router_seed=16, seed_limit=limit)
        for bad, requested in ((wide, 4), (wide.replace("640", "641"), 16),
                               (wide.replace("limit=16", "limit=17"), 17)):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "router seed"):
                self.report(check, False, router_seed=requested)
        for bad in (line + self.log, base + self.log, line + log, base + log,
                    log.replace("layers=40", "layers=39"), log.replace("limit=4", "limit=3"),
                    log.replace("118", "161"), log.replace("118", "0"), log.replace("3.55", "30000.00"),
                    log.replace("1280", "1260"), log.replace("limit=96", "limit=80"),
                    base + self.log.replace("TEXT:\n", "TEXT:\n" + line)):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "router seed"):
                self.report(check, False, router_seed=4)

    def test_proportional_seed(self):
        base = ("[q4h_hybrid_pf] cold seed limit=128\n"
                "[q4h_hybrid_pf] seeded 3286.6 MiB of decode experts (last 40 tokens, reserve 1280 MiB)\n"
                "[q4h_hybrid_pf] router seed limit=16 layers=40 extra_slots=240 rank_ms=3.55\n")
        fill = "[q4h_hybrid_pf] proportional seed percent=80 filled=3500 cap=3560 overflow=0\n"
        self.path.write_text(base + fill + self.log)
        opts = dict(router_seed=16, seed_limit=128)
        self.assertIn("3500/3560 slots", self.report(check, True, **opts, seed_percent=80))
        for bad in ("", fill + fill, fill.replace("80", "79"), fill.replace("3500", "3561"),
                    fill.replace("3560", "5121"), fill.replace("overflow=0", "overflow=1")):
            self.path.write_text(base + bad + self.log)
            with self.assertRaisesRegex(ValueError, "proportional seed"):
                self.report(check, True, **opts, seed_percent=80)
        self.path.write_text(base + fill + self.log)
        with self.assertRaisesRegex(ValueError, "unexpected proportional"):
            self.report(check, True, **opts)

    def test_deferred_router_seed(self):
        limit = "[q4h_hybrid_pf] cold seed limit=96\n"
        last = "[ANE_SH] cumulative p3072 calls=180 join=20.3 ms\n"
        tail = "[q4h_hybrid_pf] tail seed layers=2 filled=192 requested=192 ms=39.689\n"
        summary = ("[q4h_hybrid_pf] seeded 3382.5 MiB of decode experts (last 40 tokens, reserve 1280 MiB)\n"
                   "[q4h_hybrid_pf] router seed limit=16 layers=40 extra_slots=352 rank_ms=4.68\n")
        log = limit + last + tail + summary + self.log
        self.path.write_text(log)
        self.assertIn("filled 192", self.report(check, True, router_seed=16, require_tail_seed=True))
        for n in (None, 4):
            with self.assertRaisesRegex(ValueError, "tail seed"):
                self.report(check, False, router_seed=n, require_tail_seed=True)
        for bad in (log.replace(tail, ""), log.replace(tail, tail * 2),
                    log.replace(last + tail, tail + last), log.replace(tail + summary, summary + tail),
                    log.replace("layers=2", "layers=0"), log.replace("layers=2", "layers=3"),
                    log.replace("192", "193"), log.replace("192", "0"), log.replace("filled=192", "filled=91"),
                    log.replace("39.689", "0.000"), log.replace("39.689", "28000.1"),
                    log.replace(tail, "").replace("TEXT:\n", "TEXT:\n" + tail)):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "tail seed"):
                self.report(check, False, router_seed=16, require_tail_seed=True)
        self.path.write_text(log.replace("filled=192", "filled=100"))
        with self.assertRaisesRegex(ValueError, "tail seed"):
            self.report(check, False, router_seed=16)

    def test_passage_seed(self):
        head = ("[q4h_hybrid_pf] cold seed limit=96\n"
                "[q4h_hybrid_pf] seeded 3213.1 MiB of decode experts (last 40 tokens, reserve 1280 MiB)\n"
                "[q4h_hybrid_pf] passage rerank_only=0 matches=11 layers=12 extra_slots=105\n")
        log = head + self.log
        rerank = log.replace("only=0", "only=1").replace("slots=105", "slots=0")
        for mode, valid in (("expand", log), ("rerank", rerank)):
            self.path.write_text(valid)
            self.assertIn("12 layers", self.report(check, True, passage_seed=mode))
        for bad in (self.log, head + log, log.replace("matches=11", "matches=3"),
                    log.replace("layers=12", "layers=11"), log.replace("limit=96", "limit=80"),
                    log.replace("slots=105", "slots=193"), log.replace("3213.1", "0.0"), rerank):
            self.path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "passage"):
                self.report(check, False, passage_seed="expand")
        self.path.write_text(rerank.replace("slots=0", "slots=1"))
        with self.assertRaisesRegex(ValueError, "passage"):
            self.report(check, False, passage_seed="rerank")

    def test_warm_seed_pages(self):
        head = ("[q4h_hybrid_pf] warm seed slots=24 bytes=100663296 elapsed=21.31 ms\n"
                "[q4h_hybrid_pf] seeded 96.0 MiB of decode experts\n")
        self.path.write_text(head + self.log)
        self.assertIn("96.0 MiB", self.report(check, False, warm_seed_slots=24))
        for bad in ("", head + head, head.replace("slots=24", "slots=1"),
                    head.replace("96.0", "94.0"), head.replace("100663296", "0")):
            self.path.write_text(bad + self.log)
            with self.assertRaisesRegex(ValueError, "warmup"):
                self.report(check, False, warm_seed_slots=24)

    def test_aligned_projection_count(self):
        head = "[RUN1_COLD] METAL/CYC trunk_ms=10.00 experts_ms=15.00 | decode_misses trunk=100 draft=18\n"
        tail = "[q4h_m4] aligned reads projections=300 extra_bytes=6300000 fallbacks=0\n"
        log = head + self.log.replace("=== ANEMLL", tail + "=== ANEMLL")
        self.path.write_text(log)
        self.assertIn("6.300 MB padding", self.report(check, False, require_aligned_reads=True))
        for old, new in ((tail, ""), ("trunk=100", "trunk=99"),
                         ("6300000", "10000000"), ("fallbacks=0", "fallbacks=1")):
            self.path.write_text(log.replace(old, new))
            with self.assertRaisesRegex(ValueError, "aligned reads"):
                self.report(check, False, require_aligned_reads=True)

    def test_optional_task_counters(self):
        pre = "[RUN1_COLD] TASK prefill unavailable\n"
        dec = ("[RUN1_COLD] TASK decode interrupt_wakeups=456 idle_wakeups=0 "
               "gpu_raw=n/a energy_raw=12345678901\n")
        self.path.write_text(pre + dec + self.log)
        report = self.report(check, True)
        self.assertIn("task prefill unavailable", report)
        self.assertIn("gpu_raw=n/a energy_raw=12345678901", report)
        for bad in (dec, dec + pre, pre + dec + dec, pre + dec.replace("12345678901", "0")):
            self.path.write_text(bad + self.log)
            with self.assertRaises(ValueError):
                self.report(check, False)

    def test_distinct_subsystem_timelines(self):
        names = "start duration process process-name cpu-instructions cpu-impact gpu-impact"
        cols = "".join(f"<col><mnemonic>{n}</mnemonic></col>" for n in names.split())
        cpu = ('<row><start>0</start><duration>1000000000</duration>'
               '<process id="1"/><name id="2">AnemllForge</name><count>2000000000</count>'
               '<score>4</score><sentinel/></row>')
        gpu = ('<row><start>500000000</start><duration>2000000000</duration>'
               '<process ref="1"/><name ref="2"/><count>0</count><sentinel/><score>6</score></row>')
        schema = f'<schema name="ProcessSubsystemPowerImpact">{cols}</schema>'
        self.path.write_text(f'<node>{schema}{cpu}{gpu}{gpu}</node>')
        result = self.report(power_impact)
        self.assertIn("2.00 billion CPU instructions", result)
        self.assertIn("cpu-impact 4.00 score·s over 1.00 s", result)
        self.assertIn("gpu-impact 12.00 score·s over 2.00 s", result)
        for extra in ("", gpu + gpu.replace(">6<", ">1<")):
            self.path.write_text(f'<node>{schema}{cpu}{extra}</node>')
            with self.assertRaisesRegex(ValueError, "gpu-impact"):
                power_impact(self.path)


if __name__ == "__main__":
    unittest.main()
