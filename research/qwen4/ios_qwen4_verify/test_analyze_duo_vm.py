"""Check the boundaries used for the cold Duo cache sweep."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analyze_duo_vm import cycle_vm, head_pages, snapshots, verification_windows
from summarize_duo_progress import (report_hit_pages, report_selective_warm, report_tile_runs,
                                    report_tiles, report_wait_layers, tile_pairs)


def sample(name, pageins, decompress):
    return f"[MEM {name:<20}] fp=1234.5 MiB | avail=2 comp= 76.5 ext=3 pageins={pageins} decomp={decompress}\n"


class VmChecks(unittest.TestCase):
    def test_tile_runs_exclude_install_and_pool_by_time(self):
        rows = [dict(source="DUO_VERIFY_NO_WARM.csv", trial=str(i + 1), first_install=str(int(i == 0)),
                     verify_cols=cols, hit_pages="0", observed_rows="12 12 11 7 8", chain="1", parallel="1",
                     pf_ms="25000", decode_ms=dt, exposed_ms="300", before_ms="15")
                for i, (cols, dt) in enumerate(zip(("16", "64", "16", "16", "64"),
                                                   ("9999", "1000", "1250", "1750", "1000")))]
        with redirect_stdout(StringIO()) as out:
            report_tile_runs(rows)
        self.assertIn("64 columns  pooled prefill 713.88 tok/s  cold 47.00", out.getvalue())
        self.assertIn("16 columns  pooled prefill 713.88 tok/s  cold 31.33", out.getvalue())
        for bad in (rows[:-1], rows[1:], rows[:4] + [dict(rows[4], hit_pages="5")]):
            with self.assertRaisesRegex(ValueError, "tile controls"):
                report_tile_runs(bad)

    def test_verify_tile_pairs(self):
        log = "".join(f"[verify_tiles] t={t} trial={trial} first={16 if trial % 2 else 64} floats={500000*t}"
                      f" dense64=4.0000 dense16={3 if trial else 9}.0000 head64=2.0000 head16=1.0000\n"
                      for t in range(12, 8, -1) for trial in range(7))
        log += "[verify_tiles] PASS pairs=28 projections=13944 narrow=6972\n"
        with redirect_stdout(StringIO()) as out:
            report_tiles(tile_pairs(log))
        self.assertEqual(out.getvalue().count("6/6 faster"), 4)
        self.assertIn("sum 6.000 → 4.000", out.getvalue())
        reverse = log.replace("first=64", "first=X").replace("first=16", "first=64").replace("first=X", "first=16")
        with redirect_stdout(StringIO()) as out:
            report_tiles(tile_pairs(log) + tile_pairs(reverse))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                report_tiles(tile_pairs(log) * 2)
        self.assertEqual(out.getvalue().count("12/12 faster"), 4)
        for bad in (log + log, log.replace("trial=1", "trial=0", 1), log.replace("13944", "13943"),
                    log.replace("first=64", "first=16", 1), log.replace("6000000", "6000012", 1),
                    log.replace("dense16=3", "dense16=0", 1), "[RUN1_COLD] TEXT:" + log):
            with self.assertRaises(ValueError):
                tile_pairs(bad)

    def test_per_pass_waits(self):
        def cycle(i, n):
            return (sample("verify_begin", 50 + i, 6 * i)
                    + sample("verify_end", 50 + i, 6 * i + 1)
                    + "[q4h_m4] timeout wait samples=3 before=4.2 inside=1.3 after=0.0 ms\n"
                    + "[q4h_m4] wait prefix prior=1/1 kernel=1 other_ms=3.1\n"
                    + f"[RUN1_COLD] CYCLE {i} tokens={n} wall=10.1 io=1.1 read_MB=7.2 draft=1.5\n")
        log = (sample("decode_begin", 50, 5) + "".join(cycle(i, n) for i, n in
               enumerate((12, 12, 8, 6, 9), 1)) + sample("decode_end", 60, 32))
        rows = verification_windows(log)
        self.assertEqual(rows[1], dict(pass_id=2, tokens_before=12, approx_start_ms=11.6,
                                       prior_read_mb=7.2, footprint_mib=1234.5, decomp_before=7,
                                       decomp_during=1, before_gpu_ms=4.2, unexplained_ms=3.1))
        host = "[q4h_m4] verify host rows=12 max_wait=L40/3.95 ms\n"
        full = log.replace("[RUN1_COLD]", host + "[RUN1_COLD]")
        detailed = verification_windows(full, wait_layers=True)
        self.assertEqual(detailed[1], dict(rows[1], max_wait_layer=40, max_wait_ms=3.95, pageins_during=0))
        gaps = "[q4h_m4] wait gaps before_prior_ms=2.75 between_ms=0.0 remaining_ms=0.35 peak=L1/2.1\n"
        measured = log.replace("[RUN1_COLD]", gaps + "[RUN1_COLD]")
        self.assertEqual(verification_windows(measured)[0], dict(rows[0], before_prior_ms=2.75,
                         between_ms=0., remaining_ms=.35, peak_gap_layer=1, peak_gap_ms=2.1))
        with self.assertRaises(ValueError):
            verification_windows(measured.replace(gaps, "", 1))
        for bad in (log, full.replace(host, host * 2, 1), full.replace("L40", "L41"),
                    full.replace("3.95", "12.3")):
            with self.assertRaises(ValueError):
                verification_windows(bad, wait_layers=True)
        for bad in (log.replace("3.1", "4.5"), log.replace("CYCLE 2", "CYCLE 3"),
                    log.replace("tokens=9", "tokens=8"), log.replace("decomp=12", "decomp=6"),
                    log.replace("verify_begin", "verify_end"), log.replace("other_ms", "missing")):
            with self.assertRaises(ValueError):
                verification_windows(bad)

    def test_wait_layer_study(self):
        row = dict(pf_raw="101", decode_raw="202", digest="abc", before_ms="60.00")
        log = "energy_raw=101\nenergy_raw=202\ntoken_hash=abc\n" + sample("decode_begin", 0, 0)
        for i, tokens in enumerate((12, 12, 8, 7, 8), 1):
            wait = 60 if i == 2 else 0
            log += (sample("verify_begin", i, i) + sample("verify_end", i + 1, i + 1)
                    + f"[q4h_m4] verify host rows=12 max_wait=L{i}/{wait}.00 ms\n"
                    + f"[q4h_m4] timeout wait samples=1 before={wait}.00 inside=0.1\n"
                    + f"[q4h_m4] wait prefix prior=0/1 other_ms={wait}.00\n"
                    + f"[RUN1_COLD] CYCLE {i} tokens={tokens} wall=70.0 cpu=2 read_MB=1 draft=1\n")
        log += sample("decode_end", 6, 6)
        with TemporaryDirectory() as work:
            root = Path(work)
            (root / "unrelated.log").write_text("energy_raw=101\n")
            with self.assertRaisesRegex(ValueError, "No matching"):
                report_wait_layers([row], root)
            (root / "first.log").write_text(log)
            with redirect_stdout(StringIO()) as output:
                report_wait_layers([row], root)
            self.assertIn("Pass 2, unexplained >50 ms, n=1", output.getvalue())
            self.assertIn("1 of 1 passes above 50 ms", output.getvalue())
            self.assertIn("60.00 ms  L2 (1)", output.getvalue())
            for bad in (dict(row, before_ms="20"), dict(row, digest="other")):
                with self.assertRaises(ValueError):
                    report_wait_layers([bad], root)
            (root / "duplicate.log").write_text(log)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                report_wait_layers([row], root)

    def test_hit_layer_study(self):
        row = dict(source="DUO_HIT_PAGES.csv", trial="1", hit_pages="1", split="3",
                   hit_cold="20", gap_inside="7.125")
        log = ("trial,mode,pass,layer,cold,inside\n"
               "1,1,2,17,12,0.125\n1,1,3,17,5,6.000\n1,1,3,18,3,1.000\n")
        with TemporaryDirectory() as work:
            path = Path(work) / "layers.csv"
            path.write_text(log)
            with redirect_stdout(StringIO()) as output:
                report_hit_pages([row], path)
            self.assertIn("5/20 flagged hits, 6.000/7.125 ms", output.getvalue())
            for bad in (log.replace(",18,", ",17,"), log.replace(",18,3", ",18,4"),
                        log.replace("0.125", "0.1265"), log.replace("1,1,3", "1,3,3")):
                path.write_text(bad)
                with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "hit page"):
                    report_hit_pages([row], path)

    def test_selective_warming(self):
        common = dict(source="DUO_SELECTIVE_WARM.csv", hit_pages="6", split="1", hit_touched="42",
                      join_hit_ms="0.500", pf_ms="25000", cpu_ms_tok="16", decode_raw="100",
                      before_prior_ms="60")
        study = [dict(common, trial=str(i), first_install=str(int(i == 1)), decode_ms=str(ms))
                 for i, ms in enumerate((4000, 1000, 1500), 1)]
        log = "trial,pass,mode,layer,touched,join_ns\n" + "".join(
            f"{i},1,6,14,42,500000\n" for i in range(1, 4))
        with TemporaryDirectory() as work:
            path = Path(work) / "layers.csv"
            path.write_text(log)
            with redirect_stdout(StringIO()) as output:
                report_selective_warm(study, path)
            self.assertIn("adaptive (2 launches)", output.getvalue())
            self.assertIn("37.60 cold tok/s", output.getvalue())
            for bad in (log.replace("500000", "400000"), log.replace(",42,", ",24,"),
                        log.replace("2,1,6", "2,1,5"), log.replace("1,1,6", "4,1,6")):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    report_selective_warm(study, path)

    def test_counters(self):
        begin, end = sample("decode_begin", 103000, 83452), sample("decode_end", 103200, 83452)
        stages = ["decode_begin", "decode_end"]
        self.assertEqual(snapshots(begin + end, stages)["decode_begin"], (1234.5, 76.5, 103000, 83452))
        for bad in (begin, end + begin, begin * 2 + end, begin + sample("decode_end", 103100, 83451),
                    sample("decode_begin", -1, 0) + end):
            with self.assertRaises(ValueError):
                snapshots(bad, stages)

    def test_residency(self):
        log = "".join(f"[q4h_m4] head pages {name} bytes=349634560 page=16384 "
                      f"resident={n}/21341 scan_ms=5.402\n" for name, n in zip(
                          ["before_warm", "after_warm", "first_head", "end_decode"], [0, 21341, 21341, 200]))
        result = head_pages(log)
        self.assertEqual((result["resident_before_warm"], result["resident_end_decode"]), (0, 200))
        for bad in (log + log, log.replace("first_head", "end_decode"), log.replace("0/", "-1/", 1),
                    log.replace("/21341", "/21333"), log.replace("21341/", "21342/"),
                    log.replace("349634560", "429916160"), log.replace("16384", "4096")):
            with self.assertRaises(ValueError):
                head_pages(bad)

    def test_nested_intervals(self):
        draft = sample("draft_begin", 100001, 23) + sample("draft_end", 100005, 44)
        base = ("[q4h_m4] draft sync steps=2 waits=4 route_ms=0.600 output_ms=0.800\n"
                + sample("verify_begin", 100006, 45) + sample("head_begin", 100314, 50)
                + sample("head_end", 100314, 57) + sample("verify_end", 100315, 68)
                + "[q4h_m4] head wait_ms=3.100\n"
                "[q4h_m4] verify host rows=3 submit=122/0.15 wait=47/20.50 max_wait=L7/3.90 ms\n"
                "[RUN1_COLD] CYCLE 1 tokens=2 wall=45.00 cpu=20.00 io=4.90 read_MB=10.00 draft=2.30\n")
        trial = cycle_vm(draft + base)
        self.assertEqual((trial["draft_pageins"], trial["verify_pageins"], trial["head_pageins"]), (4, 309, 0))
        self.assertEqual((trial["draft_decomp"], trial["verify_decomp"], trial["head_decomp"]), (21, 23, 7))
        self.assertEqual((trial["head_wait_ms"], trial["io_ms"]), (3.1, 4.9))
        tail = base.replace("steps=2 waits=4", "steps=0 waits=0").replace("0.600", "0.0").replace("0.800", "0.0")
        self.assertEqual(cycle_vm(tail)["draft_pageins"], 0)
        for bad in (base, draft + base.replace("waits=4", "waits=2"), draft + base.replace("3.100", "4.100"),
                    draft + base.replace("2.30", "1.00"), draft + base.replace("head_end", "head_begin")):
            with self.assertRaises(ValueError):
                cycle_vm(bad)


if __name__ == "__main__":
    unittest.main()
