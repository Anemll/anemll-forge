import json
import struct
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import benchmark
import replay_d2
import calibrate_routes
import compare_predictors
import duo_cache
import read_limits
import routes
import train


class TestPrediction(unittest.TestCase):
    def test_duo013_reference(self):
        preset = "@" + str(Path(__file__).with_name("duo013.args"))
        with tempfile.TemporaryDirectory() as tmp, patch.object(benchmark.subprocess, "run") as run, \
                patch.object(benchmark, "verify") as verify:
            log = Path(tmp) / "test.log"
            benchmark.main([preset, str(log), "--device", "test-device"])
            cmd = run.call_args.args[0]
            env = json.loads(cmd[cmd.index("--environment-variables") + 1])
            self.assertEqual(env, benchmark.settings(
                "wide", nax_verify=True, verify_cols=64, read_cap=3, distance=1,
                draft_drop_pct=25, diverse_slots=160, seed_limit=96))
            self.assertEqual(env["MPSGRAPH_ANE_BONDED_COMPILE_MODE"], "2")
            self.assertEqual(cmd[cmd.index("--") + 1:], [
                "-hybrid_full", "-max_ctx", "32768", "-moe_cache_mib", "4160", "-prompt", "prefill18k",
                "-n_gen", "48", "-runs", "1", "-long_prefill", "duoRetrieval",
                "-ane_shexp", "0", "-ane_mask", "0x1", "-mtp", "11", "-autoexit"])
            benchmark.main([preset, str(log)])
            run.assert_called_once()
            self.assertEqual(verify.call_args_list[0], verify.call_args_list[1])
            self.assertEqual(verify.call_args.args, (log, "wide", False))
            self.assertEqual(verify.call_args.kwargs["mtp"], 11)

    def test_aligned_replay(self):
        data = dict(scorer_version="v3_aligned_ctrl18", distance=2,
                    cache_version="duo_cache_v1_top16_passage48", models={},
                    d2_all18_mlp25={"unusable": True})
        for widths in ((17, 16, 1), (25, 16, 1), (25, 32, 16, 1)):
            name = "aligned18_" + "x".join(map(str, widths[:-1]))
            data["models"][name] = dict(
                n_feat=widths[0], features=routes.EXTENDED[:widths[0]], seed=42,
                hidden=list(widths[1:-1]), cutoffs=dict(cap8_wide_P80=.57, cap8_strict_P87=.69),
                weights=[np.zeros(pair).tolist() for pair in zip(widths, widths[1:])],
                bias=[[0] * n for n in widths[1:]])
        models = list(replay_d2.aligned_networks(data))
        self.assertEqual([m[0] for m in models], list(data["models"]))
        self.assertEqual(models[-1][2], {"wide": .57, "strict": .69})
        with patch.dict(data, scorer_version="v3_aligned_full54"), self.assertRaisesRegex(ValueError, "model set"):
            list(replay_d2.aligned_networks(data))
        with patch.dict(models[0][1]["cutoffs"], cap8_wide_P80=.99), self.assertRaisesRegex(ValueError, "cutoffs"):
            list(replay_d2.aligned_networks(data))
        models[1][1]["features"].reverse()
        with self.assertRaisesRegex(ValueError, "Invalid aligned model"):
            list(replay_d2.aligned_networks(data))

    def test_duo_cache(self):
        # Expert sizes from the fixed 35B retrieval benchmark, in units of 8 KiB.
        sizes = np.array([93, 83, 89, 121, 91, 83, 111, 103, 121, 103, 129, 103, 107, 103, 107, 129,
                          147, 129, 97, 137, 165, 129, 103, 107, 121, 129, 123, 111, 123, 121, 121, 107,
                          159, 165, 107, 137, 147, 129, 151, 165]) * 8192
        for rows, expected in ((6, (74, 138, 4449)), (12, (96, 137, 4444))):
            slots = duo_cache.compute_layer_slots(sizes, rows=rows)
            self.assertEqual((min(slots), max(slots), sum(slots)), expected)
            self.assertLessEqual(sizes @ slots, 4160 << 20)
        for target, total, nbytes in ((144, 4440, 4361830400), (160, 4439, 4361601024),
                                      (192, 4435, 4361895936)):
            layout = duo_cache.compute_layer_slots(sizes, rows=12, diverse_slots=target)
            # The engine page-aligns the complete slab after assigning offsets.
            slab = (int(sizes @ layout) + 16383) & ~16383
            self.assertEqual((min(layout), sum(layout), slab), (96, total, nbytes))
            for i, n in enumerate(layout):
                if i in (0, 14, 39):
                    self.assertEqual(n, target)
                else:
                    self.assertLessEqual(n, slots[i])
        for rows, target in ((6, 160), (12, 161)):
            with self.assertRaisesRegex(ValueError, "12-row"):
                duo_cache.compute_layer_slots(sizes, rows=rows, diverse_slots=target)
        with self.assertRaisesRegex(ValueError, "floor"):
            duo_cache.compute_layer_slots(np.full(40, 1 << 20), 3840, rows=12, diverse_slots=160)
        cache = duo_cache.ClassLRUSim(12)
        recent = np.tile(np.arange(16), (40, 1))
        with self.assertRaisesRegex(ValueError, "ranks"):
            cache.seed_prefill(recent[:, :8])
        cache.seed_prefill(recent)
        self.assertEqual(list(cache.resident), list(range(11, -1, -1)))
        self.assertEqual(cache.access_batch([[11, 9, 8, 15, 14, 13, 12, 3]]), 4)
        self.assertEqual(cache.clock, 2)
        self.assertEqual(set(cache.resident), {0, 1, 2, 3, 4, 8, 9, 11, 12, 13, 14, 15})
        self.assertEqual(cache.access_batch([list(range(8, 16))]), 1)
        self.assertEqual(cache.clock, 3)
        self.assertNotIn(4, cache.resident)
        tokens = [0] * 150 + [1, 2, 3, 4] + [0] * 106 + [1, 2, 3, 4] + [0] * 36
        self.assertEqual(duo_cache.passage_start(tokens), 128)
        self.assertIsNone(duo_cache.passage_start([0] * 200))

    def test_expanded_seed(self):
        recent = np.tile(np.arange(16), (40, 1))
        passage = np.tile(np.arange(20, 28), (48, 1))
        cache = duo_cache.ClassLRUSim(160)
        with self.assertRaisesRegex(ValueError, "ranked"):
            cache.seed_prefill(recent[:-1], diverse=True)
        cache.seed_prefill(recent, passage=passage, diverse=True)
        self.assertEqual(set(cache.resident), set(range(8)) | set(range(20, 28)))
        # More than 160 ranked experts, with the ordinary limit lowered to 84.
        recent = np.arange(640).reshape(40, 16) % 256
        for diverse, expected in ((True, 160), (False, 84)):
            cache = duo_cache.ClassLRUSim(160)
            cache.seed_prefill(recent, seed_cap=84, diverse=diverse)
            self.assertEqual(len(cache.resident), expected)

    def test_calibration(self):
        early = np.zeros((4, routes.EXPERTS), np.float32)
        actual = early.copy()
        actual[:, 0] = 1
        weights = np.stack([calibrate_routes.fit_layer(early, actual)] * 39)
        adjust = calibrate_routes.correction(weights)
        np.testing.assert_allclose(adjust(1, early), .5 * calibrate_routes.center(actual))
        self.assertFalse(early.any())
        with self.assertRaisesRegex(ValueError, "Calibration"):
            routes.convert(Path("unused"), distance=2, calibration=adjust)
        weights[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid"):
            calibrate_routes.correction(weights)

    def test_d2_features_and_denominator(self):
        rng = np.random.default_rng(77)
        h = routes.normalize(rng.normal(size=(3, routes.HIDDEN)).astype("f"))
        forecast = rng.normal(size=(3, routes.EXPERTS)).astype("f")
        cache = np.zeros(256, bool)
        prior = (h, np.zeros_like(forecast), np.ones_like(forecast, bool))
        for past in (None, prior):
            ids, base = routes.features(h, forecast, cache, 2, past)
            other, long = routes.features(h, forecast, cache, 2, past, extended=True)
            np.testing.assert_array_equal(ids, other)
            np.testing.assert_array_equal(base, long[:, :17])
            np.testing.assert_array_equal(long[:, -1], np.full(12, float(past is not None)))
            self.assertTrue(np.isfinite(long).all())
        d = dict(misses=np.array([[4, 3, 1, 2]]), sizes=np.array([[1, 2, 300000, 400000]]),
                 y=np.array([[True], [False]]))
        mask = np.ones((2, 1), bool)
        result = train.metrics(d, mask, distance=2)
        self.assertEqual((result["recall"], result["useful_MB"], result["waste_MB"]), (.1, .3, .4))
        parts = read_limits.partition(d, mask, 8, distance=2)
        np.testing.assert_array_equal(sum(parts.values()), d["misses"])
        np.testing.assert_array_equal(parts["first_two_layers"], [[4, 3, 0, 0]])
        np.testing.assert_array_equal(parts["outside_pool"], [[0, 0, 0, 2]])
        with self.assertRaisesRegex(ValueError, "mask"):
            read_limits.partition(d, mask, 8)
        with self.assertRaisesRegex(ValueError, "distance"):
            train.metrics(d, mask)

    def test_miss_partition(self):
        # Six misses at layer 1, four inside the pool and two reads available.
        # Only one read was issued, and it was a wrong guess.
        mask = np.array([[0, 0, 0, 0, 1], [1, 0, 1, 0, 0]], bool)
        data = dict(misses=np.array([[3, 6, 1]]),
                    y=np.array([[1, 1, 1, 1, 0], [1, 0, 0, 0, 0]], bool))
        parts = read_limits.partition(data, mask, 2)
        np.testing.assert_array_equal(sum(parts.values()), data["misses"])
        self.assertEqual({k: int(x.sum()) for k, x in parts.items()},
                         dict(useful=1, ranking=1, fewer_reads=1, over_cap=2,
                              outside_pool=2, first_layer=3))
        with self.assertRaisesRegex(ValueError, "mask"):
            read_limits.partition(data, mask, 1)
        with self.assertRaisesRegex(ValueError, "miss labels"):
            read_limits.partition(dict(data, misses=np.array([[3, 2, 1]])), mask, 2)

    def test_wider_pool_keeps_budget(self):
        data = dict(misses=np.array([[2, 1, 1]]), sizes=np.array([[300000, 200000, 500000]]),
                    y=np.zeros((2, 16), bool), x=np.zeros((2, 16, 17)))
        data["y"][:, 15] = True
        scores = np.zeros((2, 16))
        scores[:, 15], scores[0, 0] = .9, .8
        model = dict(models=dict(history={}), thresholds=dict(history=dict(tuned=.7)))
        with patch.object(read_limits, "score", return_value=scores):
            total, batch = read_limits.summarize(data, model, "tuned", 8, by_pass=True, match=True)
            full, = read_limits.summarize(data, model, "tuned", 8)
        self.assertEqual((total["reads"], batch["useful"], total["useful_MB"]), (1, 1, .2))
        self.assertEqual((full["reads"], full["useful"], full["useful_MB"]), (3, 2, .7))
        short = dict(data, x=data["x"][:, :12], y=data["y"][:, :12])
        with patch.object(read_limits, "convert", return_value=data):
            self.assertEqual(read_limits.expand(short, ["a"], Path("."), 16)["y"].shape, (2, 16))
            short["sizes"] = short["sizes"] + 1
            with self.assertRaisesRegex(ValueError, "traces differ"):
                read_limits.expand(short, ["a"], Path("."), 16)
        with self.assertRaisesRegex(ValueError, "matching local traces"):
            read_limits.expand(short, ["a"], None, 16)

    def test_matching_preserves_each_batch(self):
        x = np.zeros((2, 12, 17), dtype="f")
        d = dict(x=x, sizes=np.array([[1, 200000, 500000]]), misses=np.array([[1, 3, 3]]),
                 y=np.zeros((2, 12), bool))
        d["y"][0, 0] = d["y"][1, 1] = True
        model = dict(models=dict(history={}), thresholds=dict(history=dict(budget=.7, tuned=.6)))
        original = np.zeros((2, 12))
        original[0, :2], original[1, 0] = .9, .9
        candidate = np.zeros_like(original)
        candidate[:, 1], candidate[1, 0] = .8, .75
        with patch.object(compare_predictors, "score", side_effect=[original, candidate]):
            results = list(compare_predictors.compare(d, model, model))
        for base, new, matched in (results[:3], results[3:]):
            self.assertEqual((base["reads"], new["reads"], matched["reads"]), (3, 3, 3))
            self.assertEqual((base["useful"], new["useful"], matched["useful"]), (1, 1, 2))
            self.assertEqual((base["waste_MB"], new["waste_MB"], matched["waste_MB"]), (.7, .7, .2))

    def test_trace_versions(self):
        # A v1 collector only has storage for six rows. Synthetic tags are
        # accepted by the replay parity harness, never by the training reader.
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "batch.bin"
            for tag, rows in [(b"Q4ROUTE1", 6), (b"Q4ROUTE2", 12), (b"Q4DIST02", 12)]:
                distance = 2 if tag == b"Q4DIST02" else 1
                with file.open("wb") as f:
                    f.write(tag)
                    for layer in range(routes.DEPTH):
                        f.write(struct.pack("<III", layer, rows, 1000))
                        f.write(bytes(256))
                        f.write(np.tile(np.arange(8, dtype="<i4"), rows).tobytes())
                        f.write(bytes(rows * 256 * 4 * (1 if layer + distance >= 40 else 2)))
                        f.write(bytes(rows * 2048 * 2))
                    f.write(b"Q4END001")
                batch, = routes.batches(file, distance=distance)
                self.assertEqual(batch[-1][0].shape, (rows, routes.HIDDEN))
                self.assertIsNone(batch[-distance][1])
                self.assertIsNotNone(batch[-distance-1][1])
                with self.assertRaisesRegex(ValueError, "trace version"):
                    list(routes.batches(file, distance=3-distance))
                if distance == 2:
                    file.with_suffix(".log").write_text("decode_misses trunk=320\n"
                        "route trace batches=1 token_layers=480 ok=1\n35B-A3B DONE\n")
                    base = routes.convert(file, distance=2)
                    extra = routes.convert(file, distance=2, extended=True)
                    self.assertEqual(extra["x"].shape, (38, 12, 25))
                    np.testing.assert_array_equal(extra["x"][:, :, :17], base["x"])
                    np.testing.assert_array_equal(extra["y"], base["y"])
                    self.assertEqual(extra["misses"].sum(), 320)
            for tag, rows in [(b"Q4ROUTE1", 7), (b"Q4ROUTE2", 13), (b"Q4TEST12", 12)]:
                file.write_bytes(tag + struct.pack("<III", 0, rows, 1000))
                with self.assertRaisesRegex(ValueError, "batch size|trace version"):
                    list(routes.batches(file))

    def test_read_limit(self):
        rng = np.random.default_rng(42)
        x = rng.uniform(.4, .9, (39, 12, 17))
        d = dict(x=x, y=np.ones((39, 12), bool), sizes=np.full((1, 40), 1000),
                 misses=np.full((1, 40), 12))
        for cap in (3, 8):
            cutoff = train.tune(d, x[:, :, 0], "history", cap)["budget"]
            mask = train.choose(x[:, :, 0], d["sizes"], cutoff, limit=cap)
            self.assertEqual(mask.sum(), 39 * cap)

    def test_norm64(self):
        self.assertNotIn("Q4H_QSA_NORM64", benchmark.settings("wide"))
        for mask in (1, 2, 3):
            env = benchmark.settings("wide", norm64=mask)
            self.assertEqual(env["Q4H_QSA_NORM64"], str(mask))
        for value in (-1, 4, 1.5, True):
            with self.assertRaisesRegex(ValueError, "norm64"):
                benchmark.settings("wide", norm64=value)

    def test_verify_columns(self):
        self.assertNotIn("Q4H_NAX_VERIFY_COLS", benchmark.settings("wide", nax_verify=True))
        for cols in (16, 64):
            env = benchmark.settings("wide", nax_verify=True, verify_cols=cols)
            self.assertEqual(env["Q4H_NAX_VERIFY_COLS"], str(cols))
            with self.assertRaisesRegex(ValueError, "columns"):
                benchmark.settings("wide", verify_cols=cols)
        for invalid in (0, 32, 16.0, True):
            with self.assertRaisesRegex(ValueError, "columns"):
                benchmark.settings("wide", nax_verify=True, verify_cols=invalid)

    def test_seed_limit(self):
        self.assertNotIn("Q4H_PREFILL_SEED", benchmark.settings("wide"))
        for limit in (1, 72, 128):
            env = benchmark.settings("wide", parallel_demand=True, vacant=True, seed_limit=limit)
            self.assertEqual(env["Q4H_PREFILL_SEED"], str(limit))
            self.assertEqual(env["Q4H_NEXT_OVERLAP"], "1")
            self.assertEqual(env["Q4H_NEXT_VACANT"], "1")
        for invalid in (0, 129, 72.5, True):
            with self.assertRaisesRegex(ValueError, "seed limit"):
                benchmark.settings("wide", seed_limit=invalid)

    def test_hit_pages(self):
        args = dict(policy="wide", parallel_demand=True, gpu_chain=True)
        self.assertNotIn("Q4H_HIT_PAGES", benchmark.settings(**args))
        for mode in range(1, 7):
            self.assertEqual(benchmark.settings(**args, hit_pages=mode)["Q4H_HIT_PAGES"], str(mode))
        for change in (dict(policy="none"), dict(gpu_chain=False), dict(parallel_demand=False),
                       dict(demand_fence=True), dict(vacant=True), dict(retain_tail=2), dict(seed_lookahead=4),
                       dict(hit_pages=7), dict(hit_pages=-1), dict(hit_pages=True), dict(hit_pages=2.5)):
            with self.assertRaisesRegex(ValueError, "hit pages"):
                benchmark.settings(**{**args, "hit_pages": 4, **change})

    def test_demand_fence(self):
        args = dict(policy="wide", parallel_demand=True, gpu_chain=True)
        self.assertNotIn("Q4H_DEMAND_FENCE", benchmark.settings(**args))
        self.assertEqual(benchmark.settings(**args, demand_fence=True)["Q4H_DEMAND_FENCE"], "1")
        for change in (dict(policy="none"), dict(policy="margin"), dict(parallel_demand=False), dict(gpu_chain=False)):
            with self.assertRaisesRegex(ValueError, "demand fence"):
                benchmark.settings(**{**args, **change}, demand_fence=True)

    def test_read_window(self):
        args = dict(policy="wide", distance=1, read_cap=8, parallel_demand=True)
        self.assertNotIn("Q4H_NEXT_WINDOW", benchmark.settings(**args))
        for cutoff in (40, 55):
            self.assertEqual(benchmark.settings(**args, read_window=cutoff)["Q4H_NEXT_WINDOW"], str(cutoff))
        for change in (dict(policy="history"), dict(distance=2), dict(read_cap=3),
                       dict(parallel_demand=False), dict(retain_tail=1),
                       dict(read_window=41), dict(read_window=True)):
            with self.assertRaisesRegex(ValueError, "read window"):
                benchmark.settings(**{**args, "read_window": 40, **change})

    def test_device_settings(self):
        for policy in benchmark.POLICIES:
            if policy.endswith("_d2"):
                for wrong in (None, 1):
                    with self.assertRaisesRegex(ValueError, "distance"):
                        benchmark.settings(policy, distance=wrong)
            settings = benchmark.settings(policy, distance=2 if policy.endswith("_d2") else None)
            self.assertEqual(settings["MPSGRAPH_ANE_BONDED_COMPILE_MODE"], "2")
            self.assertEqual(settings.get("Q4H_NEXT_MISSES"), None if policy == "none" else "3")
            self.assertEqual(settings.get("Q4H_NEXT_MODEL"),
                             policy if policy in benchmark.LEARNED else None)
        with self.assertRaises(ValueError):
            benchmark.settings("other")
        self.assertNotIn("Q4H_DRAFT_VERB", benchmark.settings("wide"))
        self.assertNotIn("Q4H_NEXT_VACANT", benchmark.settings("wide"))
        self.assertNotIn("Q4H_NEXT_OVERLAP", benchmark.settings("wide"))
        self.assertNotIn("Q4H_CHAIN_GPU_TRUNK", benchmark.settings("wide"))
        self.assertNotIn("Q4H_SEED_LOOKAHEAD", benchmark.settings("wide"))
        self.assertNotIn("Q4H_DRAFT_PREFIX", benchmark.settings("wide"))
        self.assertNotIn("Q4H_DRAFT_FORMS", benchmark.settings("wide", draft_prefix=16384))
        self.assertNotIn("Q4H_MOE_FP_GRID", benchmark.settings("wide"))
        self.assertEqual(benchmark.settings("wide", fp_grid=True)["Q4H_MOE_FP_GRID"], "1")
        self.assertEqual(benchmark.settings("wide", draft_prefix=16384, draft_forms=True)["Q4H_DRAFT_FORMS"], "1")
        for prefix in (32768, 73728):
            with self.assertRaisesRegex(ValueError, "Draft forms"):
                benchmark.settings("wide", draft_prefix=prefix, draft_forms=True)
        for prefix in (16384, 73728):
            self.assertEqual(benchmark.settings("wide", draft_prefix=prefix)["Q4H_DRAFT_PREFIX"], str(prefix))
        for prefix in (0, 16384.0, 32767, "16384"):
            with self.assertRaisesRegex(ValueError, "draft vocabulary"):
                benchmark.settings("wide", draft_prefix=prefix)
        for cap in (1, 8, 24):
            opts = benchmark.settings("wide", distance=1, seed_lookahead=cap, parallel_demand=True)
            self.assertEqual(opts["Q4H_SEED_LOOKAHEAD"], str(cap))
        for bad in (-1, 25, True, 2.0):
            with self.assertRaises(ValueError):
                benchmark.settings("wide", seed_lookahead=bad)
        for policy, opts in (("margin", {}), ("none", {}), ("wide", dict(distance=2)),
                             ("history", dict(retain_tail=1))):
            with self.assertRaisesRegex(ValueError, "Seed lookahead"):
                benchmark.settings(policy, seed_lookahead=3, **opts)
        for concurrent in (False, True):
            chain = benchmark.settings("wide", parallel_demand=concurrent, gpu_chain=True)
            self.assertEqual(chain["Q4H_CHAIN_GPU_TRUNK"], "1")
            self.assertEqual("Q4H_NEXT_OVERLAP" in chain, concurrent)
        for inactive in ("none", "margin"):
            with self.assertRaisesRegex(ValueError, "learned predictor"):
                benchmark.settings(inactive, parallel_demand=True)
        for policy, distance in (("wide", 1), ("history_d2", 2)):
            mixed = benchmark.settings(policy, distance=distance, parallel_demand=True, vacant=distance == 1)
            self.assertEqual(mixed["Q4H_NEXT_OVERLAP"], "1")
            self.assertNotIn("Q4H_OVERLAP_DECODE_READS", mixed)
        self.assertNotIn("Q4H_MTP_DIRECT", benchmark.settings("wide"))
        self.assertNotIn("Q4H_RETAIN_EXPERT_TAIL", benchmark.settings("wide"))
        self.assertNotIn("Q4H_RETAIN_EXPERT_VIEWS", benchmark.settings("wide"))
        with self.assertRaisesRegex(ValueError, "Projection views"):
            benchmark.settings("wide", projection_views=True)
        self.assertEqual(benchmark.settings("wide", retain_tail=2, projection_views=True)
                         ["Q4H_RETAIN_EXPERT_VIEWS"], "1")
        for layers in (1, 2):
            self.assertEqual(benchmark.settings("wide", retain_tail=layers)["Q4H_RETAIN_EXPERT_TAIL"], str(layers))
        for invalid in (-1, 3):
            with self.assertRaisesRegex(ValueError, "retained expert"):
                benchmark.settings("wide", retain_tail=invalid)
        both = benchmark.settings("history12", vacant=True, resident_draft=True)
        self.assertEqual((both["Q4H_NEXT_VACANT"], both["Q4H_MTP_DIRECT"]), ("1", "2"))
        with self.assertRaises(ValueError):
            benchmark.settings("wide", vacant=True, distance=2)
        with self.assertRaises(ValueError):
            benchmark.settings("none", vacant=True)
        with self.assertRaises(ValueError):
            benchmark.settings("wide", resident_draft=True, draft_miss_cap=1)
        self.assertNotIn("Q4H_MTP_MISS_CAP", benchmark.settings("wide"))
        self.assertNotIn("Q4H_MTP_DROP_PCT", benchmark.settings("wide"))
        self.assertNotIn("Q4H_DIVERSE_SLOTS", benchmark.settings("wide"))
        for slots in (144, 160, 192):
            env = benchmark.settings("wide", diverse_slots=slots, seed_limit=84)
            self.assertEqual(env["Q4H_DIVERSE_SLOTS"], str(slots))
            self.assertEqual(env["Q4H_PREFILL_SEED"], "84")
        for invalid in (1, 128, 161, 257, False, 160.):
            with self.assertRaisesRegex(ValueError, "diverse slots"):
                benchmark.settings("wide", diverse_slots=invalid)
        with self.assertRaisesRegex(ValueError, "tail"):
            benchmark.settings("wide", diverse_slots=160, retain_tail=1)
        with self.assertRaisesRegex(ValueError, "MTP11"):
            benchmark.launch(None, "wide", None, mtp=7, diverse_slots=160)
        for pct in (1, 15, 50):
            env = benchmark.settings("wide", draft_drop_pct=pct)
            self.assertEqual(env["Q4H_MTP_DROP_PCT"], str(pct))
            self.assertNotIn("Q4H_MTP_MISS_CAP", env)
        for invalid in (0, 51, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "draft weight"):
                benchmark.settings("wide", draft_drop_pct=invalid)
        for kwargs in (dict(draft_miss_cap=3), dict(resident_draft=True)):
            with self.assertRaisesRegex(ValueError, "Draft weight"):
                benchmark.settings("wide", draft_drop_pct=15, **kwargs)
        self.assertEqual(benchmark.settings("wide", draft_miss_cap=2)["Q4H_MTP_MISS_CAP"], "2")
        for invalid in (0, 8):
            with self.assertRaises(ValueError):
                benchmark.settings("none", draft_miss_cap=invalid)
        self.assertEqual(benchmark.settings("wide", True)["Q4H_DRAFT_VERB"], "1")
        self.assertNotIn("Q4H_NAX_VERIFY", benchmark.settings("none"))
        self.assertNotIn("Q4H_VERIFY_ROWS", benchmark.settings("none"))
        self.assertEqual(benchmark.settings("wide", nax_verify=True)["Q4H_NAX_VERIFY"], "1")
        self.assertEqual(benchmark.settings("none", match_slots=True)["Q4H_VERIFY_ROWS"], "12")
        self.assertEqual(benchmark.settings("wide", poll_lead_us=500)["Q4H_POLL_LEAD_US"], "500")
        for invalid in (-1, 501):
            with self.assertRaises(ValueError):
                benchmark.settings("wide", poll_lead_us=invalid)
        far = benchmark.settings("wide", distance=2, read_cap=8)
        self.assertEqual((far["Q4H_NEXT_DISTANCE"], far["Q4H_NEXT_MISSES"]), ("2", "8"))
        for policy, distance, cap in (("wide", 3, 3), ("history", 1, 9), ("wide", 2, 0), ("none", 1, 3)):
            with self.assertRaises(ValueError):
                benchmark.settings(policy, distance=distance, read_cap=cap)

    def test_cache_and_ties(self):
        h = np.zeros((2, routes.HIDDEN), "f")
        router = np.zeros((2, 256), "f")
        router[:, :4] = [1, .3125, .3124, .3125]
        cached = np.zeros(256, bool)
        cached[0] = True
        idx, x = routes.features(h, router, cached, 2, None)
        np.testing.assert_array_equal(idx[:3], [1, 3, 2])
        mask = train.choose(x[None, :, 0], np.ones((1, 2)), train.RAW_MARGIN)
        self.assertEqual(mask.sum(), 2)
        self.assertEqual(x[:, routes.BASE].sum(), 0)
        self.assertFalse(cached[idx].any())

    def test_future_does_not_change_forecast(self):
        # Change the true router for one layer in cycle one. Only its
        # labels may change in that cycle, and only its history in cycle two.
        state = np.ones((1, routes.HIDDEN), "f")
        early = np.zeros((1, routes.EXPERTS), "f")
        cache = np.zeros(routes.EXPERTS, bool)
        def record(first):
            used = (np.arange(routes.EXPERTS) - first) % routes.EXPERTS < routes.TOP
            logits = used.astype("f")[None, :]
            return state, early, logits, cache, used, 100

        def run(path, first):
            block = [record(0)] * routes.DEPTH
            changed = block.copy()
            changed[3] = record(first)
            with patch.object(routes, "batches", return_value=[changed, block]):
                return routes.convert(path)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.bin"
            path.with_suffix(".log").write_text(
                "decode_misses trunk=640\nroute trace batches=2 token_layers=80 ok=1\n35B-A3B DONE")
            a, b = run(path, 0), run(path, 1)
        np.testing.assert_array_equal(a["expert"], b["expert"])
        np.testing.assert_array_equal(np.where((a["y"] != b["y"]).any(1))[0], [2])
        changed = (a["x"] != b["x"]).any(axis=(1, 2))
        np.testing.assert_array_equal(np.where(changed)[0], [routes.DEPTH - 1 + 2])
        np.testing.assert_array_equal(a["x"][:, :, :routes.BASE], b["x"][:, :, :routes.BASE])
        self.assertTrue(np.isfinite(a["x"]).all())

    def test_bytes_and_layer_zero(self):
        d = dict(misses=np.array([[2, 2, 1]]), sizes=np.array([[5, 4, 3]]),
                 y=np.array([[1, 0, 1], [0, 0, 1]], bool))
        scores = np.array([[3, 2, 1], [-1, -1, 3]])
        m = train.metrics(d, train.choose(scores, d["sizes"], 1, budget=8))
        self.assertEqual((m["useful"], m["reads"], m["misses"]), (2, 3, 5))
        self.assertEqual(m["byte_recall"], round(7/21, 5))
        self.assertEqual(m["full_batches"], 1)

    def test_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "bad"
            for extra in (b"", bytes(8), bytes(11), b"Q4END001"):
                file.write_bytes(b"Q4ROUTE1" + extra)
                with self.assertRaises(ValueError):
                    list(routes.batches(file))


if __name__ == "__main__":
    unittest.main()
