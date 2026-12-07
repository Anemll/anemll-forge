/**
 * Test suite for live-throughput-status.ts
 *
 * Run:  bun run ~/.pi/agent/extensions/tests/live-throughput-status.test.ts
 *
 * Lives in extensions/tests/ (no index.ts) so pi's auto-discovery
 * (`extensions/*.ts`, `extensions/*\/index.ts`) does not load it.
 */

import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import mod, { formatClusterPower, formatDuration, parsePrefillMetrics } from "../live-throughput-status.ts";

type Status = string | undefined;

/**
 * Every harness gets its own temp state dir by default, so calibration from one
 * test cannot leak into another. Pass `dir` to share state (persistence test).
 */
function harness(mode: "tui" | "rpc" | "print" = "tui", dirOverride?: string) {
	const dir = dirOverride ?? mkdtempSync(join(tmpdir(), "ltps-"));
	const prev = process.env.PI_LIVE_THROUGHPUT_DIR;
	process.env.PI_LIVE_THROUGHPUT_DIR = dir;

	const handlers: Record<string, Function[]> = {};
	const commands: Record<string, any> = {};
	const statuses: Status[] = [];
	const watchStatuses: Status[] = [];
	const notifications: string[] = [];
	const pi = {
		on: (n: string, f: Function) => (handlers[n] ??= []).push(f),
		registerCommand: (name: string, def: any) => (commands[name] = def),
	} as any;
	const ctx = {
		mode,
		model: { provider: "test", id: "m1" },
		ui: {
			setStatus: (k: string, t?: Status) => (k === "live-throughput-watch" ? watchStatuses.push(t) : statuses.push(t)),
			notify: (msg: string) => notifications.push(msg),
			theme: { fg: (_c: string, s: string) => s },
		},
	} as any;
	mod(pi);

	// Factory already resolved paths; restore env so other code is unaffected.
	if (prev === undefined) delete process.env.PI_LIVE_THROUGHPUT_DIR;
	else process.env.PI_LIVE_THROUGHPUT_DIR = prev;

	const fire = async (n: string, e: any) => {
		for (const f of handlers[n] ?? []) await f(e, ctx);
	};
	const runCmd = async (name: string, args = "") => {
		await commands[name].handler(args, ctx);
	};
	return { fire, runCmd, statuses, watchStatuses, notifications, dir, statePath: join(dir, "live-throughput-state.json") };
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

function textDelta(chars: number, tokens?: number) {
	return {
		message: { role: "assistant" },
		assistantMessageEvent: {
			type: "text_delta",
			delta: "x".repeat(chars),
			...(tokens !== undefined ? { partial: { usage: { output: tokens } } } : {}),
		},
	};
}
function thinkDelta(chars: number, tokens?: number) {
	return {
		message: { role: "assistant" },
		assistantMessageEvent: {
			type: "thinking_delta",
			delta: "y".repeat(chars),
			...(tokens !== undefined ? { partial: { usage: { output: tokens } } } : {}),
		},
	};
}
function assistantStart(model = "m1") {
	return { message: { role: "assistant", provider: "test", model } };
}
function end(usage: any, stopReason = "stop") {
	return { message: { role: "assistant", stopReason, usage } };
}

async function startTurn(fire: (n: string, e: any) => Promise<void>, model = "m1") {
	await fire("session_start", {});
	await fire("before_provider_request", {});
	await fire("message_start", assistantStart(model));
}

const lastTokStatus = (statuses: Status[]) =>
	[...statuses].reverse().find((s) => s?.includes("tok/s")) ?? "n/a";

let passed = 0;
function ok(name: string, fn: () => void) {
	try {
		fn();
		passed++;
		console.log(`  ✓ ${name}`);
	} catch (err) {
		console.error(`  ✗ ${name}`);
		console.error(err instanceof Error ? err.message : err);
		process.exitCode = 1;
	}
}

async function testA() {
	const { fire, statuses } = harness();
	await startTurn(fire);
	await sleep(250);
	for (let i = 0; i < 50; i++) {
		await fire("message_update", textDelta(5));
		await sleep(20);
	}
	await fire("message_end", end({ input: 1000, output: 100, cacheRead: 0, cacheWrite: 0 }));

	ok("A first frame is 'warming up'", () => {
		assert.match(statuses[2]!, /warming up/);
		assert.doesNotMatch(statuses[2]!, /tok\/s/);
	});
	ok("A final decode rate is plausible (~90-110 tok/s)", () => {
		const live = lastTokStatus(statuses);
		const m = /([\d.]+) tok\/s TTFT: ([\d.]+)s\s+(\d+) tok/.exec(live);
		assert.ok(m, `unexpected format: ${live}`);
		const v = Number(m![1]);
		assert.ok(v > 80 && v < 120, `rate ${v}`);
	});
	ok("A shows Prompt count, not Input/TTFT", () => {
		const last = statuses[statuses.length - 1]!;
		assert.match(last, /Prompt: 1\.0k tok/);
		assert.doesNotMatch(last, /Input\/TTFT/);
	});
}

async function testB() {
	const { fire, statuses } = harness();
	await startTurn(fire);
	await sleep(300);
	await fire("message_update", textDelta(396));
	await sleep(500);
	await fire("message_update", textDelta(4));
	await fire("message_end", end({ input: 1000, output: 100, cacheRead: 0, cacheWrite: 0 }));

	ok("B batched final ~2 tok/s (not 198)", () => {
		const m = /([\d.]+) tok\/s TTFT:/.exec(lastTokStatus(statuses));
		assert.ok(m, `no rate: ${lastTokStatus(statuses)}`);
		const v = Number(m![1]);
		assert.ok(v < 5, `rate ${v}`);
	});
}

async function testC() {
	const { fire, statuses } = harness();
	await startTurn(fire);
	await fire("message_update", textDelta(4));
	await fire("message_end", end({ input: 10, output: 5, cacheRead: 0, cacheWrite: 0 }));
	ok("C single-chunk output -> rate unavailable", () => {
		assert.match(statuses[statuses.length - 1]!, /rate unavailable/);
	});
}

async function testD() {
	const { fire, statuses } = harness();
	await startTurn(fire);
	await fire("message_update", textDelta(1));
	await fire("message_end", end({ input: 10, output: 0, cacheRead: 0, cacheWrite: 0 }));
	ok("D explicit zero output -> '0 tok'", () => {
		assert.match(statuses[statuses.length - 1]!, /  0 tok/);
	});
}

async function testE() {
	const { fire, statuses } = harness();
	await startTurn(fire);
	await fire("message_update", textDelta(1));
	await fire("message_end", end({ input: 10, output: 5, cacheRead: 0, cacheWrite: 0 }, "aborted"));
	ok("E aborted -> 'aborted' status", () => {
		assert.match(statuses[statuses.length - 1]!, /aborted/);
	});
}

async function testF() {
	const { fire, statuses } = harness();
	await startTurn(fire);
	await fire("message_update", textDelta(1));
	await fire("message_end", end({ input: 10, output: 5, cacheRead: 0, cacheWrite: 0 }, "error"));
	ok("F error -> 'error' status", () => {
		assert.match(statuses[statuses.length - 1]!, /error/);
	});
}

async function testG() {
	const { fire, statuses } = harness();
	await startTurn(fire);
	await sleep(250);
	for (let i = 1; i <= 60; i++) {
		await fire("message_update", textDelta(2, i));
		await sleep(15);
	}
	await fire("message_end", end({ input: 500, output: 60, cacheRead: 0, cacheWrite: 0 }));
	ok("G exact-usage provider live has no '~'", () => {
		const live = lastTokStatus(statuses);
		assert.match(live, /  60 tok/);
		assert.doesNotMatch(live, /~/);
	});
}

async function testH() {
	const dir = mkdtempSync(join(tmpdir(), "ltps-"));
	try {
		const first = harness("tui", dir);
		await startTurn(first.fire);
		await sleep(250);
		for (let i = 0; i < 60; i++) {
			await first.fire("message_update", textDelta(2));
			await sleep(15);
		}
		await first.fire("message_end", end({ input: 500, output: 60, cacheRead: 0, cacheWrite: 0 }));
		ok("H calibrates to observed ratio 2 (2 chars/token)", () => {
			const state = JSON.parse(readFileSync(first.statePath, "utf8"));
			const bucket = state.models["test/m1"].other;
			assert.ok(Math.abs(bucket.ratio - 2) < 0.01, `ratio ${bucket.ratio}`);
			assert.ok(bucket.samples >= 1);
		});

		// A fresh instance in the same dir must load the learned ratio.
		const fresh = harness("tui", dir);
		await startTurn(fresh.fire);
		await sleep(250);
		for (let i = 0; i < 60; i++) {
			await fresh.fire("message_update", textDelta(2));
			await sleep(15);
		}
		const freshLive = lastTokStatus(fresh.statuses);
		ok("H reloaded instance uses persisted ratio (~60 tok)", () => {
			const m = /\s{2,}~?([\d.]+) tok/.exec(freshLive);
			assert.ok(m, `live: ${freshLive}`);
			const v = Number(m![1]);
			assert.ok(v > 40 && v <= 60, `tokens ${v} in ${freshLive}`);
		});
	} finally {
		rmSync(dir, { recursive: true, force: true });
	}
}

async function testI() {
	const dir = mkdtempSync(join(tmpdir(), "ltps-"));
	try {
		const { fire } = harness("tui", dir);
		await startTurn(fire);
		await sleep(250);
		for (let i = 0; i < 30; i++) {
			await fire("message_update", thinkDelta(1)); // 1 char/token
			await sleep(10);
		}
		for (let i = 0; i < 30; i++) {
			await fire("message_update", textDelta(4)); // 4 chars/token
			await sleep(10);
		}
		await fire("message_end", end({ input: 10, output: 60, reasoning: 30, cacheRead: 0, cacheWrite: 0 }));
		ok("I per-content calibration stores distinct thinking/other ratios", () => {
			const state = JSON.parse(readFileSync(join(dir, "live-throughput-state.json"), "utf8"));
			const bucket = state.models["test/m1"];
			assert.ok(Math.abs(bucket.thinking.ratio - 1) < 0.01, `thinking ${bucket.thinking.ratio}`);
			assert.ok(Math.abs(bucket.other.ratio - 4) < 0.01, `other ${bucket.other.ratio}`);
		});
	} finally {
		rmSync(dir, { recursive: true, force: true });
	}
}

async function testJ() {
	const { fire, statuses } = harness();
	await fire("message_start", assistantStart()); // no before_provider_request
	await fire("message_update", textDelta(4));
	await fire("message_end", end({ input: 10, output: 5, cacheRead: 0, cacheWrite: 0 }));
	ok("J missing request hook -> TTFT flagged approximate", () => {
		assert.match(statuses[statuses.length - 1]!, /~TTFT:/);
	});
}

async function testK() {
	const dir = mkdtempSync(join(tmpdir(), "ltps-"));
	writeFileSync(
		join(dir, "live-throughput-config.json"),
		JSON.stringify({ idleClearMs: 50, updateIntervalMs: 0, minLiveWindowMs: 0 }),
	);
	try {
		const { fire, statuses } = harness("tui", dir);
		await startTurn(fire);
		await fire("message_update", textDelta(4));
		await fire("message_end", end({ input: 10, output: 5, cacheRead: 0, cacheWrite: 0 }));
		await sleep(120);
		ok("K idleClearMs config clears status after idle", () => {
			assert.equal(statuses[statuses.length - 1], undefined);
		});
	} finally {
		rmSync(dir, { recursive: true, force: true });
	}
}

async function testL() {
	const dir = mkdtempSync(join(tmpdir(), "ltps-"));
	writeFileSync(
		join(dir, "live-throughput-config.json"),
		JSON.stringify({ statusModes: ["tui"] }),
	);
	try {
		const { fire, statuses } = harness("rpc", dir);
		await startTurn(fire);
		await fire("message_update", textDelta(4));
		ok("L statusModes config suppresses RPC", () => {
			assert.equal(statuses.length, 0);
		});
	} finally {
		rmSync(dir, { recursive: true, force: true });
	}
}

async function testM() {
	const { fire, statuses } = harness("rpc");
	await startTurn(fire);
	await fire("message_update", textDelta(4));
	ok("M RPC mode receives status by default", () => {
		assert.ok(
			statuses.length > 0 &&
				statuses.some((s) => s?.includes("tok/s") || s?.includes("waiting")),
		);
	});
}

async function testN() {
	const { fire, statuses } = harness();
	await startTurn(fire);
	await fire("message_end", end({ input: 12345, output: 5, cacheRead: 0, cacheWrite: 0 }));
	ok("N large prompt count is formatted (12.3k)", () => {
		assert.match(statuses[statuses.length - 1]!, /Prompt: 12\.3k tok/);
	});
}

async function testO() {
	ok("O formatDuration scales s/m/h/d", () => {
		const cases: Array<[number, string]> = [
			[0, "0s"],
			[30_000, "30s"],
			[59_000, "59s"],
			[60_000, "1m 0s"],
			[90_000, "1m 30s"],
			[59 * 60_000, "59m 0s"],
			[3_600_000, "1h 0m"],
			[3_661_000, "1h 1m"],
			[86_399_000, "23h 59m"],
			[86_400_000, "1d 0h"],
			[90_000_000, "1d 1h"],
		];
		for (const [ms, expected] of cases) {
			assert.equal(formatDuration(ms), expected, `${ms}ms -> ${formatDuration(ms)}`);
		}
	});
}

async function testP() {
	const { fire, statuses } = harness();
	await fire("agent_start", {});
	await startTurn(fire);
	await sleep(250);
	for (let i = 0; i < 20; i++) {
		await fire("message_update", textDelta(4));
		await sleep(15);
	}
	await fire("message_end", end({ input: 500, output: 20, cacheRead: 0, cacheWrite: 0 }));
	await fire("agent_settled", {});
	ok("P agent_settled appends 'took Xs' to the final status", () => {
		const last = statuses[statuses.length - 1]!;
		assert.match(last, /took \d+s$/);
		assert.match(last, /tok\/s/);
	});
}

async function testQ() {
	const dir = mkdtempSync(join(tmpdir(), "ltps-"));
	writeFileSync(join(dir, "live-throughput-config.json"), JSON.stringify({ showElapsed: false }));
	try {
		const { fire, statuses } = harness("tui", dir);
		await fire("agent_start", {});
		await startTurn(fire);
		await fire("message_update", textDelta(4));
		await fire("message_end", end({ input: 10, output: 5, cacheRead: 0, cacheWrite: 0 }));
		await fire("agent_settled", {});
		ok("Q showElapsed:false suppresses 'took'", () => {
			assert.doesNotMatch(statuses[statuses.length - 1]!, /took/);
		});
	} finally {
		rmSync(dir, { recursive: true, force: true });
	}
}

async function testR() {
	ok("R parsePrefillMetrics sums local_compute + ttft across engines", () => {
		const text = [
			"# HELP vllm:prompt_tokens_by_source_total ...",
			'vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"} 1000',
			'vllm:prompt_tokens_by_source_total{engine="0",source="local_cache_hit"} 999999',
			'vllm:prompt_tokens_by_source_total{engine="1",source="local_compute"} 200',
			'vllm:time_to_first_token_seconds_sum{engine="0"} 10.5',
			'vllm:time_to_first_token_seconds_sum{engine="1"} 12.5',
			'vllm:time_to_first_token_seconds_count{engine="0"} 1',
			'vllm:time_to_first_token_seconds_count{engine="1"} 2',
		].join("\n");
		const snap = parsePrefillMetrics(text);
		assert.equal(snap.localCompute, 1200);
		assert.equal(snap.ttftSum, 23);
		assert.equal(snap.ttftCount, 3);
	});
}

async function testS() {
	const dir = mkdtempSync(join(tmpdir(), "ltps-"));
	writeFileSync(
		join(dir, "live-throughput-config.json"),
		JSON.stringify({ metricsUrls: { test: "http://metrics.local" }, metricsTimeoutMs: 200 }),
	);
	const origFetch = globalThis.fetch;
	const snapshots = [
		'vllm:prompt_tokens_by_source_total{source="local_compute"} 1000\nvllm:time_to_first_token_seconds_sum 10\nvllm:time_to_first_token_seconds_count 1\n',
		'vllm:prompt_tokens_by_source_total{source="local_compute"} 2600\nvllm:time_to_first_token_seconds_sum 12\nvllm:time_to_first_token_seconds_count 2\n',
	];
	let call = 0;
	(globalThis as any).fetch = async () => ({
		ok: true,
		text: async () => snapshots[Math.min(call++, snapshots.length - 1)],
	});
	try {
		const { fire, statuses } = harness("tui", dir);
		await startTurn(fire); // before_provider_request snapshots #0
		await fire("message_update", textDelta(4));
		await fire("message_end", end({ input: 100, output: 5, cacheRead: 0, cacheWrite: 0 })); // samples #1
		ok("S derives prefill TPS from server metrics (1600 tok / 2s = 800)", () => {
			assert.match(statuses[statuses.length - 1]!, /800 t\/s/);
		});
	} finally {
		globalThis.fetch = origFetch;
		rmSync(dir, { recursive: true, force: true });
	}
}

async function testT() {
	const { fire, statuses } = harness();
	await startTurn(fire);
	// Big batched first chunk: ~100 estimated tokens at seed ratio 4.
	await fire("message_update", textDelta(400));
	await sleep(300); // pass minLiveWindowMs
	// Only ~1 token actually decoded inside the window.
	await fire("message_update", textDelta(4));
	ok("T live fencepost excludes chunk 1 (no inflation)", () => {
		const live = lastTokStatus(statuses);
		const m = /([\d.]+) tok\/s/.exec(live);
		assert.ok(m, `no rate: ${live}`);
		const v = Number(m![1]);
		assert.ok(v < 20, `rate ${v} (chunk 1 must be excluded)`);
	});
}

async function testU() {
	const { fire, statuses } = harness();
	await startTurn(fire);
	await fire("message_update", textDelta(4));
	await fire("message_end", end({ input: 10, output: 5, cacheRead: 0, cacheWrite: 0 }));
	await fire("session_shutdown", {});
	ok("U session_shutdown clears the status line", () => {
		assert.equal(statuses[statuses.length - 1], undefined);
	});
}

async function testV() {
	const { fire, statuses } = harness();
	await fire("agent_start", {});
	await startTurn(fire);
	await fire("message_update", textDelta(4));
	await sleep(250);
	await fire("message_update", textDelta(4));
	await fire("message_end", end({ input: 100, output: 5, cacheRead: 0, cacheWrite: 0 }));
	await fire("turn_end", {});
	const afterTurnEnd = statuses[statuses.length - 1];
	await fire("agent_settled", {});
	const finalStatus = statuses[statuses.length - 1]!;
	ok("V turn_end clears footer; agent_settled restores final line", () => {
		assert.equal(afterTurnEnd, undefined);
		assert.match(finalStatus, /tok\/s/);
		assert.match(finalStatus, /took/);
	});
}

async function testW() {
	const dir = mkdtempSync(join(tmpdir(), "ltps-"));
	writeFileSync(
		join(dir, "live-throughput-config.json"),
		JSON.stringify({ showGenerationTps: true }),
	);
	try {
		const { fire, statuses } = harness("tui", dir);
		await startTurn(fire);
		await fire("message_update", textDelta(4));
		await fire("message_end", end({ input: 100, output: 50, cacheRead: 0, cacheWrite: 0 }));
		ok("W generation throughput = output / (request -> message_end)", () => {
			assert.match(statuses[statuses.length - 1]!, /gen: [\d.]+ tok\/s/);
		});
	} finally {
		rmSync(dir, { recursive: true, force: true });
	}
}

async function testX() {
	const { fire, statuses } = harness();
	await startTurn(fire);
	// Big first chunk (~100 est. tokens), then ~1 est. token inside the window.
	await fire("message_update", textDelta(400));
	await sleep(300);
	await fire("message_update", textDelta(4));
	// No provider output usage -> final uses the estimated fallback path.
	await fire("message_end", end({ input: 10, cacheRead: 0, cacheWrite: 0 }));
	ok("X estimated final rate also excludes chunk 1", () => {
		const final = lastTokStatus(statuses);
		const m = /([\d.]+) tok\/s/.exec(final);
		assert.ok(m, `no rate: ${final}`);
		const v = Number(m![1]);
		assert.ok(v < 20, `rate ${v} (chunk 1 must be excluded)`);
	});
}

async function testY() {
	// Server-exact mode: /health decode_live drives the live rate, decode/prefill the final line.
	const dir = mkdtempSync(join(tmpdir(), "ltps-"));
	writeFileSync(join(dir, "live-throughput-config.json"), JSON.stringify({ healthUrls: { test: "http://h/health" }, healthPollMs: 100 }));
	const origFetch = globalThis.fetch;
	let live: any = null;
	let final: any = null;
	(globalThis as any).fetch = async () => ({ ok: true, json: async () => ({ decode_live: live, prefill: { tokens: 4000, seconds: 0.33 }, ...(final ?? {}) }) });
	try {
		const { fire, statuses } = harness("tui", dir);
		await startTurn(fire);
		await fire("message_update", textDelta(4)); // first chunk
		// server: 30 tok/s exactly, while the client sees a chars stream that would estimate ~2x more
		for (let i = 1; i <= 12; i++) {
			live = { active: true, tokens: 30 * i * 0.1, seconds: 0.1 * i };
			await sleep(110);
			await fire("message_update", textDelta(40));
		}
		ok("Y live rate is the server's (30.0 tok/s, no ~)", () => {
			const st = lastTokStatus(statuses);
			assert.match(st, /^\S* ?30\.0 tok\/s/, st);
			assert.ok(!st.includes("~"), st);
			assert.match(st, /TTFT: [\d.]+s \(4\.0k @ 12\.1k t\/s\)/, st);
		});
		live = null;
		final = { decode: { tokens: 200, seconds: 8, tokens_per_call: 4.25 }, prefill: { tokens: 3000, seconds: 6 } };
		await fire("message_end", end({ input: 1000, output: 200, cacheRead: 0, cacheWrite: 0 }));
		ok("Y final line uses server decode + prefill", () => {
			const st = statuses[statuses.length - 1]!;
			assert.match(st, /^\S* ?25\.0 tok\/s/, st);
			assert.match(st, /200 tok \(4\.25\/verify\)/, st);
			assert.match(st, /prefill 3\.0k @ 500 t\/s/, st);
		});
		// mismatch (server stats from another request): client-side numbers stay
		await startTurn(fire);
		await fire("message_update", textDelta(4));
		await sleep(300);
		await fire("message_update", textDelta(400));
		final = { decode: { tokens: 999, seconds: 8 } };
		await fire("message_end", end({ input: 1000, output: 100, cacheRead: 0, cacheWrite: 0 }));
		ok("Y mismatched server count falls back to the client rate", () => {
			const st = statuses[statuses.length - 1]!;
			assert.ok(!st.includes("/verify"), st);
			assert.match(st, /tok\/s/, st);
		});
	} finally {
		globalThis.fetch = origFetch;
		rmSync(dir, { recursive: true, force: true });
	}
}

async function testZ() {
	// Continuous batching aggregate display when C > 1 (both explicit agg_tokens_per_second and batch.slots fallback).
	const dir = mkdtempSync(join(tmpdir(), "ltps-"));
	writeFileSync(
		join(dir, "live-throughput-config.json"),
		JSON.stringify({ healthUrls: { test: "http://h/health" }, healthPollMs: 100 }),
	);
	const origFetch = globalThis.fetch;
	let payload: any = {};
	(globalThis as any).fetch = async () => ({ ok: true, json: async () => payload });
	try {
		// 1) C == 1: unchanged single-client display (no "agg", no "(C=")
		{
			const { fire, statuses } = harness("tui", dir);
			await startTurn(fire);
			await fire("message_update", textDelta(4));
			for (let i = 1; i <= 5; i++) {
				payload = { decode_live: { active: true, batch_size: 1, tokens: 3 * i, seconds: 0.1 * i } };
				await sleep(110);
				await fire("message_update", textDelta(12));
			}
			const live = lastTokStatus(statuses);
			ok("Z C=1 keeps single-client display unchanged", () => {
				assert.match(live, /tok\/s/, live);
				assert.ok(!live.includes("agg "), live);
				assert.ok(!live.includes("(C="), live);
			});
			await fire("message_end", end({ input: 500, output: 15, cacheRead: 0, cacheWrite: 0 }));
		}

		// 2) C == 3 with explicit agg_tokens_per_second: shown live and on final message_end
		{
			const { fire, statuses } = harness("tui", dir);
			await startTurn(fire);
			await fire("message_update", textDelta(4));
			for (let i = 1; i <= 6; i++) {
				payload = {
					decode_live: {
						active: true,
						batch_size: 3,
						tokens: 6 * i,
						seconds: 0.1 * i,
						agg_tokens_per_second: 62.5,
					},
				};
				await sleep(110);
				await fire("message_update", textDelta(12));
			}
			const live = lastTokStatus(statuses);
			ok("Z C=3 live shows client rate + agg 62.5 tok/s (C=3)", () => {
				assert.match(live, /tok\/s.*\| agg 62\.5 tok\/s \(C=3\)/, live);
			});
			payload = { decode_live: null };
			await fire("message_end", end({ input: 500, output: 30, cacheRead: 0, cacheWrite: 0 }));
			const fin = statuses[statuses.length - 1]!;
			ok("Z C=3 final appends agg 62.5 tok/s (C=3)", () => {
				assert.match(fin, /tok\/s \| agg 62\.5 tok\/s \(C=3\)/, fin);
			});
		}

		// 3) C == 2 without agg_tokens_per_second (existing server fallback via batch.slots pos deltas)
		{
			const { fire, statuses } = harness("tui", dir);
			await startTurn(fire);
			await fire("message_update", textDelta(4));
			for (let i = 1; i <= 14; i++) {
				// 2 slots each advancing 3 tokens per 100ms -> ~60 tok/s aggregate
				payload = {
					decode_live: { active: true, batch_size: 2, tokens: 6 * i, seconds: 0.1 * i, tokens_per_second: 15.0 },
					batch: {
						decoding_slots: 2,
						slots: [
							{ id: 0, state: "decoding", pos: 6000 + 3 * i },
							{ id: 1, state: "decoding", pos: 4000 + 3 * i },
						],
					},
				};
				await sleep(105);
				await fire("message_update", textDelta(12));
			}
			const live = lastTokStatus(statuses);
			ok("Z C=2 batch.slots pos-delta fallback estimates ~50-70 tok/s agg", () => {
				const m = /\| agg ([\d.]+) tok\/s \(C=2\)/.exec(live);
				assert.ok(m, `expected agg (C=2) in: ${live}`);
				const v = Number(m![1]);
				assert.ok(v > 40 && v < 80, `unexpected fallback agg rate ${v} in: ${live}`);
			});
			payload = { decode_live: null };
			await fire("message_end", end({ input: 500, output: 42, cacheRead: 0, cacheWrite: 0 }));
		}

		// 4) Prefill-phase polls + stale live.tokens_per_second must NOT drag down aggregate TPS
		{
			const { fire, statuses } = harness("tui", dir);
			await startTurn(fire);
			// Simulate 400ms of prefill while 3 other slots are interleaved-decoding slowly (stale 15.6 tok/s cumulative)
			for (let i = 1; i <= 4; i++) {
				payload = {
					decode_live: { active: true, batch_size: 3, tokens: 15000, seconds: 960, tokens_per_second: 15.6 },
					batch: {
						decoding_slots: 3,
						slots: [
							{ id: 0, state: "decoding", pos: 19000 + i },
							{ id: 1, state: "decoding", pos: 23000 + i },
							{ id: 2, state: "decoding", pos: 16000 + i },
							{ id: 3, state: "prefilling", pos: 500 * i },
						],
					},
				};
				await sleep(105);
			}
			// Now slot 3 finishes prefill and starts decoding with 3 other slots at ~60 tok/s agg (1.5 tok/slot per 100ms)
			payload = {
				decode_live: { active: true, batch_size: 4, tokens: 15000, seconds: 960, tokens_per_second: 15.6 },
				batch: {
					decoding_slots: 4,
					slots: [
						{ id: 0, state: "decoding", pos: 19010 },
						{ id: 1, state: "decoding", pos: 23010 },
						{ id: 2, state: "decoding", pos: 16010 },
						{ id: 3, state: "decoding", pos: 5933 },
					],
				},
			};
			await fire("message_update", textDelta(4)); // anchors decode immediately
			for (let i = 1; i <= 8; i++) {
				payload = {
					decode_live: { active: true, batch_size: 4, tokens: 15000 + 6 * i, seconds: 960 + 0.1 * i, tokens_per_second: 15.6 },
					batch: {
						decoding_slots: 4,
						slots: [
							{ id: 0, state: "decoding", pos: 19010 + 2 * i },
							{ id: 1, state: "decoding", pos: 23010 + 2 * i },
							{ id: 2, state: "decoding", pos: 16010 + 1 * i },
							{ id: 3, state: "decoding", pos: 5933 + 1 * i },
						],
					},
				};
				await sleep(105);
				await fire("message_update", textDelta(8));
			}
			await fire("message_end", end({ input: 5933, output: 28, cacheRead: 0, cacheWrite: 0 }));
			const fin = statuses[statuses.length - 1]!;
			ok("Z prefill polls & stale cumulative tokens_per_second do not drag down C=4 agg (~57 tok/s)", () => {
				const m = /\| agg ([\d.]+) tok\/s \(C=4\)/.exec(fin);
				assert.ok(m, `expected agg (C=4) in: ${fin}`);
				const v = Number(m![1]);
				assert.ok(v > 40 && v < 80, `unexpected agg rate ${v} (stale fallback?) in: ${fin}`);
			});
		}
	} finally {
		globalThis.fetch = origFetch;
		rmSync(dir, { recursive: true, force: true });
	}
}

async function testAA() {
	// Standalone /tps watch in an idle Pi session monitors aggregate TPS, slots, KV, and idle state.
	const dir = mkdtempSync(join(tmpdir(), "ltps-"));
	writeFileSync(
		join(dir, "live-throughput-config.json"),
		JSON.stringify({ healthUrls: { test: "http://h/health" }, healthPollMs: 100 }),
	);
	const origFetch = globalThis.fetch;
	let payload: any = {
		decode_live: { active: true, batch_size: 3, agg_tokens_per_second: 57.6 },
		batch: {
			max_batch: 4,
			decoding_slots: 3,
			prefilling_slots: 0,
			kv_pool_used: 106496,
			kv_pool_cap: 196608,
			queued: 0,
			slots: [
				{ id: 0, state: "decoding", pos: 19566, ctx: 32768 },
				{ id: 1, state: "decoding", pos: 23956, ctx: 32768 },
				{ id: 2, state: "decoding", pos: 16725, ctx: 32768 },
				{ id: 3, state: "idle", pos: 5999, ctx: 8192 },
			],
		},
	};
	(globalThis as any).fetch = async () => ({ ok: true, json: async () => payload });
	try {
		const { runCmd, watchStatuses } = harness("tui", dir);
		await runCmd("tps", "watch");
		await sleep(150);
		ok("AA /tps watch updates idle Pi session with live agg TPS, C=3/4, KV, and slots", () => {
			const last = watchStatuses[watchStatuses.length - 1] ?? "";
			assert.match(last, /agg 57\.6 tok\/s \(C=3\/4\)/, last);
			assert.match(last, /KV 106\.5k\/196\.6k/, last);
			assert.match(last, /\[0:19\.6k 1:24\.0k 2:16\.7k\]/, last);
		});
		payload = {
			decode_live: null,
			batch: { max_batch: 4, decoding_slots: 0, prefilling_slots: 0, kv_pool_used: 106496, kv_pool_cap: 196608, queued: 0, slots: [] },
		};
		await sleep(150);
		ok("AA /tps watch transitions cleanly to idle (0/4) when no slots are active", () => {
			const last = watchStatuses[watchStatuses.length - 1] ?? "";
			assert.match(last, /idle \(0\/4\) \| KV 106\.5k\/196\.6k/, last);
		});
		await runCmd("tps", "watch off");
		ok("AA /tps watch off clears watch status", () => {
			assert.equal(watchStatuses[watchStatuses.length - 1], undefined);
		});
	} finally {
		globalThis.fetch = origFetch;
		rmSync(dir, { recursive: true, force: true });
	}
}

async function testAB() {
	// Live prefill progress during TTFT wait AND inside /tps watch.
	const dir = mkdtempSync(join(tmpdir(), "ltps-"));
	writeFileSync(
		join(dir, "live-throughput-config.json"),
		JSON.stringify({ healthUrls: { test: "http://h/health" }, healthPollMs: 100 }),
	);
	const origFetch = globalThis.fetch;
	let payload: any = {
		decode_live: null,
		batch: {
			max_batch: 4,
			decoding_slots: 0,
			prefilling_slots: 1,
			kv_pool_used: 40960,
			kv_pool_cap: 196608,
			queued: 0,
			slots: [{ id: 1, state: "prefilling", pos: 18200, ctx: 32768, prompt_len: 26500, prefill_pos: 18200 }],
		},
	};
	(globalThis as any).fetch = async () => ({ ok: true, json: async () => payload });
	try {
		const { fire, runCmd, statuses, watchStatuses } = harness("tui", dir);
		await startTurn(fire);
		await sleep(150);
		ok("AB waiting turn shows live prefill progress (18.2k/26.5k (69%))", () => {
			const last = statuses[statuses.length - 1] ?? "";
			assert.match(last, /prefilling 18\.2k\/26\.5k \(69%\)/, last);
			assert.match(last, /TTFT: \d+s/, last);
		});
		await runCmd("tps", "watch");
		await sleep(150);
		ok("AB /tps watch shows prefill progress per slot", () => {
			const last = watchStatuses[watchStatuses.length - 1] ?? "";
			assert.match(last, /prefilling \(1\/4\)/, last);
			assert.match(last, /\[1:18\.2k\/26\.5k\(69%\)P\]/, last);
		});
		await runCmd("tps", "watch off");
		await fire("session_shutdown", {});
	} finally {
		globalThis.fetch = origFetch;
		rmSync(dir, { recursive: true, force: true });
	}
}

async function testAC() {
	// Cluster power (Watts) display for TP2 (sum + per-node split) and single-node, plus prefix-hit prefill pos.
	ok("AC formatClusterPower formats TP2 total + node split, partial TP2, single Mac, and empty", () => {
		assert.equal(
			formatClusterPower({
				total_w: 98.2,
				tp_size: 2,
				complete: true,
				nodes: [
					{ rank: 0, host: "m6", watts: 47.9 },
					{ rank: 1, host: "m6b", watts: 50.3 },
				],
			}),
			"98W (48+50)",
		);
		assert.equal(
			formatClusterPower({ total_w: 48.1, tp_size: 2, complete: false, nodes: [{ rank: 0, watts: 48.1 }] }),
			"48W+",
		);
		assert.equal(formatClusterPower({ total_w: 47.6, tp_size: 1, complete: true, nodes: [{ rank: 0, watts: 47.6 }] }), "48W");
		assert.equal(formatClusterPower(null), "");
	});

	const dir = mkdtempSync(join(tmpdir(), "ltps-"));
	writeFileSync(
		join(dir, "live-throughput-config.json"),
		JSON.stringify({ healthUrls: { test: "http://h/health" }, healthPollMs: 100 }),
	);
	const origFetch = globalThis.fetch;
	let payload: any = {
		decode_live: { active: true, batch_size: 2, agg_tokens_per_second: 33.5 },
		power: {
			total_w: 98.2,
			tp_size: 2,
			complete: true,
			nodes: [
				{ rank: 0, host: "m6", watts: 47.9 },
				{ rank: 1, host: "m6b", watts: 50.3 },
			],
		},
		batch: {
			max_batch: 4,
			decoding_slots: 2,
			prefilling_slots: 1,
			kv_pool_used: 131072,
			kv_pool_cap: 196608,
			queued: 0,
			slots: [
				{ id: 0, state: "decoding", pos: 26600, ctx: 32768 },
				{ id: 2, state: "decoding", pos: 28600, ctx: 32768 },
				{ id: 3, state: "prefilling", pos: 31163, ctx: 32768, prompt_len: 31379, prefill_pos: 0 },
			],
		},
	};
	(globalThis as any).fetch = async () => ({ ok: true, json: async () => payload });
	try {
		const { runCmd, watchStatuses } = harness("tui", dir);
		await runCmd("tps", "watch");
		await sleep(150);
		ok("AC /tps watch renders TP2 total watts (98W (48+50)) and prefix-hit prefill progress", () => {
			const last = watchStatuses[watchStatuses.length - 1] ?? "";
			assert.match(last, /KV 131\.1k\/196\.6k \| 98W \(48\+50\)/, last);
			assert.match(last, /3:31\.2k\/31\.4k\(99%\)P/, last);
		});
		payload = {
			decode_live: null,
			power: { total_w: 19.2, tp_size: 2, complete: true, nodes: [{ rank: 0, watts: 9.4 }, { rank: 1, watts: 9.8 }] },
			batch: { max_batch: 4, decoding_slots: 0, prefilling_slots: 0, kv_pool_used: 8192, kv_pool_cap: 196608, queued: 0, slots: [] },
		};
		await sleep(150);
		ok("AC /tps watch renders TP2 idle watts", () => {
			const last = watchStatuses[watchStatuses.length - 1] ?? "";
			assert.match(last, /idle \(0\/4\) \| KV 8\.2k\/196\.6k \| 19W \(9\+10\)/, last);
		});
		await runCmd("tps", "watch off");
	} finally {
		globalThis.fetch = origFetch;
		rmSync(dir, { recursive: true, force: true });
	}
}

async function main() {
	console.log("live-throughput-status tests\n");
	await testA();
	await testB();
	await testC();
	await testD();
	await testE();
	await testF();
	await testG();
	await testH();
	await testI();
	await testJ();
	await testK();
	await testL();
	await testM();
	await testN();
	await testO();
	await testP();
	await testQ();
	await testR();
	await testS();
	await testT();
	await testU();
	await testV();
	await testW();
	await testX();
	await testY();
	await testZ();
	await testAA();
	await testAB();
	await testAC();
	console.log(`\n${passed} passed${process.exitCode ? ", some failed" : ""}`);
}

main();
