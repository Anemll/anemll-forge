import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";

/**
 * live-throughput-status — model-neutral TTFT / decode-TPS footer.
 *
 * Live decode TPS is exact when a provider reports cumulative `usage.output`
 * on intermediate chunks (Gemini-style / non-standard OpenAI servers). Otherwise
 * it falls back to a chars/token estimate calibrated per model and per content
 * kind (thinking vs text/tool-call), learned across messages via EWMA.
 *
 * Provider matrix (live display):
 *   - OpenAI-completions (standard) : estimated (usage arrives in final chunk)
 *   - Anthropic-messages            : estimated
 *   - OpenAI Responses              : estimated
 *   - Gemini / cumulative-usage OAI : exact
 *
 * The final decode rate uses the provider's reported output-token count and the
 * client-observed interval from the first streamed chunk to the last, excluding
 * the tokens delivered in the first chunk (which define the window start).
 *
 * Live rate display modes (switch with /tps, persisted in
 * live-throughput-state.json under "display"):
 *   - window (default): tokens over a short sliding window (default 5 s), i.e.
 *     the near-instantaneous decode rate. Shown as `20.1 tok/s (5s)`. Until
 *     the window fills it uses the time since the first chunk.
 *   - avg: the running average since the message's first chunk (the original
 *     behaviour). Shown as `16.4 tok/s avg`.
 *   - both: `20.1 tok/s (5s) | 16.4 avg`.
 * Env overrides at launch (take precedence over the persisted choice):
 *   PI_TPS_MODE=window|avg|both   PI_TPS_WINDOW_S=5   (window clamped to 1..60 s)
 * Commands: /tps (toggle window<->avg), /tps window [secs], /tps avg,
 *   /tps both [secs], /tps status.
 *
 * Server-exact mode (22 Nov 2026, anemll-forge servers): when
 * live-throughput-config.json maps the provider in "healthUrls" (provider id ->
 * the server's GET /health URL), the live rate comes from the server's own
 * decode counter (`decode_live`: tokens and seconds on the server clock, polled
 * every healthPollMs, default 1000), and the final line from the request's
 * server stats (`decode`: tokens / decode seconds, tokens per verify call;
 * `prefill`: prompt tokens actually computed / prefill seconds). The final stats
 * are used only when the server's decode token count equals usage.output (same
 * request); otherwise the client-side numbers below are shown. Speculative /
 * tree decoding delivers tokens in bursts per verify cycle and chars/token varies
 * with content, so this is the only exact readout for those servers.
 */

const STATUS_KEY = "live-throughput";
const WATCH_STATUS_KEY = "live-throughput-watch";

interface RatioState {
	ratio: number;
	samples: number;
}

interface ModelState {
	thinking: RatioState;
	other: RatioState;
}

type TpsMode = "window" | "avg" | "both";

interface DisplayPrefs {
	mode: TpsMode;
	windowSeconds: number;
}

interface PersistedState {
	version: number;
	models: Record<string, ModelState>;
	display?: DisplayPrefs;
}

const DEFAULT_DISPLAY: DisplayPrefs = { mode: "window", windowSeconds: 5 };
const WINDOW_MIN_S = 1;
const WINDOW_MAX_S = 60;
// Minimum sample span before a sliding-window rate is trusted; below this the
// rate falls back to the since-first-chunk average (avoids burst spikes).
const MIN_WINDOW_SPAN_MS = 1000;

function parseMode(value: unknown): TpsMode | undefined {
	if (typeof value !== "string") return undefined;
	const v = value.trim().toLowerCase();
	if (v === "window" || v === "win" || v === "inst" || v === "instant") return "window";
	if (v === "avg" || v === "average") return "avg";
	if (v === "both") return "both";
	return undefined;
}

function parseWindowSeconds(value: unknown): number | undefined {
	const n = typeof value === "string" ? Number(value.trim().replace(/s$/i, "")) : value;
	if (!isFiniteNumber(n) || n <= 0) return undefined;
	return clampNumber(n, WINDOW_MIN_S, WINDOW_MAX_S);
}

function parseDisplay(raw: unknown): DisplayPrefs | undefined {
	if (!raw || typeof raw !== "object") return undefined;
	const candidate = raw as { mode?: unknown; windowSeconds?: unknown };
	const mode = parseMode(candidate.mode);
	if (!mode) return undefined;
	return {
		mode,
		windowSeconds: parseWindowSeconds(candidate.windowSeconds) ?? DEFAULT_DISPLAY.windowSeconds,
	};
}

/** Read only the persisted display prefs (so another Pi instance's /tps choice is kept). */
function readDiskDisplay(path: string): DisplayPrefs | undefined {
	if (!existsSync(path)) return undefined;
	try {
		return parseDisplay((JSON.parse(readFileSync(path, "utf8")) as { display?: unknown }).display);
	} catch {
		return undefined;
	}
}

export interface RateSample {
	t: number; // ms
	tokens: number; // cumulative (gross) tokens at t
}

/**
 * Append a sample and prune so that exactly one sample at or before
 * (t - windowMs) is retained as the window anchor.
 */
export function pushRateSample(samples: RateSample[], sample: RateSample, windowMs: number): void {
	samples.push(sample);
	const cutoff = sample.t - windowMs;
	let drop = 0;
	while (drop + 1 < samples.length && samples[drop + 1].t <= cutoff) drop++;
	if (drop > 0) samples.splice(0, drop);
}

/**
 * Sliding-window rate (tokens/s): (tokens_now - tokens_anchor) / (t_now - t_anchor).
 * The anchor is the newest sample at or before now - window, or the first sample
 * (the first chunk) while the window is still filling. Returns undefined when
 * the span is below MIN_WINDOW_SPAN_MS.
 */
export function windowRate(
	samples: RateSample[],
	now: number,
	tokensNow: number,
): { rate: number; spanSeconds: number } | undefined {
	if (samples.length === 0) return undefined;
	const anchor = samples[0];
	const spanMs = now - anchor.t;
	if (spanMs < MIN_WINDOW_SPAN_MS) return undefined;
	return { rate: Math.max(0, tokensNow - anchor.tokens) / (spanMs / 1000), spanSeconds: spanMs / 1000 };
}

interface Config {
	charsPerTokenSeed: number;
	ewmaAlpha: number;
	ratioMin: number;
	ratioMax: number;
	updateIntervalMs: number;
	minLiveWindowMs: number;
	idleClearMs: number;
	showElapsed: boolean;
	clearOnTurnEnd: boolean;
	showGenerationTps: boolean;
	metricsUrls: Record<string, string>;
	metricsTimeoutMs: number;
	statusModes: string[];
	healthUrls: Record<string, string>;
	healthPollMs: number;
}

const DEFAULT_CONFIG: Config = {
	charsPerTokenSeed: 4,
	ewmaAlpha: 0.3,
	ratioMin: 1,
	ratioMax: 16,
	updateIntervalMs: 200,
	minLiveWindowMs: 200,
	idleClearMs: 0, // 0 = keep the final status until the next turn
	showElapsed: true, // append 'took X' at agent_settled
	clearOnTurnEnd: true, // clear the footer while idle between turns
	showGenerationTps: false, // show output/(request->message_end): gen throughput
	// provider id -> Prometheus /metrics URL. Empty by default: prefill TPS is
	// only shown when the backend exposes server-side prefill metrics.
	metricsUrls: {},
	metricsTimeoutMs: 500,
	statusModes: ["tui", "rpc"],
	// provider id -> anemll-forge GET /health URL (server-exact tokens and timing).
	healthUrls: {},
	healthPollMs: 1000,
};

function isFiniteNumber(value: unknown): value is number {
	return typeof value === "number" && Number.isFinite(value);
}

function clampNumber(value: number, min: number, max: number): number {
	return Math.min(max, Math.max(min, value));
}

function positiveNumber(value: unknown): number | undefined {
	return isFiniteNumber(value) && value > 0 ? value : undefined;
}

function loadConfig(path: string): Config {
	const config: Config = { ...DEFAULT_CONFIG };
	if (!existsSync(path)) return config;
	try {
		const raw = JSON.parse(readFileSync(path, "utf8")) as Record<string, unknown>;
		if (isFiniteNumber(raw.charsPerTokenSeed) && raw.charsPerTokenSeed > 0) {
			config.charsPerTokenSeed = raw.charsPerTokenSeed;
		}
		if (isFiniteNumber(raw.ewmaAlpha)) {
			config.ewmaAlpha = clampNumber(raw.ewmaAlpha, 0, 1);
		}
		if (isFiniteNumber(raw.ratioMin) && raw.ratioMin > 0) config.ratioMin = raw.ratioMin;
		if (isFiniteNumber(raw.ratioMax) && raw.ratioMax > config.ratioMin) {
			config.ratioMax = raw.ratioMax;
		}
		if (isFiniteNumber(raw.updateIntervalMs) && raw.updateIntervalMs >= 0) {
			config.updateIntervalMs = raw.updateIntervalMs;
		}
		if (isFiniteNumber(raw.minLiveWindowMs) && raw.minLiveWindowMs >= 0) {
			config.minLiveWindowMs = raw.minLiveWindowMs;
		}
		if (isFiniteNumber(raw.idleClearMs) && raw.idleClearMs >= 0) {
			config.idleClearMs = raw.idleClearMs;
		}
		if (typeof raw.showElapsed === "boolean") {
			config.showElapsed = raw.showElapsed;
		}
		if (typeof raw.clearOnTurnEnd === "boolean") {
			config.clearOnTurnEnd = raw.clearOnTurnEnd;
		}
		if (typeof raw.showGenerationTps === "boolean") {
			config.showGenerationTps = raw.showGenerationTps;
		}
		if (raw.metricsUrls && typeof raw.metricsUrls === "object") {
			const urls: Record<string, string> = {};
			for (const [key, value] of Object.entries(raw.metricsUrls as Record<string, unknown>)) {
				if (typeof value === "string" && value.length > 0) urls[key] = value;
			}
			config.metricsUrls = urls;
		}
		if (isFiniteNumber(raw.metricsTimeoutMs) && raw.metricsTimeoutMs > 0) {
			config.metricsTimeoutMs = raw.metricsTimeoutMs;
		}
		if (raw.healthUrls && typeof raw.healthUrls === "object") {
			const urls: Record<string, string> = {};
			for (const [key, value] of Object.entries(raw.healthUrls as Record<string, unknown>)) {
				if (typeof value === "string" && value.length > 0) urls[key] = value;
			}
			config.healthUrls = urls;
		}
		if (isFiniteNumber(raw.healthPollMs) && raw.healthPollMs >= 100) {
			config.healthPollMs = raw.healthPollMs;
		}
		if (Array.isArray(raw.statusModes)) {
			const modes = raw.statusModes.filter((m): m is string => typeof m === "string");
			if (modes.length > 0) config.statusModes = modes;
		}
	} catch {
		// Ignore malformed config and keep defaults.
	}
	return config;
}

function loadState(path: string): PersistedState {
	const empty: PersistedState = { version: 1, models: {} };
	if (!existsSync(path)) return empty;
	try {
		const raw = JSON.parse(readFileSync(path, "utf8")) as Partial<PersistedState>;
		const models: Record<string, ModelState> = {};
		if (raw.models && typeof raw.models === "object") {
			for (const [key, value] of Object.entries(raw.models)) {
				const candidate = value as Partial<ModelState>;
				const thinking = candidate?.thinking;
				const other = candidate?.other;
				if (
					isFiniteNumber(thinking?.ratio) &&
					isFiniteNumber(thinking?.samples) &&
					isFiniteNumber(other?.ratio) &&
					isFiniteNumber(other?.samples)
				) {
					models[key] = {
						thinking: { ratio: thinking.ratio, samples: thinking.samples },
						other: { ratio: other.ratio, samples: other.samples },
					};
				}
			}
		}
		return { version: 1, models, display: parseDisplay((raw as { display?: unknown }).display) };
	} catch {
		return empty;
	}
}

function saveState(path: string, state: PersistedState): void {
	try {
		mkdirSync(dirname(path), { recursive: true });
		const out: PersistedState = { version: state.version, models: state.models };
		if (state.display) out.display = state.display;
		writeFileSync(path, JSON.stringify(out, null, 2), "utf8");
	} catch {
		// Persistence is best-effort; never break the session over it.
	}
}

function deltaInfo(event: unknown): { kind: "thinking" | "other"; chars: number } | undefined {
	if (!event || typeof event !== "object") return undefined;
	const streamEvent = event as { type?: string; delta?: unknown };
	if (typeof streamEvent.delta !== "string" || streamEvent.delta.length === 0) {
		return undefined;
	}
	if (streamEvent.type === "thinking_delta") {
		return { kind: "thinking", chars: streamEvent.delta.length };
	}
	if (streamEvent.type === "text_delta" || streamEvent.type === "toolcall_delta") {
		return { kind: "other", chars: streamEvent.delta.length };
	}
	return undefined;
}

// Some providers (Gemini-style, non-standard OpenAI servers) send a cumulative
// usage object on intermediate chunks. When present, `partial.usage.output`
// gives the exact token count so far, which beats any chars/token estimate.
function exactOutputTokens(event: unknown): number {
	if (!event || typeof event !== "object") return 0;
	const partial = (event as { partial?: { usage?: { output?: unknown } } }).partial;
	const output = partial?.usage?.output;
	return isFiniteNumber(output) && output > 0 ? output : 0;
}

function seconds(milliseconds: number): number {
	return Math.max(0, milliseconds) / 1000;
}

function rate(value: number, durationSeconds: number): string {
	return (value / Math.max(0.001, durationSeconds)).toFixed(1);
}

function formatTokens(value: number): string {
	if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
	if (value >= 1_000) return `${(value / 1_000).toFixed(1)}k`;
	return String(value);
}

/**
 * Scale a duration for display: seconds below a minute, then minutes, hours,
 * and days. Examples: 30s, 1m 30s, 2h 5m, 1d 3h.
 */
export function formatDuration(milliseconds: number): string {
	const totalSeconds = Math.max(0, Math.round(milliseconds / 1000));
	if (totalSeconds < 60) return `${totalSeconds}s`;
	const totalMinutes = Math.floor(totalSeconds / 60);
	if (totalMinutes < 60) return `${totalMinutes}m ${totalSeconds % 60}s`;
	const totalHours = Math.floor(totalMinutes / 60);
	if (totalHours < 24) return `${totalHours}h ${totalMinutes % 60}m`;
	const days = Math.floor(totalHours / 24);
	return `${days}d ${totalHours % 24}h`;
}

interface PrefillSnapshot {
	/** vLLM tokens actually prefilled (excludes prefix-cache hits). */
	localCompute: number;
	/** Cumulative server time-to-first-token (seconds). */
	ttftSum: number;
	ttftCount: number;
}

/**
 * Parse the handful of vLLM Prometheus counters needed to derive server-side
 * prefill throughput. Prefix caching means `usage.input` (full prompt) hugely
 * overstates real prefill work, so we use `local_compute` tokens divided by the
 * server's TTFT, sampled before/after a request.
 */
export function parsePrefillMetrics(text: string): PrefillSnapshot {
	let localCompute = 0;
	let ttftSum = 0;
	let ttftCount = 0;
	for (const rawLine of text.split("\n")) {
		const line = rawLine.trim();
		if (!line || line.startsWith("#")) continue;
		const match =
			/^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([0-9eE+.\-]+)$/.exec(line);
		if (!match) continue;
		const name = match[1];
		const labels = match[2] ?? "";
		const value = Number(match[3]);
		if (!Number.isFinite(value)) continue;
		if (name === "vllm:prompt_tokens_by_source_total") {
			if (/source="local_compute"/.test(labels)) localCompute += value;
		} else if (name === "vllm:time_to_first_token_seconds_sum") {
			ttftSum += value;
		} else if (name === "vllm:time_to_first_token_seconds_count") {
			ttftCount += value;
		}
	}
	return { localCompute, ttftSum, ttftCount };
}

async function fetchPrefillMetrics(
	url: string,
	timeoutMs: number,
): Promise<PrefillSnapshot | undefined> {
	if (typeof fetch !== "function") return undefined;
	const controller = new AbortController();
	const timer = setTimeout(() => controller.abort(), timeoutMs);
	try {
		const response = await fetch(url, { signal: controller.signal });
		if (!response.ok) return undefined;
		return parsePrefillMetrics(await response.text());
	} catch {
		return undefined;
	} finally {
		clearTimeout(timer);
	}
}

export interface ForgePower {
	total_w?: number;
	soc_w?: number;
	tp_size?: number;
	complete?: boolean;
	source?: string;
	age_s?: number;
	nodes?: Array<{ rank?: number; host?: string; watts?: number; soc_w?: number }>;
}

export interface ForgeHealth {
	decode_live?: {
		active?: boolean;
		batch_size?: number;
		tokens?: number;
		seconds?: number;
		tokens_per_second?: number;
		agg_tokens_per_second?: number;
	} | null;
	decode?: { tokens?: number; seconds?: number; tokens_per_call?: number | null } | null;
	prefill?: { tokens?: number; seconds?: number; cached_tokens?: number } | null;
	power?: ForgePower | null;
	batch?: {
		max_batch?: number;
		active_slots?: number;
		decoding_slots?: number;
		prefilling_slots?: number;
		kv_pool_used?: number;
		kv_pool_cap?: number;
		queued?: number;
		last_batch_size?: number;
		slots?: Array<{
			id: number;
			state: string;
			pos: number;
			ctx: number;
			fed?: number;
			prompt_len?: number;
			prefill_pos?: number;
		}>;
	} | null;
}

async function fetchHealth(url: string, timeoutMs: number): Promise<ForgeHealth | undefined> {
	if (typeof fetch !== "function") return undefined;
	const controller = new AbortController();
	const timer = setTimeout(() => controller.abort(), timeoutMs);
	try {
		const response = await fetch(url, { signal: controller.signal });
		if (!response.ok) return undefined;
		const body = (await response.json()) as unknown;
		return body && typeof body === "object" ? (body as ForgeHealth) : undefined;
	} catch {
		return undefined;
	} finally {
		clearTimeout(timer);
	}
}

/** Format cluster power (Watts), including per-node split when TP > 1. */
export function formatClusterPower(power: ForgePower | null | undefined): string {
	if (!power || !isFiniteNumber(power.total_w) || power.total_w <= 0) return "";
	const total = Math.round(power.total_w);
	const tp = isFiniteNumber(power.tp_size) ? Math.round(power.tp_size) : 1;
	if (tp > 1) {
		const nodeWatts = Array.isArray(power.nodes)
			? power.nodes
					.filter((n) => n && isFiniteNumber(n.watts) && n.watts >= 0)
					.map((n) => Math.round(n.watts!))
			: [];
		if (nodeWatts.length >= 2) return `${total}W (${nodeWatts.join("+")})`;
		if (power.complete === false) return `${total}W+`;
	}
	return `${total}W`;
}

/** Server-exact final stats when the server's decode count matches usage.output. */
export function serverFinal(
	h: ForgeHealth | undefined,
	outputTokens: number | undefined,
): { rate: number; perCall?: number; prefillTokens?: number; prefillRate?: number } | undefined {
	const d = h?.decode;
	if (!d || outputTokens === undefined) return undefined;
	if (!isFiniteNumber(d.tokens) || d.tokens !== outputTokens) return undefined;
	if (!isFiniteNumber(d.seconds) || d.seconds <= 0) return undefined;
	const out: { rate: number; perCall?: number; prefillTokens?: number; prefillRate?: number } = {
		rate: d.tokens / d.seconds,
	};
	if (isFiniteNumber(d.tokens_per_call) && d.tokens_per_call > 0) out.perCall = d.tokens_per_call;
	const p = h?.prefill;
	if (p && isFiniteNumber(p.tokens) && p.tokens > 0 && isFiniteNumber(p.seconds) && p.seconds > 0) {
		out.prefillTokens = p.tokens;
		out.prefillRate = p.tokens / p.seconds;
	}
	return out;
}

export default function (pi: ExtensionAPI) {
	const agentDir =
		process.env.PI_LIVE_THROUGHPUT_DIR || join(homedir(), ".pi", "agent");
	const config = loadConfig(join(agentDir, "live-throughput-config.json"));
	const state = loadState(join(agentDir, "live-throughput-state.json"));
	const statePath = join(agentDir, "live-throughput-state.json");

	// ---- live-rate display prefs -----------------------------------------
	// Precedence: env (PI_TPS_MODE / PI_TPS_WINDOW_S) > persisted /tps choice > default.
	const display: DisplayPrefs = {
		mode: parseMode(process.env.PI_TPS_MODE) ?? state.display?.mode ?? DEFAULT_DISPLAY.mode,
		windowSeconds:
			parseWindowSeconds(process.env.PI_TPS_WINDOW_S) ??
			state.display?.windowSeconds ??
			DEFAULT_DISPLAY.windowSeconds,
	};

	/** Save calibration, preserving whatever display prefs are on disk unless overridden. */
	function persistState(displayOverride?: DisplayPrefs): void {
		const onDisk = displayOverride ?? readDiskDisplay(statePath) ?? state.display;
		state.display = onDisk;
		saveState(statePath, state);
	}

	function displayLabel(): string {
		const w = `${display.windowSeconds}s window`;
		if (display.mode === "window") return `window (${w})`;
		if (display.mode === "avg") return "avg (running average since first chunk)";
		return `both (${w} + avg)`;
	}

	// ---- calibration ------------------------------------------------------
	function getModelState(key: string): ModelState {
		let model = state.models[key];
		if (!model) {
			model = {
				thinking: { ratio: config.charsPerTokenSeed, samples: 0 },
				other: { ratio: config.charsPerTokenSeed, samples: 0 },
			};
			state.models[key] = model;
		}
		return model;
	}

	function ratioFor(key: string, kind: "thinking" | "other"): number {
		const bucket = getModelState(key)[kind];
		return bucket.samples > 0 ? bucket.ratio : config.charsPerTokenSeed;
	}

	function calibrateObserved(key: string, kind: "thinking" | "other", observed: number): void {
		if (!isFiniteNumber(observed) || observed < config.ratioMin || observed > config.ratioMax) {
			return;
		}
		const bucket = getModelState(key)[kind];
		bucket.ratio =
			bucket.samples === 0
				? observed
				: bucket.ratio * (1 - config.ewmaAlpha) + observed * config.ewmaAlpha;
		bucket.samples++;
	}

	function calibrate(key: string, kind: "thinking" | "other", chars: number, tokens: number): void {
		if (tokens <= 0 || chars <= 0) return;
		calibrateObserved(key, kind, chars / tokens);
	}

	function calibrateFromUsage(
		key: string,
		outputTokens: number,
		reasoning: unknown,
	): void {
		const reasoningTokens = positiveNumber(reasoning);
		if (reasoningTokens !== undefined && streamedThinkingChars > 0) {
			calibrate(key, "thinking", streamedThinkingChars, reasoningTokens);
		}
		const otherTokens = outputTokens - (reasoningTokens ?? 0);
		if (otherTokens > 0 && streamedOtherChars > 0) {
			calibrate(key, "other", streamedOtherChars, otherTokens);
		}
		// No reasoning split reported: fall back to a blended sample so both
		// live buckets still learn from the content that actually streamed.
		if (reasoningTokens === undefined && outputTokens > 0) {
			const totalChars = streamedThinkingChars + streamedOtherChars;
			if (totalChars > 0) {
				const blended = totalChars / outputTokens;
				if (streamedThinkingChars > 0) calibrateObserved(key, "thinking", blended);
				if (streamedOtherChars > 0) calibrateObserved(key, "other", blended);
			}
		}
	}

	function estimateTokens(key: string): number {
		return (
			streamedThinkingChars / ratioFor(key, "thinking") +
			streamedOtherChars / ratioFor(key, "other")
		);
	}

	// ---- status / lifecycle ----------------------------------------------
	function setStatus(ctx: ExtensionContext, text?: string): void {
		if (!config.statusModes.includes(ctx.mode)) return;
		lastStatusText = text ?? "";
		ctx.ui.setStatus(
			STATUS_KEY,
			text === undefined ? undefined : ctx.ui.theme.fg("accent", `⚡ ${text}`),
		);
	}

	function setWatchStatus(ctx: ExtensionContext, text?: string): void {
		if (!config.statusModes.includes(ctx.mode)) return;
		ctx.ui.setStatus(
			WATCH_STATUS_KEY,
			text === undefined ? undefined : ctx.ui.theme.fg("accent", `📡 ${text}`),
		);
	}

	let idleTimer: ReturnType<typeof setTimeout> | undefined;
	function clearIdleTimer(): void {
		if (idleTimer !== undefined) {
			clearTimeout(idleTimer);
			idleTimer = undefined;
		}
	}
	function scheduleIdleClear(ctx: ExtensionContext): void {
		clearIdleTimer();
		if (config.idleClearMs > 0) {
			idleTimer = setTimeout(() => {
				idleTimer = undefined;
				setStatus(ctx, undefined);
			}, config.idleClearMs);
		}
	}

	// ---- per-turn state ---------------------------------------------------
	let modelKey = "default";
	let currentProvider = "";
	let lastStatusText = "";
	let agentStartedAt: number | undefined;
	let prefillBefore: Promise<PrefillSnapshot | undefined> | undefined;
	let requestStartedAt: number | undefined;
	let requestHookSeen = false;
	let ttftEstimated = false;
	let firstOutputAt: number | undefined;
	let lastOutputAt: number | undefined;
	let ttftSeconds: number | undefined;
	let streamedThinkingChars = 0;
	let streamedOtherChars = 0;
	let firstChunkTokens = 0;
	let lastExactOutput = 0;
	let sawExactStream = false;
	let lastDisplayAt = 0;
	let rateSamples: RateSample[] = [];
	// server-exact live state (healthUrls)
	let healthUrl: string | undefined;
	let healthTimer: ReturnType<typeof setInterval> | undefined;
	let healthBusy = false;
	let serverTokens = 0;
	let serverSeconds = 0;
	let serverSamples: RateSample[] = [];
	let serverBatchSize = 0;
	let serverAggTps: number | undefined;
	let aggSlotPos: Record<number, number> = {};
	let aggCumTokens = 0;
	let aggSamples: RateSample[] = [];
	let pfSlotPos: Record<number, number> = {};
	let pfCumTokens = 0;
	let pfSamples: RateSample[] = [];
	let peakBatchSize = 0;
	let lastAggTps: number | undefined;
	let serverPower = "";
	let livePrefill: string | undefined; // "4.0k @ 300 t/s" for this request, from /health prefill
	let estAtPoll = 0; // client estimate at the last poll: the count between polls = server count + streamed since
	let liveCtx: ExtensionContext | undefined;

	function stopHealth(): void {
		if (healthTimer !== undefined) {
			clearInterval(healthTimer);
			healthTimer = undefined;
		}
	}

	function renderServerLive(ctx: ExtensionContext): void {
		if (serverTokens <= 0 || serverSeconds <= 0) return;
		const ttft0 = ttftPart();
		const ttft = ttft0 && livePrefill ? `${ttft0} (${livePrefill})` : ttft0;

		// Multi-client continuous batching (C > 1): show this client's stream rate + server aggregate rate
		if (serverBatchSize > 1) {
			const aggStr =
				serverAggTps !== undefined && serverAggTps > 0
					? `agg ${serverAggTps.toFixed(1)} tok/s (C=${serverBatchSize})`
					: `C=${serverBatchSize}`;
			const now = performance.now();
			const exactLive = lastExactOutput > 0;
			const grossTokens = exactLive ? lastExactOutput : estimateTokens(modelKey);
			const liveTokens = Math.max(0, grossTokens - firstChunkTokens);
			const decodeSeconds = firstOutputAt !== undefined ? seconds(now - firstOutputAt) : 0;
			const approx = exactLive ? "" : "~";
			let clientPart: string | undefined;
			if (liveTokens > 0 && decodeSeconds > 0) {
				const avgText = rate(liveTokens, decodeSeconds);
				const win = windowRate(rateSamples, now, grossTokens);
				const winText = win ? win.rate.toFixed(1) : avgText;
				const winLabel = `(${display.windowSeconds}s)`;
				if (display.mode === "avg") clientPart = `${avgText} tok/s avg`;
				else if (display.mode === "both") clientPart = `${winText} tok/s ${winLabel} | ${avgText} avg`;
				else clientPart = `${winText} tok/s ${winLabel}`;
			}
			const rateText = clientPart ? `${clientPart} | ${aggStr}` : aggStr;
			const pwrPart = watchTimer === undefined && serverPower ? ` | ${serverPower}` : "";
			const tokenText = liveTokens > 0 ? `${approx}${formatTokens(Math.round(liveTokens))} tok` : "";
			const body = ttft ? `${rateText}${pwrPart} ${ttft}` : `${rateText}${pwrPart}`;
			setStatus(ctx, tokenText ? `${body}   ${tokenText}` : body);
			return;
		}

		const avgText = (serverTokens / serverSeconds).toFixed(1);
		const win = windowRate(serverSamples, serverSeconds * 1000, serverTokens);
		const winText = win ? win.rate.toFixed(1) : avgText;
		const winLabel = `(${display.windowSeconds}s)`;
		let rateText: string;
		if (display.mode === "avg") rateText = `${avgText} tok/s avg`;
		else if (display.mode === "both") rateText = `${winText} tok/s ${winLabel} | ${avgText} avg`;
		else rateText = `${winText} tok/s ${winLabel}`;
		const pwrPart = watchTimer === undefined && serverPower ? ` | ${serverPower}` : "";
		// exact at each poll; between polls, plus the (estimated) tokens streamed since, so the count moves smoothly
		const between = Math.max(0, estimateTokens(modelKey) - estAtPoll);
		const tokenText = `${formatTokens(Math.round(serverTokens + between))} tok`;
		setStatus(ctx, ttft ? `${rateText}${pwrPart} ${ttft}   ${tokenText}` : `${rateText}${pwrPart}   ${tokenText}`);
	}

	function recordAggHealth(h: ForgeHealth | undefined, nowMs: number): void {
		const live = h?.decode_live;
		const slots = h?.batch?.slots;
		const bSize = isFiniteNumber(live?.batch_size)
			? Math.round(live!.batch_size!)
			: isFiniteNumber(h?.batch?.decoding_slots)
				? Math.round(h!.batch!.decoding_slots!)
				: Array.isArray(slots)
					? slots.filter((s) => s && s.state === "decoding").length
					: 0;
		if (bSize <= 1 && aggSamples.length === 0) {
			serverBatchSize = bSize;
			aggSlotPos = {};
			aggCumTokens = 0;
			aggSamples = [];
			serverAggTps = undefined;
			return;
		}
		if (bSize > 1) serverBatchSize = bSize;
		if (Array.isArray(slots)) {
			let dtok = 0;
			const nextPos: Record<number, number> = {};
			for (const s of slots) {
				if (!s || !isFiniteNumber(s.pos)) continue;
				if (s.state === "decoding") {
					nextPos[s.id] = s.pos;
					if (s.id in aggSlotPos && s.pos > aggSlotPos[s.id]) {
						dtok += s.pos - aggSlotPos[s.id];
					}
				} else if (s.id in aggSlotPos && s.pos > aggSlotPos[s.id] && s.pos - aggSlotPos[s.id] < 500) {
					// Slot just finished decoding since the previous poll; include its final decoded tokens.
					dtok += s.pos - aggSlotPos[s.id];
				}
			}
			aggSlotPos = nextPos;
			aggCumTokens += dtok;
			if (aggSamples.length === 0) aggSamples = [{ t: nowMs, tokens: 0 }];
			else pushRateSample(aggSamples, { t: nowMs, tokens: aggCumTokens }, display.windowSeconds * 1000);
		}
		if (bSize > 1 && isFiniteNumber(live?.agg_tokens_per_second) && live!.agg_tokens_per_second! > 0) {
			serverAggTps = live!.agg_tokens_per_second;
		} else if (aggSamples.length >= 2) {
			const anchor = aggSamples[0];
			const spanMs = nowMs - anchor.t;
			if (spanMs >= 500) {
				const r = Math.max(0, aggCumTokens - anchor.tokens) / (spanMs / 1000);
				if (r > 0) serverAggTps = r;
			}
		}
		if (bSize > peakBatchSize) peakBatchSize = bSize;
		if (serverAggTps !== undefined && serverAggTps > 0) lastAggTps = serverAggTps;
		if (bSize <= 1) {
			serverBatchSize = bSize;
			aggSlotPos = {};
			aggCumTokens = 0;
			aggSamples = [];
			serverAggTps = undefined;
		}
	}

	function renderPrefillWait(h: ForgeHealth | undefined): void {
		if (!liveCtx || firstOutputAt !== undefined) return;
		const slots = h?.batch?.slots;
		const nowMs = performance.now();
		const waitStr =
			requestStartedAt !== undefined ? `   TTFT: ${seconds(nowMs - requestStartedAt).toFixed(0)}s` : "";
		if (!Array.isArray(slots)) return;
		const pfSlots = slots.filter((s) => s && s.state === "prefilling");
		if (pfSlots.length === 0) {
			pfSlotPos = {};
			pfCumTokens = 0;
			pfSamples = [];
			const dec = h?.batch?.decoding_slots ?? 0;
			if (dec > 0 && waitStr) {
				setStatus(liveCtx, `waiting (C=${dec} decoding)${waitStr}`);
			}
			return;
		}
		let dtok = 0;
		const nextPos: Record<number, number> = {};
		for (const s of pfSlots) {
			const p = Math.max(isFiniteNumber(s.prefill_pos) ? s.prefill_pos : 0, isFiniteNumber(s.pos) ? s.pos : 0);
			nextPos[s.id] = p;
			if (s.id in pfSlotPos && p > pfSlotPos[s.id]) dtok += p - pfSlotPos[s.id];
		}
		pfSlotPos = nextPos;
		pfCumTokens += dtok;
		if (pfSamples.length === 0) pfSamples = [{ t: nowMs, tokens: 0 }];
		else pushRateSample(pfSamples, { t: nowMs, tokens: pfCumTokens }, Math.max(display.windowSeconds, 10) * 1000);
		let pfTps: number | undefined;
		if (pfSamples.length >= 2) {
			const spanMs = nowMs - pfSamples[0].t;
			if (spanMs >= 1000 && pfCumTokens > pfSamples[0].tokens) {
				pfTps = (pfCumTokens - pfSamples[0].tokens) / (spanMs / 1000);
			}
		}
		const slotProg = (s: (typeof pfSlots)[number]) =>
			Math.max(isFiniteNumber(s.prefill_pos) ? s.prefill_pos : 0, isFiniteNumber(s.pos) ? s.pos : 0);
		const active = pfSlots.find((s) => slotProg(s) > 0) ?? pfSlots[0];
		const curPos = slotProg(active);
		const tot = isFiniteNumber(active.prompt_len) && active.prompt_len > 0 ? active.prompt_len : undefined;
		let prog = formatTokens(curPos);
		if (tot !== undefined) {
			const pct = Math.min(100, Math.round((curPos / tot) * 100));
			prog = `${formatTokens(curPos)}/${formatTokens(tot)} (${pct}%)`;
		}
		const ratePart = pfTps !== undefined && pfTps > 0 ? ` @ ${formatTokens(Math.round(pfTps))} t/s` : "";
		const extraPart = pfSlots.length > 1 ? ` (+${pfSlots.length - 1} pf)` : "";
		setStatus(liveCtx, `prefilling ${prog}${ratePart}${extraPart}${waitStr}`);
	}

	async function pollHealth(): Promise<void> {
		if (healthBusy || !healthUrl) return;
		healthBusy = true;
		try {
			const h = await fetchHealth(healthUrl, config.metricsTimeoutMs);
			if (!healthTimer) return;
			serverPower = formatClusterPower(h?.power);
			if (firstOutputAt === undefined) {
				renderPrefillWait(h);
				return;
			}
			const live = h?.decode_live;
			if (!live || live.active !== true) return;
			const tokens = live.tokens;
			const secs = live.seconds;
			if (!isFiniteNumber(tokens) || !isFiniteNumber(secs) || tokens <= 0 || secs <= 0) return;

			recordAggHealth(h, performance.now());

			if (tokens < serverTokens || secs < serverSeconds) serverSamples = []; // a new decode began
			serverTokens = tokens;
			serverSeconds = secs;
			estAtPoll = estimateTokens(modelKey);
			if (!livePrefill) {
				// decode_live is active, so the prefill stats are this request's
				const p = h?.prefill;
				if (p && isFiniteNumber(p.tokens) && p.tokens > 0 && isFiniteNumber(p.seconds) && p.seconds > 0) {
					livePrefill = `${formatTokens(p.tokens)} @ ${formatTokens(Math.round(p.tokens / p.seconds))} t/s`;
				}
			}
			if (serverSamples.length === 0) serverSamples = [{ t: 0, tokens: 0 }];
			pushRateSample(serverSamples, { t: secs * 1000, tokens }, display.windowSeconds * 1000);
			if (liveCtx) renderServerLive(liveCtx);
		} finally {
			healthBusy = false;
		}
	}

	// 7 Dec: the server of the currently selected model, for both the live C= readout and /tps watch.
	// healthUrls[provider] is an explicit override (e.g. an IP where the .local name resolves slowly);
	// otherwise the model's own baseUrl (.../v1 -> .../health). No fallback to another provider's server.
	function healthUrlFor(model: unknown, provider?: string): string | undefined {
		const m = model as { provider?: string; baseUrl?: string } | undefined;
		const prov = provider || m?.provider || currentProvider;
		if (prov && config.healthUrls[prov]) return config.healthUrls[prov];
		if (m && (!prov || m.provider === prov) && typeof m.baseUrl === "string" && /^https?:\/\//i.test(m.baseUrl)) {
			return `${m.baseUrl.replace(/\/+$/, "").replace(/\/v1$/i, "")}/health`;
		}
		return undefined;
	}

	function startHealth(ctx: ExtensionContext, provider: string): void {
		stopHealth();
		healthUrl = healthUrlFor(ctx.model, provider);
		serverTokens = 0;
		serverSeconds = 0;
		serverSamples = [];
		serverBatchSize = 0;
		serverAggTps = undefined;
		aggSlotPos = {};
		aggCumTokens = 0;
		aggSamples = [];
		pfSlotPos = {};
		pfCumTokens = 0;
		pfSamples = [];
		peakBatchSize = 0;
		lastAggTps = undefined;
		serverPower = "";
		estAtPoll = 0;
		livePrefill = undefined;
		liveCtx = ctx;
		if (!healthUrl) return;
		healthTimer = setInterval(() => void pollHealth(), config.healthPollMs);
	}

	function resetCounters(): void {
		ttftEstimated = false;
		firstOutputAt = undefined;
		lastOutputAt = undefined;
		ttftSeconds = undefined;
		streamedThinkingChars = 0;
		streamedOtherChars = 0;
		firstChunkTokens = 0;
		lastExactOutput = 0;
		sawExactStream = false;
		lastDisplayAt = 0;
		rateSamples = [];
	}

	function resetTurn(): void {
		clearIdleTimer();
		stopHealth();
		resetCounters();
		prefillBefore = undefined;
		requestStartedAt = undefined;
		requestHookSeen = false;
	}

	function ttftPart(): string | undefined {
		if (ttftSeconds === undefined) return undefined;
		return `${ttftEstimated ? "~" : ""}TTFT: ${ttftSeconds.toFixed(2)}s`;
	}

	function warmingStatus(): string {
		const ttft = ttftPart();
		return ttft ? `${ttft}   warming up…` : "TTFT: waiting";
	}

	// standalone server monitor state (/tps watch)
	let watchTimer: ReturnType<typeof setInterval> | undefined;
	let watchBusy = false;
	let watchUrl: string | undefined;
	let watchCtx: ExtensionContext | undefined;
	let watchSlotPos: Record<number, number> = {};
	let watchCumTokens = 0;
	let watchSamples: RateSample[] = [];
	let watchPfPos: Record<number, number> = {};
	let watchPfCum = 0;
	let watchPfSamples: RateSample[] = [];

	function resetWatchCounters(): void {
		watchSlotPos = {};
		watchCumTokens = 0;
		watchSamples = [];
	}

	function resetWatchPf(): void {
		watchPfPos = {};
		watchPfCum = 0;
		watchPfSamples = [];
	}

	function stopWatch(ctx?: ExtensionContext): void {
		if (watchTimer !== undefined) {
			clearInterval(watchTimer);
			watchTimer = undefined;
		}
		resetWatchCounters();
		resetWatchPf();
		const target = ctx ?? watchCtx;
		watchCtx = undefined;
		watchUrl = undefined;
		if (target) setWatchStatus(target, undefined);
	}

	function resolveWatchUrl(ctx: ExtensionContext): string | undefined {
		return healthUrlFor(ctx.model);
	}

	async function pollWatch(): Promise<void> {
		if (watchBusy || !watchUrl || !watchCtx) return;
		watchBusy = true;
		try {
			const h = await fetchHealth(watchUrl, config.metricsTimeoutMs);
			if (!watchTimer || !watchCtx) return;
			if (!h) {
				resetWatchCounters();
				resetWatchPf();
				setWatchStatus(watchCtx, `server offline @${watchUrl}`);
				return;
			}
			const b = h.batch;
			const live = h.decode_live;
			const slots = b?.slots;
			const maxB = isFiniteNumber(b?.max_batch)
				? Math.round(b!.max_batch!)
				: Array.isArray(slots) && slots.length > 0
					? slots.length
					: 1;
			const decoding = isFiniteNumber(b?.decoding_slots)
				? Math.round(b!.decoding_slots!)
				: live?.active === true
					? isFiniteNumber(live.batch_size)
						? Math.round(live.batch_size)
						: 1
					: 0;
			const prefilling = isFiniteNumber(b?.prefilling_slots) ? Math.round(b!.prefilling_slots!) : 0;
			const queued = isFiniteNumber(b?.queued) ? Math.round(b!.queued!) : 0;
			const kvPart =
				isFiniteNumber(b?.kv_pool_used) && isFiniteNumber(b?.kv_pool_cap)
					? ` | KV ${formatTokens(b!.kv_pool_used!)}/${formatTokens(b!.kv_pool_cap!)}`
					: "";
			const pwrStr = formatClusterPower(h.power);
			const pwrPart = pwrStr ? ` | ${pwrStr}` : "";
			const qPart = queued > 0 ? `, +${queued}q` : "";

			const nowMs = performance.now();
			let watchPfTps: number | undefined;
			const pfSlots = Array.isArray(slots) ? slots.filter((s) => s && s.state === "prefilling") : [];
			if (pfSlots.length > 0) {
				let dpf = 0;
				const nextPf: Record<number, number> = {};
				for (const s of pfSlots) {
					const p = Math.max(isFiniteNumber(s.prefill_pos) ? s.prefill_pos : 0, isFiniteNumber(s.pos) ? s.pos : 0);
					nextPf[s.id] = p;
					if (s.id in watchPfPos && p > watchPfPos[s.id]) dpf += p - watchPfPos[s.id];
				}
				watchPfPos = nextPf;
				watchPfCum += dpf;
				if (watchPfSamples.length === 0) watchPfSamples = [{ t: nowMs, tokens: 0 }];
				else pushRateSample(watchPfSamples, { t: nowMs, tokens: watchPfCum }, Math.max(display.windowSeconds, 10) * 1000);
				if (watchPfSamples.length >= 2) {
					const sp = nowMs - watchPfSamples[0].t;
					if (sp >= 1000 && watchPfCum > watchPfSamples[0].tokens) {
						watchPfTps = (watchPfCum - watchPfSamples[0].tokens) / (sp / 1000);
					}
				}
			} else {
				resetWatchPf();
			}

			const fmtSlot = (s: NonNullable<NonNullable<ForgeHealth["batch"]>["slots"]>[number]): string => {
				if (s.state === "prefilling") {
					const p = Math.max(isFiniteNumber(s.prefill_pos) ? s.prefill_pos : 0, isFiniteNumber(s.pos) ? s.pos : 0);
					if (isFiniteNumber(s.prompt_len) && s.prompt_len > 0) {
						const pct = Math.min(100, Math.round((p / s.prompt_len) * 100));
						return `${s.id}:${formatTokens(p)}/${formatTokens(s.prompt_len)}(${pct}%)P`;
					}
					return `${s.id}:${formatTokens(p)}P`;
				}
				return `${s.id}:${formatTokens(s.pos)}`;
			};

			if (decoding > 0) {
				if (Array.isArray(slots)) {
					let dtok = 0;
					const nextPos: Record<number, number> = {};
					for (const s of slots) {
						if (!s || !isFiniteNumber(s.pos)) continue;
						if (s.state === "decoding") {
							nextPos[s.id] = s.pos;
							if (s.id in watchSlotPos && s.pos > watchSlotPos[s.id]) {
								dtok += s.pos - watchSlotPos[s.id];
							}
						} else if (s.id in watchSlotPos && s.pos > watchSlotPos[s.id] && s.pos - watchSlotPos[s.id] < 500) {
							dtok += s.pos - watchSlotPos[s.id];
						}
					}
					watchSlotPos = nextPos;
					watchCumTokens += dtok;
					if (watchSamples.length === 0) watchSamples = [{ t: nowMs, tokens: 0 }];
					else pushRateSample(watchSamples, { t: nowMs, tokens: watchCumTokens }, display.windowSeconds * 1000);
				}

				let tps: number | undefined;
				if (isFiniteNumber(live?.agg_tokens_per_second) && live!.agg_tokens_per_second! > 0) {
					tps = live!.agg_tokens_per_second;
				} else if (watchSamples.length >= 2) {
					const anchor = watchSamples[0];
					const spanMs = nowMs - anchor.t;
					if (spanMs >= 500) {
						const r = Math.max(0, watchCumTokens - anchor.tokens) / (spanMs / 1000);
						if (r > 0) tps = r;
					}
				} else if (decoding === 1 && isFiniteNumber(live?.tokens_per_second) && live!.tokens_per_second! > 0) {
					tps = live!.tokens_per_second;
				}

				const slotList = Array.isArray(slots)
					? slots
							.filter((s) => s && (s.state === "decoding" || s.state === "prefilling"))
							.map(fmtSlot)
							.join(" ")
					: "";
				const slotPart = slotList ? ` [${slotList}]` : "";
				const pfRate = watchPfTps !== undefined && watchPfTps > 0 ? `@${formatTokens(Math.round(watchPfTps))}` : "";
				const pfPart = prefilling > 0 ? `, +${prefilling}pf${pfRate}` : "";
				const rateStr = tps !== undefined ? `agg ${tps.toFixed(1)} tok/s` : "agg …";
				let host = "";
				try {
					host = ` @${new URL(watchUrl!).host}`;
				} catch {
					/* keep empty */
				}
				setWatchStatus(watchCtx, `${rateStr} (C=${decoding}/${maxB}${pfPart}${qPart})${kvPart}${pwrPart}${slotPart}${host}`);
			} else if (prefilling > 0) {
				resetWatchCounters();
				const slotList = pfSlots.map(fmtSlot).join(" ");
				const slotPart = slotList ? ` [${slotList}]` : "";
				const pfRate = watchPfTps !== undefined && watchPfTps > 0 ? ` @ ${formatTokens(Math.round(watchPfTps))} t/s` : "";
				setWatchStatus(watchCtx, `prefilling${pfRate} (${prefilling}/${maxB}${qPart})${kvPart}${pwrPart}${slotPart}`);
			} else {
				resetWatchCounters();
				setWatchStatus(watchCtx, `idle (0/${maxB}${qPart})${kvPart}${pwrPart}`);
			}
		} finally {
			watchBusy = false;
		}
	}

	// 7 Dec: watch follows the selected model unless started with an explicit URL.
	let watchFollowsModel = true;
	let watchPollMs = 1000;

	function startWatch(ctx: ExtensionContext, url: string, intervalMs: number): void {
		stopWatch(ctx);
		watchUrl = url;
		watchCtx = ctx;
		watchPollMs = intervalMs;
		setWatchStatus(ctx, "connecting…");
		watchTimer = setInterval(() => void pollWatch(), intervalMs);
		void pollWatch();
	}

	// ---- /tps command -----------------------------------------------------
	pi.registerCommand("tps", {
		description:
			"Live TPS display: /tps (toggle window/avg), /tps window [secs], /tps avg, /tps both [secs], /tps watch [on|off|secs], /tps status",
		getArgumentCompletions: (prefix: string) => {
			const items = ["watch", "watch off", "monitor", "window", "avg", "both", "status", "window 5", "window 10"];
			return items
				.filter((v) => v.startsWith(prefix.trim().toLowerCase()))
				.map((v) => ({ value: v, label: v }));
		},
		handler: async (args, ctx) => {
			const parts = args.trim().split(/\s+/).filter((p) => p.length > 0);
			const first = parts[0]?.toLowerCase();
			if (first === "watch" || first === "monitor") {
				const sub = parts[1]?.toLowerCase();
				if (sub === "off" || sub === "stop" || (!sub && watchTimer !== undefined)) {
					stopWatch(ctx);
					ctx.ui.notify("Server aggregate monitor stopped", "info");
					return;
				}
				let url = resolveWatchUrl(ctx);
				let pollMs = config.healthPollMs;
				let explicitUrl = false;
				if (sub && /^https?:\/\//i.test(parts[1])) {
					url = parts[1];
					explicitUrl = true;
				} else if (sub && sub !== "on" && sub !== "start") {
					const s = parseWindowSeconds(sub);
					if (s === undefined) {
						ctx.ui.notify("Usage: /tps watch [on|off|secs|url]", "warning");
						return;
					}
					pollMs = Math.max(250, Math.round(s * 1000));
				}
				if (!url) {
					ctx.ui.notify("The selected model has no server URL to watch (pass one: /tps watch http://127.0.0.1:8765/health)", "warning");
					return;
				}
				startWatch(ctx, url, pollMs);
				watchFollowsModel = !explicitUrl;
				ctx.ui.notify(`Server aggregate monitor started (${url}, every ${(pollMs / 1000).toFixed(1)}s) — run /tps watch off to stop`, "info");
				return;
			}
			if (first === "status" || first === "show") {
				const envNote =
					process.env.PI_TPS_MODE || process.env.PI_TPS_WINDOW_S ? " (env override set)" : "";
				const watchNote = watchTimer !== undefined ? ` | watch: ON (${watchUrl})` : "";
				ctx.ui.notify(`TPS live display: ${displayLabel()}${envNote}${watchNote}`, "info");
				return;
			}
			let mode: TpsMode | undefined;
			let secs: number | undefined;
			if (!first) {
				mode = display.mode === "avg" ? "window" : "avg";
			} else if (first === "toggle") {
				mode = display.mode === "avg" ? "window" : "avg";
			} else {
				mode = parseMode(first);
				secs = parseWindowSeconds(first);
				if (mode) secs = parts[1] !== undefined ? parseWindowSeconds(parts[1]) : undefined;
				else if (secs !== undefined) mode = display.mode === "avg" ? "window" : display.mode;
				if (!mode || (parts[1] !== undefined && secs === undefined)) {
					ctx.ui.notify(
						"Usage: /tps | /tps window [1-60] | /tps avg | /tps both [1-60] | /tps watch [on|off|secs] | /tps status",
						"warning",
					);
					return;
				}
			}
			display.mode = mode;
			if (secs !== undefined) display.windowSeconds = secs;
			persistState({ ...display });
			ctx.ui.notify(`TPS live display: ${displayLabel()} (saved)`, "info");
		},
	});

	// ---- events -----------------------------------------------------------
	pi.on("session_start", async (_event, ctx) => {
		resetTurn();
		setStatus(ctx, "TTFT: waiting");
	});

	pi.on("model_select", async (event, ctx) => {
		resetTurn();
		setStatus(ctx, undefined);
		// A running /tps watch moves to the newly selected model's server (unless it was given an explicit URL).
		if (watchTimer !== undefined && watchFollowsModel) {
			const model = (event as { model?: unknown }).model ?? ctx.model;
			const url = healthUrlFor(model, (model as { provider?: string } | undefined)?.provider);
			if (url && url !== watchUrl) {
				startWatch(ctx, url, watchPollMs);
				ctx.ui.notify(`Server monitor now watching ${url}`, "info");
			} else if (!url) {
				stopWatch(ctx);
				ctx.ui.notify("Server monitor stopped: the selected model has no server URL", "info");
			}
		}
	});

	pi.on("session_shutdown", async (_event, ctx) => {
		clearIdleTimer();
		stopHealth();
		stopWatch(ctx);
		persistState();
		// Drop the status so it does not linger after the session ends.
		setStatus(ctx, undefined);
	});

	// Whole-request wall clock: one agent run per user prompt, including every
	// tool-calling turn and auto-retry, until Pi settles. Displayed once, at
	// agent_settled — never at intermediate turns.
	pi.on("agent_start", async (_event, ctx) => {
		// Keep the earliest start so auto-retries stay inside one settle window.
		if (agentStartedAt === undefined) agentStartedAt = performance.now();
		lastStatusText = "";
		setStatus(ctx, undefined);
	});

	pi.on("agent_settled", async (_event, ctx) => {
		if (agentStartedAt === undefined) return;
		const elapsed = performance.now() - agentStartedAt;
		agentStartedAt = undefined;
		if (!config.showElapsed) return;
		const base = lastStatusText;
		setStatus(
			ctx,
			base ? `${base}   took ${formatDuration(elapsed)}` : `took ${formatDuration(elapsed)}`,
		);
		scheduleIdleClear(ctx);
	});

	// Clear the footer while the agent is idle between turns/tool calls instead
	// of leaving a stale status frozen on screen. lastStatusText is intentionally
	// kept so agent_settled can rebuild the complete final line (with 'took X').
	pi.on("turn_end", async (_event, ctx) => {
		if (!config.clearOnTurnEnd) return;
		// Only clear while an agent run is still active. A late turn_end after
		// agent_settled must not wipe the final line.
		if (agentStartedAt === undefined) return;
		clearIdleTimer();
		// setStatus() rewrites lastStatusText, so preserve it across the clear.
		const preserved = lastStatusText;
		setStatus(ctx, undefined);
		lastStatusText = preserved;
	});

	// Fired right before the provider request is sent. When a metrics URL is
	// configured for this provider, snapshot prefill counters BEFORE the request
	// so we can diff them against a post-request sample.
	pi.on("before_provider_request", async (_event, ctx) => {
		const provider = ctx.model?.provider ?? currentProvider;
		const url = provider ? config.metricsUrls[provider] : undefined;
		if (url) {
			prefillBefore = fetchPrefillMetrics(url, config.metricsTimeoutMs);
			await prefillBefore;
		} else {
			prefillBefore = undefined;
		}
		requestStartedAt = performance.now();
		requestHookSeen = true;
	});

	pi.on("message_start", async (event, ctx) => {
		if (event.message.role !== "assistant") return;
		// Timestamps from the just-fired before_provider_request are retained;
		// only per-output counters are reset here.
		resetCounters();
		currentProvider = event.message.provider;
		modelKey = `${event.message.provider}/${event.message.model}`;
		if (requestStartedAt === undefined) {
			// Fallback for a provider that does not emit the request hook.
			requestStartedAt = performance.now();
			requestHookSeen = false;
		}
		startHealth(ctx, currentProvider);
		setStatus(ctx, "TTFT: waiting");
	});

	pi.on("message_update", async (event, ctx) => {
		if (event.message.role !== "assistant") return;
		const info = deltaInfo(event.assistantMessageEvent);
		if (!info) return;

		const now = performance.now();
		const exact = exactOutputTokens(event.assistantMessageEvent);

		if (firstOutputAt === undefined) {
			firstOutputAt = now;
			ttftSeconds = seconds(now - (requestStartedAt ?? now));
			ttftEstimated = !requestHookSeen || requestStartedAt === undefined;
			firstChunkTokens =
				exact > 0 ? exact : Math.max(1, info.chars / ratioFor(modelKey, info.kind));
			rateSamples = [{ t: now, tokens: firstChunkTokens }];
			lastDisplayAt = now;
			setStatus(ctx, warmingStatus());
			if (healthTimer) void pollHealth();
		}

		lastOutputAt = now;
		if (info.kind === "thinking") streamedThinkingChars += info.chars;
		else streamedOtherChars += info.chars;

		if (exact > lastExactOutput) {
			const deltaTokens = exact - lastExactOutput;
			lastExactOutput = exact;
			if (deltaTokens > 0) {
				calibrate(modelKey, info.kind, info.chars, deltaTokens);
				sawExactStream = true;
			}
		}

		// Record a (time, cumulative tokens) sample on every chunk (not just on
		// display ticks) so the sliding window anchor is precise.
		const sampleTokens = lastExactOutput > 0 ? lastExactOutput : estimateTokens(modelKey);
		if (rateSamples.length > 0 && now > rateSamples[0].t) {
			pushRateSample(rateSamples, { t: now, tokens: sampleTokens }, display.windowSeconds * 1000);
		}

		if (now - lastDisplayAt < config.updateIntervalMs) return;
		lastDisplayAt = now;
		if (serverTokens > 0) {
			renderServerLive(ctx); // server-exact (refreshes TTFT); the poller updates the rate
			return;
		}

		const decodeSeconds = seconds(now - firstOutputAt);
		if (decodeSeconds * 1000 < config.minLiveWindowMs) {
			setStatus(ctx, warmingStatus());
			return;
		}

		const exactLive = lastExactOutput > 0;
		// Fencepost consistency with message_end: the live window starts at the
		// arrival of the first chunk, so the first chunk's tokens must be excluded
		// from the numerator (otherwise the initial rate is inflated, badly so when
		// a gateway batches a large first chunk).
		const grossTokens = exactLive ? lastExactOutput : estimateTokens(modelKey);
		const liveTokens = Math.max(0, grossTokens - firstChunkTokens);
		if (liveTokens <= 0) {
			setStatus(ctx, warmingStatus());
			return;
		}
		const approx = exactLive ? "" : "~";
		const ttft = ttftPart();
		const avgText = rate(liveTokens, decodeSeconds);
		const win = windowRate(rateSamples, now, grossTokens);
		const winText = win ? win.rate.toFixed(1) : avgText; // <1 s of data: same as avg
		const winLabel = `(${display.windowSeconds}s)`;
		let rateText: string;
		if (display.mode === "avg") rateText = `${avgText} tok/s avg`;
		else if (display.mode === "both") rateText = `${winText} tok/s ${winLabel} | ${avgText} avg`;
		else rateText = `${winText} tok/s ${winLabel}`;
		const tokenText = `${approx}${formatTokens(Math.round(liveTokens))} tok`;
		setStatus(ctx, ttft ? `${rateText} ${ttft}   ${tokenText}` : `${rateText}   ${tokenText}`);
	});

	pi.on("message_end", async (event, ctx) => {
		if (event.message.role !== "assistant") return;

		const stopReason = event.message.stopReason;
		if (stopReason === "aborted" || stopReason === "error") {
			setStatus(ctx, stopReason === "aborted" ? "aborted" : "error");
			resetTurn();
			return;
		}

		const finalHealthUrl = healthTimer !== undefined ? healthUrl : undefined;
		stopHealth();
		const usage = event.message.usage;
		const rawOutput = isFiniteNumber(usage?.output) ? usage.output : undefined;
		const outputTokens = positiveNumber(rawOutput);
		const rawInput = isFiniteNumber(usage?.input) ? usage.input : 0;
		const rawCacheWrite = isFiniteNumber(usage?.cacheWrite) ? usage.cacheWrite : 0;

		// Learn ratios from the completed message unless the provider already
		// gave us exact mid-stream samples (which were calibrated incrementally).
		if (!sawExactStream && outputTokens !== undefined) {
			calibrateFromUsage(modelKey, outputTokens, usage?.reasoning);
		}
		// Never attribute more first-chunk tokens than were produced.
		if (outputTokens !== undefined) {
			firstChunkTokens = Math.min(firstChunkTokens, outputTokens);
		}
		persistState();

		// Server-side prefill TPS (vLLM): diff local_compute tokens and TTFT
		// counters sampled before and after this request. Prefix caching makes
		// usage.input (the full prompt) useless for this, so the server counters
		// are the only honest per-request prefill rate available.
		let prefillTps: number | undefined;
		if (prefillBefore) {
			const url = config.metricsUrls[currentProvider];
			const before = await prefillBefore;
			prefillBefore = undefined;
			if (before && url) {
				const after = await fetchPrefillMetrics(url, config.metricsTimeoutMs);
				if (after) {
					const prefilledTokens = after.localCompute - before.localCompute;
					const prefillSeconds = after.ttftSum - before.ttftSum;
					if (prefilledTokens > 0 && prefillSeconds > 0) {
						prefillTps = prefilledTokens / prefillSeconds;
					}
				}
			}
		}
		const prefillPart =
			prefillTps !== undefined ? `   ${formatTokens(Math.round(prefillTps))} t/s` : "";

		// Generation throughput (arhen): output / (request sent -> message_end).
		// Spans queue + prefill + TTFT + generation, but excludes tool execution
		// (unlike 'took X', which is agent_start -> agent_settled).
		let generationPart = "";
		if (
			config.showGenerationTps &&
			outputTokens !== undefined &&
			requestStartedAt !== undefined
		) {
			const genSeconds = seconds(performance.now() - requestStartedAt);
			if (genSeconds > 0) {
				generationPart = `   gen: ${rate(outputTokens, genSeconds)} tok/s`;
			}
		}

		const decodeSeconds =
			firstOutputAt !== undefined && lastOutputAt !== undefined
				? seconds(lastOutputAt - firstOutputAt)
				: undefined;

		const ttft = ttftPart();
		// Prompt token count is factual; a tokens/TTFT rate is NOT server prefill
		// throughput (TTFT includes network, queue, scheduling, first-token decode),
		// so we deliberately show the raw count instead of a misleading ratio.
		const promptTokens = rawInput + rawCacheWrite;
		const promptPart = promptTokens > 0 ? `   Prompt: ${formatTokens(promptTokens)} tok` : "";

		const decodeTokens =
			outputTokens !== undefined ? Math.max(0, outputTokens - firstChunkTokens) : undefined;

		let rateText: string | undefined;
		let tokenText: string;
		let rateUnavailable = false;

		if (rawOutput === 0) {
			tokenText = "0 tok";
		} else if (
			decodeTokens !== undefined &&
			decodeTokens > 0 &&
			decodeSeconds !== undefined &&
			decodeSeconds > 0
		) {
			rateText = `${rate(decodeTokens, decodeSeconds)} tok/s`;
			tokenText = `${formatTokens(outputTokens!)} tok`;
		} else if (outputTokens !== undefined) {
			tokenText = `${formatTokens(outputTokens)} tok`;
			rateUnavailable = true;
		} else if (
			streamedThinkingChars + streamedOtherChars > 0 &&
			decodeSeconds !== undefined &&
			decodeSeconds > 0
		) {
			// Same fencepost rule as the exact path: the final rate numerator must
			// exclude the first chunk, while the token count still reports the total.
			const estimatedTotal = estimateTokens(modelKey);
			const estimatedDecode = Math.max(0, estimatedTotal - firstChunkTokens);
			tokenText = `~${formatTokens(Math.round(estimatedTotal))} tok`;
			if (estimatedDecode > 0) {
				rateText = `${rate(estimatedDecode, decodeSeconds)} tok/s`;
			}
		} else {
			tokenText = "no output tokens";
		}

		// Server-exact final stats (healthUrls): replace the client-side rate when the
		// server's decode count is this message's usage.output.
		if (finalHealthUrl && outputTokens !== undefined) {
			const finalHealth = await fetchHealth(finalHealthUrl, config.metricsTimeoutMs);
			if (firstOutputAt !== undefined && finalHealth) recordAggHealth(finalHealth, performance.now());
			const sf = serverFinal(finalHealth, outputTokens);
			if (sf) {
				rateText = `${sf.rate.toFixed(1)} tok/s`;
				tokenText = `${formatTokens(outputTokens)} tok`;
				rateUnavailable = false;
				if (sf.perCall !== undefined) tokenText += ` (${sf.perCall.toFixed(2)}/verify)`;
				if (sf.prefillRate !== undefined && !prefillPart) {
					tokenText += `   prefill ${formatTokens(sf.prefillTokens!)} @ ${formatTokens(Math.round(sf.prefillRate))} t/s`;
				}
			}
		}

		if (rateText && peakBatchSize > 1 && lastAggTps !== undefined && lastAggTps > 0) {
			rateText = `${rateText} | agg ${lastAggTps.toFixed(1)} tok/s (C=${peakBatchSize})`;
		}

		let statusText: string;
		if (rateText) {
			statusText = ttft ? `${rateText} ${ttft}   ${tokenText}` : `${rateText}   ${tokenText}`;
		} else {
			statusText = `${ttft ? `${ttft}   ` : ""}${tokenText}`;
			if (rateUnavailable) statusText += "   rate unavailable";
		}
		if (prefillPart) statusText += prefillPart;
		if (generationPart) statusText += generationPart;
		statusText += promptPart;

		setStatus(ctx, statusText);
		scheduleIdleClear(ctx);
		requestStartedAt = undefined;
		requestHookSeen = false;
	});
}
