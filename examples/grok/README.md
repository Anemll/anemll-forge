# Grok CLI (`@xai-official/grok`) with Two-Mac TP2 Continuous Batching (`C=1..4`)

Run up to 4 parallel coding agents (1 parent + 3 subagents) inside `grok` CLI against the ANEMLL Forge Two-Mac TP2 server (`start_tp2_batch.sh`).

## Setup

1. Append [`config.tp2.toml`](config.tp2.toml) to `~/.grok/config.toml` (use `http://m6.local:8765/v1` from another Mac on the LAN).
2. Install the launcher:

```sh
mkdir -p ~/.local/bin
cp examples/grok/bin/grok-tp2 ~/.local/bin/grok-tp2
chmod +x ~/.local/bin/grok-tp2
```

3. Launch:

```sh
grok-tp2                          # interactive TUI with native parallel subagents
grok-tp2 --always-approve -p "..." # headless run
```

## Notes

- `grok-tp2` passes `--no-memory --disable-web-search` and strips media/scheduler tools (`image_*`, `*_to_video`, `scheduler_*`, `monitor`) so prompt/KV overhead stays compact and background memory jobs do not contend for warm KV slots.
- **Proactive multi-agent by default:** `grok-tp2` appends a `--rules` instruction telling the model to proactively fan out into 2–3 parallel `spawn_subagent` calls (capped at 3 concurrent children = 4 TP2 slots) for multi-file exploration, independent edits, or parallel test/review work, while handling trivial 1-file lookups directly. Disable with `GROK_TP2_AUTO_SUBAGENTS=0 grok-tp2`, or override the prompt via `GROK_TP2_RULES="..."`.
- Parallel subagents of the same role share the `~4.4K`-token system prompt + tool schema and clone locally on both GPUs in `3–8 ms`.
- Keep parallel child subagents to `<= 3` (`1 parent + 3 children = 4` TP2 slots) for zero queueing.
