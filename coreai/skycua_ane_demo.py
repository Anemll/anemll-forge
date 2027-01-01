#!/usr/bin/env python3
"""Interactive Visual Web Demo for SkyCUA-27B on Apple M6 ANE (3-bit VQ + INT8 ANE Vision).

Matches the SkyCUA GitHub demo suite live in your browser:
  1. Click Grid (16x16 reflex game with animated cursor, click ripple, CPM & reaction time)
  2. Whac-A-Mole (3x3 arcade game with score, hits, combo & burst effects)
  3. Desktop / Web / Mobile & Live Mac Screen Playground (with 384-head ActionAttention heatmap)

Usage:
  cd ~/SourceRelease/GITHUB/ML_playground/SkyCUA
  MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 .venv/bin/python \
      ../anemll-forge-skycua/coreai/skycua_ane_demo.py --open
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import webbrowser

os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")

from PIL import Image

COREAI_DIR = Path(__file__).resolve().parent
SKYCUA_ROOT = Path("/Users/anemll/SourceRelease/GITHUB/ML_playground/SkyCUA")
for p in (str(COREAI_DIR), str(SKYCUA_ROOT), str(SKYCUA_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from examples.decide import request as make_request
from skycua_ane_eval import SCRATCH, SkyCUAANEEngine

PRESETS = [
    {
        "id": "desktop_format",
        "label": "Desktop · LibreOffice Writer",
        "file": str(SCRATCH / "writer_clean.png"),
        "domain": "desktop",
        "goal": "Open the Format menu",
    },
    {
        "id": "browser_search",
        "label": "Web · Gmail Search Click",
        "file": str(SCRATCH / "web_gmail.png"),
        "domain": "browser",
        "goal": "Click the search box",
    },
    {
        "id": "browser_type",
        "label": "Web · Gmail Causal Text Writer",
        "file": str(SCRATCH / "web_gmail.png"),
        "domain": "browser",
        "goal": "The Search mail input box is already focused. Type 'invoice' and press Enter.",
    },
    {
        "id": "mobile_random",
        "label": "Mobile · Wikipedia Random Article",
        "file": str(SCRATCH / "mob_wikipedia.png"),
        "domain": "mobile",
        "goal": "Tap Random Article",
    },
]

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SkyCUA-27B · __MODE_TAG__ (3-bit VQ + ANE Vision)</title>
<style>
  :root {
    --bg: #070b14;
    --panel: #0e1525;
    --border: #1e2a42;
    --sky: #38bdf8;
    --sky-strong: #0ea5e9;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --text: #f1f5f9;
    --muted: #94a3b8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", system-ui, sans-serif;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 24px;
    border-bottom: 1px solid var(--border);
    background: rgba(14, 21, 37, 0.9);
    backdrop-filter: blur(10px);
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .brand h1 {
    margin: 0;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--sky);
  }
  .pill {
    font-size: 12px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(14, 165, 233, 0.16);
    border: 1px solid rgba(56, 189, 248, 0.4);
    color: var(--sky);
  }
  .pill.green {
    background: rgba(52, 211, 153, 0.14);
    border-color: rgba(52, 211, 153, 0.4);
    color: var(--green);
  }
  nav {
    display: flex;
    gap: 8px;
  }
  .tab-btn {
    border: 1px solid var(--border);
    background: #0b1120;
    color: var(--muted);
    padding: 8px 16px;
    border-radius: 10px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    transition: all 0.15s;
  }
  .tab-btn:hover { color: var(--text); border-color: #334155; }
  .tab-btn.active {
    background: linear-gradient(135deg, #0284c7, #0ea5e9);
    color: white;
    border-color: transparent;
    box-shadow: 0 4px 18px rgba(14, 165, 233, 0.35);
  }
  main {
    flex: 1;
    max-width: 1280px;
    width: 100%;
    margin: 0 auto;
    padding: 20px 24px 36px;
  }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px;
  }
  .toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 16px;
  }
  .controls {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  button.primary {
    background: linear-gradient(135deg, #0284c7, #38bdf8);
    color: #04111d;
    border: none;
    border-radius: 10px;
    padding: 9px 18px;
    font-size: 13px;
    font-weight: 700;
    cursor: pointer;
    transition: transform 0.1s, opacity 0.15s;
  }
  button.primary:disabled { opacity: 0.45; cursor: not-allowed; }
  button.primary:active:not(:disabled) { transform: scale(0.98); }
  button.secondary {
    background: #141e33;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 14px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }
  button.secondary:hover { border-color: #38bdf8; }
  button.danger {
    background: rgba(248, 113, 113, 0.16);
    color: var(--red);
    border: 1px solid rgba(248, 113, 113, 0.4);
    border-radius: 10px;
    padding: 8px 14px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }
  label.toggle {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    color: var(--muted);
    cursor: pointer;
    user-select: none;
  }
  select, input[type="text"] {
    background: #080d19;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 12px;
    font-size: 13px;
    outline: none;
  }
  select:focus, input[type="text"]:focus { border-color: var(--sky); }

  /* Click Grid Layout */
  .stage-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 16px;
  }
  .canvas-frame {
    position: relative;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #233252;
    box-shadow: 0 18px 50px rgba(0, 0, 0, 0.55);
    background: #04070e;
  }
  canvas { display: block; }
  .hud-strip {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 32px;
    flex-wrap: wrap;
    padding: 12px 24px;
    background: #090f1d;
    border: 1px solid var(--border);
    border-radius: 14px;
    width: 100%;
    max-width: 760px;
  }
  .stat { text-align: center; min-width: 96px; }
  .stat .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
  .stat .value { font-size: 26px; font-weight: 800; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .stat .value.sky { color: var(--sky); }
  .stat .value.green { color: var(--green); }
  .stat .value.amber { color: var(--amber); }

  /* Playground */
  .pg-top {
    display: grid;
    grid-template-columns: 240px 125px 1fr auto auto;
    gap: 10px;
    margin-bottom: 14px;
    align-items: center;
  }
  @media (max-width: 920px) {
    .pg-top { grid-template-columns: 1fr 1fr; }
  }
  .pg-stage {
    position: relative;
    width: 100%;
    display: flex;
    justify-content: center;
    background: #050810;
    border-radius: 12px;
    border: 1px solid var(--border);
    padding: 10px;
    min-height: 420px;
  }
  .pg-stage canvas { max-width: 100%; height: auto; border-radius: 6px; }
  .sky-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 16px;
    background: #0b1324;
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 12px;
    font-variant-numeric: tabular-nums;
  }
  .sky-bar .left { display: flex; align-items: center; gap: 10px; font-weight: 700; color: var(--sky); }
  .sky-bar .right { font-size: 13px; color: var(--muted); }
  .log-bar {
    margin-top: 12px;
    padding: 12px 16px;
    background: #080d19;
    border: 1px solid var(--border);
    border-radius: 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12.5px;
    color: #cbd5e1;
    display: flex;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }
  .badge-status {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--green);
  }
  .dot {
    width: 8px; height: 8px; border-radius: 50%; background: var(--green);
    box-shadow: 0 0 8px var(--green);
  }
  .dot.busy { background: var(--amber); box-shadow: 0 0 8px var(--amber); animation: pulse 0.9s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>SkyCUA-27B</h1>
    <span class="pill">__MODE_TAG__ · 3-bit VQ</span>
    <span class="pill green">INT8 ANE Vision · Mode 2</span>
    <span id="pfxPill" class="pill">Prefix Cache · Ready</span>
  </div>
  <nav>
    <button class="tab-btn active" data-tab="clickgrid">Click Grid (16×16)</button>
    <button class="tab-btn" data-tab="whac">Whac-A-Mole</button>
    <button class="tab-btn" data-tab="playground">Desktop / Web / Mobile</button>
  </nav>
  <div class="badge-status"><span id="statusDot" class="dot"></span><span id="statusText">__MODE_SHORT__ Ready</span></div>
</header>

<main>
  <!-- TAB 1: CLICK GRID -->
  <section id="tab-clickgrid" class="tab-pane active">
    <div class="card">
      <div class="toolbar">
        <div class="controls">
          <button id="cgStart" class="primary">Run 10-Click Round on ANE</button>
          <button id="cgStep" class="secondary">Single ANE Step</button>
          <button id="cgStop" class="danger" disabled>Stop</button>
          <button id="cgReset" class="secondary">Reset</button>
        </div>
        <div class="controls">
          <label class="toggle"><input type="checkbox" id="cgHeat" checked /> ActionAttention Heatmap</label>
          <select id="cgSize">
            <option value="8">8×8 Grid</option>
            <option value="16" selected>16×16 Grid (Paper)</option>
          </select>
        </div>
      </div>
      <div class="stage-wrap">
        <div class="canvas-frame">
          <canvas id="cgCanvas" width="512" height="512"></canvas>
        </div>
        <div class="hud-strip">
          <div class="stat"><div class="label">Hits / Tries</div><div id="cgHits" class="value green">0 / 0</div></div>
          <div class="stat"><div class="label">Accuracy</div><div id="cgAcc" class="value sky">—</div></div>
          <div class="stat"><div class="label">Clicks / min</div><div id="cgCpm" class="value">0</div></div>
          <div class="stat"><div class="label">Avg Reaction</div><div id="cgReact" class="value amber">—</div></div>
          <div class="stat"><div class="label">Last ANE Split</div><div id="cgSplit" class="value" style="font-size:15px;padding-top:6px;">—</div></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: WHAC-A-MOLE -->
  <section id="tab-whac" class="tab-pane">
    <div class="card">
      <div class="toolbar">
        <div class="controls">
          <button id="wmStart" class="primary">Play 10 Moles on ANE</button>
          <button id="wmStep" class="secondary">Single ANE Whack</button>
          <button id="wmStop" class="danger" disabled>Stop</button>
          <button id="wmReset" class="secondary">Reset</button>
        </div>
        <div class="controls">
          <label class="toggle"><input type="checkbox" id="wmHeat" /> ActionAttention Heatmap</label>
        </div>
      </div>
      <div class="stage-wrap">
        <div class="canvas-frame">
          <canvas id="wmCanvas" width="768" height="480"></canvas>
        </div>
        <div class="hud-strip">
          <div class="stat"><div class="label">Score</div><div id="wmScore" class="value green">0</div></div>
          <div class="stat"><div class="label">Hits</div><div id="wmHits" class="value sky">0 / 0</div></div>
          <div class="stat"><div class="label">Combo</div><div id="wmCombo" class="value amber">0×</div></div>
          <div class="stat"><div class="label">Avg Step</div><div id="wmReact" class="value">—</div></div>
          <div class="stat"><div class="label">Last Split</div><div id="wmSplit" class="value" style="font-size:15px;padding-top:6px;">—</div></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: DESKTOP / WEB / MOBILE PLAYGROUND -->
  <section id="tab-playground" class="tab-pane">
    <div class="card">
      <div class="sky-bar">
        <div class="left">
          <span>SkyCUA</span>
          <span class="pill">Fast · M6 ANE</span>
          <span id="pgActionBadge" class="pill green" style="display:none;"></span>
        </div>
        <div class="right" id="pgTimingTop">Step 0 · Ready</div>
      </div>

      <div class="pg-top">
        <label style="display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);">Scene
          <select id="pgPreset"></select>
        </label>
        <label style="display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);">Action Domain
          <select id="pgDomain" title="Controls allowed action set (click/type/tap/swipe); does not change screenshot">
            <option value="desktop">desktop</option>
            <option value="browser">browser</option>
            <option value="mobile">mobile</option>
            <option value="grounding">grounding</option>
          </select>
        </label>
        <input id="pgGoal" type="text" placeholder="Enter instruction, e.g. Open the Format menu" />
        <button id="pgRun" class="primary">Run</button>
        <div class="controls">
          <button id="pgCapture" class="secondary" title="Capture live macOS screen">Capture Mac</button>
          <label class="secondary" style="cursor:pointer;">Upload PNG<input id="pgUpload" type="file" accept="image/*" hidden /></label>
          <label class="toggle"><input type="checkbox" id="pgHeat" checked /> Heatmap</label>
        </div>
      </div>

      <div class="pg-stage">
        <canvas id="pgCanvas" width="960" height="540"></canvas>
      </div>

      <div class="log-bar">
        <span id="pgActionText">Select a preset, upload an image, or click Capture Mac, then click Run on ANE.</span>
        <span id="pgMetrics">—</span>
      </div>
    </div>
  </section>
</main>

<script>
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
function setBusy(busy, msg) {
  statusDot.classList.toggle("busy", busy);
  statusText.textContent = msg || (busy ? "Running on M6 ANE..." : "ANE Ready");
}

// Tabs
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  });
});

// Shared inference API call
function canvasToInferUrl(srcCanvas, targetW, targetH) {
  const off = document.createElement("canvas");
  off.width = targetW;
  off.height = targetH;
  const octx = off.getContext("2d");
  octx.drawImage(srcCanvas, 0, 0, targetW, targetH);
  return off.toDataURL("image/png");
}

async function inferANE(dataUrl, goal, domain) {
  setBusy(true, "__MODE_SHORT__ + ANE Vision...");
  try {
    const r = await fetch("/api/act", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl, goal, domain }),
    });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || "Inference failed");
    const pfxPill = document.getElementById("pfxPill");
    if (pfxPill && j.prefix_len) {
      pfxPill.textContent = j.prefix_hit ? `Prefix HIT (${j.prefix_len}t)` : `Prefix COLD (${j.prefix_len}t)`;
      pfxPill.className = j.prefix_hit ? "pill green" : "pill";
    }
    setBusy(false, `Done in ${(j.total_ms / 1000).toFixed(2)}s`);
    return j;
  } catch (e) {
    setBusy(false, "Error");
    throw e;
  }
}

// Draw heatmap overlay
function drawHeatmap(ctx, heatmap, w, h, alpha = 0.48) {
  if (!heatmap || !heatmap.length) return;
  const gh = heatmap.length, gw = heatmap[0].length;
  const cw = w / gw, ch = h / gh;
  ctx.save();
  for (let r = 0; r < gh; r++) {
    for (let c = 0; c < gw; c++) {
      const v = heatmap[r][c];
      if (v < 0.08) continue;
      // SkyCUA cyan -> yellow -> red heat palette
      const hue = (1 - Math.min(1, v)) * 210;
      ctx.fillStyle = `hsla(${hue}, 95%, 56%, ${Math.min(0.85, v * alpha * 1.6)})`;
      ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
    }
  }
  ctx.restore();
}

// Draw SkyCUA-style cursor + click ripple
function drawCursorAndRipple(ctx, x, y, hitColor = "#38bdf8", ringProgress = 0.55) {
  ctx.save();
  // Ripple rings
  ctx.beginPath();
  ctx.arc(x, y, 10 + ringProgress * 22, 0, Math.PI * 2);
  ctx.strokeStyle = hitColor;
  ctx.lineWidth = 3;
  ctx.globalAlpha = 0.9 - ringProgress * 0.5;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(x, y, 6, 0, Math.PI * 2);
  ctx.fillStyle = hitColor;
  ctx.globalAlpha = 0.85;
  ctx.fill();

  // Sharp pointer arrow
  ctx.globalAlpha = 1;
  ctx.translate(x, y);
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(0, 22);
  ctx.lineTo(6, 17);
  ctx.lineTo(11, 26);
  ctx.lineTo(14.5, 24);
  ctx.lineTo(9.5, 15.5);
  ctx.lineTo(16.5, 15.5);
  ctx.closePath();
  ctx.fillStyle = "#0f172a";
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.restore();
}

/* ================= TAB 1: CLICK GRID ================= */
const cgCanvas = document.getElementById("cgCanvas");
const cgCtx = cgCanvas.getContext("2d");
let cgN = 16;
let cgTarget = { r: 4, c: 5 };
let cgState = { hits: 0, tries: 0, totalMs: 0, running: false, cursor: null, lastHit: null, heatmap: null };

function cgSpawn() {
  let nr, nc;
  do {
    nr = Math.floor(Math.random() * cgN);
    nc = Math.floor(Math.random() * cgN);
  } while (nr === cgTarget.r && nc === cgTarget.c);
  cgTarget = { r: nr, c: nc };
}

function cgRender(showOverlays = true) {
  const w = cgCanvas.width, h = cgCanvas.height;
  const cell = w / cgN;
  cgCtx.fillStyle = "#070c16";
  cgCtx.fillRect(0, 0, w, h);

  // Grid lines
  cgCtx.strokeStyle = "#26354d";
  cgCtx.lineWidth = 1;
  for (let i = 0; i <= cgN; i++) {
    const p = Math.round(i * cell) + 0.5;
    cgCtx.beginPath(); cgCtx.moveTo(p, 0); cgCtx.lineTo(p, h); cgCtx.stroke();
    cgCtx.beginPath(); cgCtx.moveTo(0, p); cgCtx.lineTo(w, p); cgCtx.stroke();
  }

  // Highlighted blue target square (exact SkyCUA Click Grid look)
  const pad = 2;
  cgCtx.fillStyle = "#4aa3ff";
  cgCtx.fillRect(cgTarget.c * cell + pad, cgTarget.r * cell + pad, cell - pad * 2, cell - pad * 2);

  if (showOverlays) {
    if (document.getElementById("cgHeat").checked && cgState.heatmap) {
      drawHeatmap(cgCtx, cgState.heatmap, w, h, 0.45);
    }
    if (cgState.cursor) {
      const col = cgState.lastHit ? "#34d399" : "#f87171";
      drawCursorAndRipple(cgCtx, cgState.cursor.x, cgState.cursor.y, col, 0.5);
    }
  }
}

function cgUpdateHud(lastRes = null) {
  document.getElementById("cgHits").textContent = `${cgState.hits} / ${cgState.tries}`;
  document.getElementById("cgAcc").textContent = cgState.tries ? `${Math.round(100 * cgState.hits / cgState.tries)}%` : "—";
  const avg = cgState.tries ? cgState.totalMs / cgState.tries : 0;
  document.getElementById("cgReact").textContent = avg ? `${(avg / 1000).toFixed(2)}s` : "—";
  document.getElementById("cgCpm").textContent = avg ? (60000 / avg).toFixed(1) : "0";
  if (lastRes) {
    document.getElementById("cgSplit").textContent = `ViT ${Math.round(lastRes.vis_ms)}ms · LLM ${(lastRes.prefill_ms / 1000).toFixed(2)}s`;
  }
}

async function cgDoStep() {
  // Capture clean board WITHOUT previous cursor/heatmap (448x448 fits n1024 ViT + 2 Hybrid 128-tok pairs!)
  cgRender(false);
  const dataUrl = canvasToInferUrl(cgCanvas, 448, 448);
  const res = await inferANE(dataUrl, "Click the blue highlighted square on the grid", "grounding");
  cgState.tries++;
  cgState.totalMs += res.total_ms;
  cgState.heatmap = res.heatmap;
  if (res.point) {
    const px = res.point[0] * cgCanvas.width;
    const py = res.point[1] * cgCanvas.height;
    const cell = cgCanvas.width / cgN;
    const col = Math.floor(px / cell), row = Math.floor(py / cell);
    const hit = (row === cgTarget.r && col === cgTarget.c);
    if (hit) cgState.hits++;
    cgState.cursor = { x: px, y: py };
    cgState.lastHit = hit;
  } else {
    cgState.cursor = null;
    cgState.lastHit = false;
  }
  cgRender(true);
  cgUpdateHud(res);
  await new Promise(r => setTimeout(r, 150));
  cgSpawn();
  cgRender(true);
}

document.getElementById("cgSize").addEventListener("change", e => {
  cgN = parseInt(e.target.value, 10);
  cgState = { hits: 0, tries: 0, totalMs: 0, running: false, cursor: null, lastHit: null, heatmap: null };
  cgSpawn(); cgRender(true); cgUpdateHud();
});
document.getElementById("cgHeat").addEventListener("change", () => cgRender(true));
document.getElementById("cgReset").addEventListener("click", () => {
  cgState.running = false;
  cgState = { hits: 0, tries: 0, totalMs: 0, running: false, cursor: null, lastHit: null, heatmap: null };
  cgSpawn(); cgRender(true); cgUpdateHud();
});
document.getElementById("cgStep").addEventListener("click", async () => {
  if (cgState.running) return;
  cgState.running = true;
  document.getElementById("cgStart").disabled = true;
  try { await cgDoStep(); } finally {
    cgState.running = false;
    document.getElementById("cgStart").disabled = false;
  }
});
document.getElementById("cgStart").addEventListener("click", async () => {
  if (cgState.running) return;
  cgState.running = true;
  document.getElementById("cgStart").disabled = true;
  document.getElementById("cgStop").disabled = false;
  try {
    for (let i = 0; i < 10 && cgState.running; i++) {
      await cgDoStep();
    }
  } finally {
    cgState.running = false;
    document.getElementById("cgStart").disabled = false;
    document.getElementById("cgStop").disabled = true;
  }
});
document.getElementById("cgStop").addEventListener("click", () => { cgState.running = false; });
cgRender(true);

/* ================= TAB 2: WHAC-A-MOLE ================= */
const wmCanvas = document.getElementById("wmCanvas");
const wmCtx = wmCanvas.getContext("2d");
let wmMole = 4; // 0..8
let wmState = { score: 0, hits: 0, tries: 0, combo: 0, totalMs: 0, running: false, cursor: null, lastHit: null, heatmap: null };

function wmHoleCenter(idx) {
  const row = Math.floor(idx / 3), col = idx % 3;
  return { x: 165 + col * 220, y: 185 + row * 110 };
}

function wmSpawn() {
  let nxt;
  do { nxt = Math.floor(Math.random() * 9); } while (nxt === wmMole);
  wmMole = nxt;
}

function wmRender(showOverlays = true) {
  const w = wmCanvas.width, h = wmCanvas.height;
  // Sky + hills + grass (matching SkyCUA Whac-A-Mole demo!)
  const skyGrad = wmCtx.createLinearGradient(0, 0, 0, 150);
  skyGrad.addColorStop(0, "#0284c7");
  skyGrad.addColorStop(1, "#38bdf8");
  wmCtx.fillStyle = skyGrad;
  wmCtx.fillRect(0, 0, w, 150);

  wmCtx.fillStyle = "#16a34a";
  wmCtx.beginPath();
  wmCtx.ellipse(w * 0.25, 165, 290, 52, 0, 0, Math.PI * 2);
  wmCtx.ellipse(w * 0.78, 165, 310, 55, 0, 0, Math.PI * 2);
  wmCtx.fill();

  const grassGrad = wmCtx.createLinearGradient(0, 130, 0, h);
  grassGrad.addColorStop(0, "#22c55e");
  grassGrad.addColorStop(1, "#15803d");
  wmCtx.fillStyle = grassGrad;
  wmCtx.fillRect(0, 140, w, h - 140);

  // Top HUD bar inside canvas
  wmCtx.fillStyle = "rgba(8, 22, 42, 0.85)";
  wmCtx.beginPath();
  wmCtx.roundRect(18, 14, w - 36, 46, 12);
  wmCtx.fill();
  wmCtx.fillStyle = "#38bdf8";
  wmCtx.font = "700 15px -apple-system, sans-serif";
  wmCtx.fillText("WHAC-A-MOLE · __MODE_SHORT__", 34, 42);
  wmCtx.fillStyle = "#fbbf24";
  wmCtx.fillText(`SCORE ${wmState.score}`, 350, 42);
  wmCtx.fillStyle = "#34d399";
  wmCtx.fillText(`HITS ${wmState.hits}/${wmState.tries}`, 490, 42);
  wmCtx.fillStyle = "#38bdf8";
  wmCtx.fillText(`COMBO ${wmState.combo}x`, 630, 42);

  // 3x3 Burrows + Active Mole
  for (let i = 0; i < 9; i++) {
    const { x, y } = wmHoleCenter(i);
    // Dark burrow ellipse
    wmCtx.fillStyle = "#3b1f0b";
    wmCtx.beginPath();
    wmCtx.ellipse(x, y + 18, 66, 20, 0, 0, Math.PI * 2);
    wmCtx.fill();
    wmCtx.strokeStyle = "#5c3314";
    wmCtx.lineWidth = 3;
    wmCtx.stroke();

    if (i === wmMole) {
      // Cute golden mole with yellow hardhat!
      wmCtx.fillStyle = "#d97706";
      wmCtx.beginPath();
      wmCtx.roundRect(x - 36, y - 48, 72, 68, [34, 34, 10, 10]);
      wmCtx.fill();
      wmCtx.fillStyle = "#fde68a";
      wmCtx.beginPath();
      wmCtx.ellipse(x, y - 8, 22, 20, 0, 0, Math.PI * 2);
      wmCtx.fill();
      // Hardhat
      wmCtx.fillStyle = "#facc15";
      wmCtx.beginPath();
      wmCtx.arc(x, y - 34, 34, Math.PI, 0);
      wmCtx.fill();
      wmCtx.fillRect(x - 40, y - 36, 80, 8);
      // Eyes & pink nose
      wmCtx.fillStyle = "#111827";
      wmCtx.beginPath();
      wmCtx.arc(x - 11, y - 16, 4.5, 0, Math.PI * 2);
      wmCtx.arc(x + 11, y - 16, 4.5, 0, Math.PI * 2);
      wmCtx.fill();
      wmCtx.fillStyle = "#f43f5e";
      wmCtx.beginPath();
      wmCtx.ellipse(x, y - 6, 8, 5.5, 0, 0, Math.PI * 2);
      wmCtx.fill();
    }
  }

  if (showOverlays) {
    if (document.getElementById("wmHeat").checked && wmState.heatmap) {
      drawHeatmap(wmCtx, wmState.heatmap, w, h, 0.45);
    }
    if (wmState.cursor) {
      const col = wmState.lastHit ? "#38bdf8" : "#f87171";
      drawCursorAndRipple(wmCtx, wmState.cursor.x, wmState.cursor.y, col, 0.65);
      if (wmState.lastHit) {
        wmCtx.fillStyle = "#34d399";
        wmCtx.font = "800 18px -apple-system, sans-serif";
        wmCtx.fillText("HIT +1!", wmState.cursor.x - 28, wmState.cursor.y - 36);
      }
    }
  }
}

function wmUpdateHud(lastRes = null) {
  document.getElementById("wmScore").textContent = String(wmState.score);
  document.getElementById("wmHits").textContent = `${wmState.hits} / ${wmState.tries}`;
  document.getElementById("wmCombo").textContent = `${wmState.combo}×`;
  const avg = wmState.tries ? wmState.totalMs / wmState.tries : 0;
  document.getElementById("wmReact").textContent = avg ? `${(avg / 1000).toFixed(2)}s` : "—";
  if (lastRes) {
    document.getElementById("wmSplit").textContent = `ViT ${Math.round(lastRes.vis_ms)}ms · LLM ${(lastRes.prefill_ms / 1000).toFixed(2)}s`;
  }
}

async function wmDoStep() {
  wmRender(false);
  // 480x300 fits n1024 ViT (~115ms) + 2 Hybrid 128-tok pairs (~500ms) while keeping display crisp at 768x480
  const dataUrl = canvasToInferUrl(wmCanvas, 480, 300);
  const res = await inferANE(dataUrl, "Click the mole popping out of the hole", "grounding");
  wmState.tries++;
  wmState.totalMs += res.total_ms;
  wmState.heatmap = res.heatmap;
  if (res.point) {
    const px = res.point[0] * wmCanvas.width;
    const py = res.point[1] * wmCanvas.height;
    const mc = wmHoleCenter(wmMole);
    const hit = Math.hypot(px - mc.x, py - (mc.y - 16)) <= 56;
    if (hit) {
      wmState.hits++;
      wmState.combo++;
      wmState.score += wmState.combo >= 3 ? 2 : 1;
    } else {
      wmState.combo = 0;
    }
    wmState.cursor = { x: px, y: py };
    wmState.lastHit = hit;
  } else {
    wmState.cursor = null;
    wmState.lastHit = false;
    wmState.combo = 0;
  }
  wmRender(true);
  wmUpdateHud(res);
  await new Promise(r => setTimeout(r, 150));
  wmSpawn();
  wmRender(true);
}

document.getElementById("wmHeat").addEventListener("change", () => wmRender(true));
document.getElementById("wmReset").addEventListener("click", () => {
  wmState = { score: 0, hits: 0, tries: 0, combo: 0, totalMs: 0, running: false, cursor: null, lastHit: null, heatmap: null };
  wmSpawn(); wmRender(true); wmUpdateHud();
});
document.getElementById("wmStep").addEventListener("click", async () => {
  if (wmState.running) return;
  wmState.running = true;
  try { await wmDoStep(); } finally { wmState.running = false; }
});
document.getElementById("wmStart").addEventListener("click", async () => {
  if (wmState.running) return;
  wmState.running = true;
  document.getElementById("wmStart").disabled = true;
  document.getElementById("wmStop").disabled = false;
  try {
    for (let i = 0; i < 10 && wmState.running; i++) {
      await wmDoStep();
    }
  } finally {
    wmState.running = false;
    document.getElementById("wmStart").disabled = false;
    document.getElementById("wmStop").disabled = true;
  }
});
document.getElementById("wmStop").addEventListener("click", () => { wmState.running = false; });
wmRender(true);

/* ================= TAB 3: DESKTOP / WEB / MOBILE PLAYGROUND ================= */
const pgCanvas = document.getElementById("pgCanvas");
const pgCtx = pgCanvas.getContext("2d");
const pgPreset = document.getElementById("pgPreset");
const pgDomain = document.getElementById("pgDomain");
const pgGoal = document.getElementById("pgGoal");
let pgImg = null;
let pgImgDataUrl = null;
let pgLastRes = null;
let pgSteps = 0;

function pgRender() {
  if (!pgImg) return;
  pgCanvas.width = pgImg.naturalWidth;
  pgCanvas.height = pgImg.naturalHeight;
  pgCtx.drawImage(pgImg, 0, 0);
  if (pgLastRes) {
    if (document.getElementById("pgHeat").checked && pgLastRes.heatmap && pgLastRes.point) {
      drawHeatmap(pgCtx, pgLastRes.heatmap, pgCanvas.width, pgCanvas.height, 0.5);
    }
    if (pgLastRes.point) {
      const px = pgLastRes.point[0] * pgCanvas.width;
      const py = pgLastRes.point[1] * pgCanvas.height;
      drawCursorAndRipple(pgCtx, px, py, "#38bdf8", 0.55);
    }
    if (pgLastRes.typed_text) {
      const txt = `⌨  ${pgLastRes.kind}("${pgLastRes.typed_text}")`;
      pgCtx.save();
      pgCtx.font = "800 28px -apple-system, sans-serif";
      const tw = pgCtx.measureText(txt).width + 48;
      const bx = pgCanvas.width / 2 - tw / 2;
      const by = Math.min(92, pgCanvas.height * 0.16);
      pgCtx.shadowColor = "rgba(52, 211, 153, 0.55)";
      pgCtx.shadowBlur = 20;
      pgCtx.fillStyle = "rgba(7, 14, 28, 0.94)";
      pgCtx.beginPath();
      pgCtx.roundRect(bx, by, tw, 60, 14);
      pgCtx.fill();
      pgCtx.shadowBlur = 0;
      pgCtx.strokeStyle = "#34d399";
      pgCtx.lineWidth = 3;
      pgCtx.stroke();
      pgCtx.fillStyle = "#34d399";
      pgCtx.fillText(txt, bx + 24, by + 40);
      pgCtx.restore();
    }
  }
}

function loadImageUrl(dataUrl) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => { pgImg = img; pgImgDataUrl = dataUrl; pgLastRes = null; pgRender(); resolve(); };
    img.onerror = reject;
    img.src = dataUrl;
  });
}

async function initPresets() {
  const r = await fetch("/api/presets");
  const presets = await r.json();
  presets.forEach(p => {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = p.label;
    pgPreset.appendChild(opt);
  });
  pgPreset.addEventListener("change", async () => {
    const id = pgPreset.value;
    const p = presets.find(x => x.id === id);
    if (!p) return;
    pgDomain.value = p.domain;
    pgGoal.value = p.goal;
    const ir = await fetch(`/api/preset_image?id=${encodeURIComponent(id)}`);
    const ij = await ir.json();
    await loadImageUrl(ij.image);
  });
  if (presets.length) {
    pgPreset.value = presets[0].id;
    pgPreset.dispatchEvent(new Event("change"));
  }
}

document.getElementById("pgHeat").addEventListener("change", pgRender);
document.getElementById("pgUpload").addEventListener("change", e => {
  const f = e.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => loadImageUrl(rd.result);
  rd.readAsDataURL(f);
});
document.getElementById("pgCapture").addEventListener("click", async () => {
  setBusy(true, "Capturing macOS screen...");
  try {
    const r = await fetch("/api/capture_mac");
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || "Capture failed");
    await loadImageUrl(j.image);
    pgDomain.value = "desktop";
    setBusy(false, "Captured Mac screen");
  } catch (e) {
    setBusy(false, "Capture failed");
    alert(e.message);
  }
});
document.getElementById("pgRun").addEventListener("click", async () => {
  if (!pgImgDataUrl || !pgGoal.value.trim()) return;
  document.getElementById("pgRun").disabled = true;
  try {
    const res = await inferANE(pgImgDataUrl, pgGoal.value.trim(), pgDomain.value);
    pgSteps++;
    pgLastRes = res;
    pgRender();
    const badge = document.getElementById("pgActionBadge");
    badge.style.display = "inline-block";
    badge.textContent = res.typed_text ? `${res.kind}("${res.typed_text}")` :
      (res.pixel ? `${res.kind} (${res.pixel[0]}, ${res.pixel[1]})` : res.kind);
    document.getElementById("pgTimingTop").textContent = `Step ${pgSteps} · ${(res.total_ms / 1000).toFixed(2)}s`;
    document.getElementById("pgActionText").textContent =
      `Action: ${res.kind}` +
      (res.pixel ? ` at (${res.pixel[0]}, ${res.pixel[1]})` : "") +
      (res.typed_text ? ` text=${JSON.stringify(res.typed_text)}` : "") +
      ` | ent=${res.entropy.toFixed(3)} unc=${res.uncertainty.toFixed(3)}`;
    document.getElementById("pgMetrics").textContent =
      `ANE ViT ${Math.round(res.vis_ms)}ms · 27B Prefill ${(res.prefill_ms / 1000).toFixed(2)}s` +
      (res.writer_ms ? ` · Writer ${Math.round(res.writer_ms)}ms` : "") +
      ` · Total ${(res.total_ms / 1000).toFixed(2)}s`;
  } finally {
    document.getElementById("pgRun").disabled = false;
  }
});

initPresets();
</script>
</body>
</html>
"""


def make_handler(engine, lock: threading.Lock, mode_tag: str = "Apple M6 ANE", is_hybrid: bool = False):
    preset_map = {p["id"]: p for p in PRESETS if Path(p["file"]).exists()}
    mode_short = "M6 ANE+GPU" if is_hybrid else "M6 ANE"
    log_tag = "HYB Demo" if is_hybrid else "ANE Demo"
    rendered_html = (
        HTML_PAGE.replace("__MODE_TAG__", mode_tag).replace("__MODE_SHORT__", mode_short)
    ).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _json(self, code: int, obj: object):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                body = rendered_html
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/presets":
                self._json(200, [{"id": p["id"], "label": p["label"], "domain": p["domain"], "goal": p["goal"]} for p in preset_map.values()])
                return

            if self.path.startswith("/api/preset_image"):
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                pid = (qs.get("id") or [""])[0]
                if pid not in preset_map:
                    self._json(404, {"error": "Unknown preset"})
                    return
                raw = Path(preset_map[pid]["file"]).read_bytes()
                b64 = base64.b64encode(raw).decode("ascii")
                self._json(200, {"image": f"data:image/png;base64,{b64}"})
                return

            if self.path == "/api/capture_mac":
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                    tmp_path = Path(tf.name)
                try:
                    proc = subprocess.run(["screencapture", "-x", str(tmp_path)], capture_output=True, text=True)
                    if proc.returncode != 0 or not tmp_path.exists():
                        self._json(500, {"error": f"screencapture failed (grant Screen Recording permission): {proc.stderr.strip()}"})
                        return
                    im = Image.open(tmp_path).convert("RGB")
                    # Resize Retina capture cleanly to 1280px wide for fast SkyCUA ANE buckets
                    if im.width > 1280:
                        im = im.resize((1280, round(im.height * 1280 / im.width)), Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    im.save(buf, format="PNG")
                    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                    self._json(200, {"image": f"data:image/png;base64,{b64}"})
                finally:
                    tmp_path.unlink(missing_ok=True)
                return

            self._json(404, {"error": "Not found"})

        def do_POST(self):
            if self.path != "/api/act":
                self._json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                img_str = payload["image"]
                if "," in img_str:
                    img_str = img_str.split(",", 1)[1]
                raw = base64.b64decode(img_str)
                goal = str(payload.get("goal") or "").strip()
                domain = str(payload.get("domain") or "desktop")
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                png_bytes = buf.getvalue()

                req = replace(make_request(goal, png_bytes, domain), mode="skycua_fast")
                with lock:
                    res = engine.step(req, im)

                act = res["action"]
                pt = list(act.points[0]) if act.points else None
                px = [round(pt[0] * im.width), round(pt[1] * im.height)] if pt else None
                pfx_tag = f"HIT({res.get('prefix_len', 0)})" if res.get("prefix_hit") else f"COLD({res.get('prefix_len', 0)})"
                print(
                    f"[{log_tag}] {domain:9s} | {act.kind:6s} px={px} pfx={pfx_tag:10s} text={res['typed_text']!r} | "
                    f"vis={res['vis_ms']:.0f}ms pf={res['prefill_ms']:.0f}ms wr={res['writer_ms']:.0f}ms tot={res['total_ms']:.0f}ms",
                    flush=True,
                )
                self._json(200, {
                    "kind": act.kind,
                    "point": pt,
                    "pixel": px,
                    "typed_text": res["typed_text"],
                    "entropy": res["entropy"],
                    "uncertainty": res["uncertainty"],
                    "grid_hw": res["grid_hw"],
                    "heatmap": res["heatmap"],
                    "prefix_hit": bool(res.get("prefix_hit", False)),
                    "prefix_len": int(res.get("prefix_len", 0)),
                    "vis_ms": res["vis_ms"],
                    "prefill_ms": res["prefill_ms"],
                    "writer_ms": res["writer_ms"],
                    "total_ms": res["total_ms"],
                })
            except Exception as e:
                self._json(500, {"error": str(e)})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--open", action="store_true", help="Open the demo in your default browser")
    ap.add_argument("--hybrid", action="store_true", help="Use Shared-Weights ANE+GPU (V8 Hybrid) engine")
    ap.add_argument("--streams", type=int, default=4, help="Hybrid pipeline streams (2, 4, or 8)")
    ap.add_argument("--coreai-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/coreai/release_vq3pA_skycua_kvv8"))
    ap.add_argument("--v8-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/coreai/release_vq3pA_skycua_v8"))
    ap.add_argument("--gpu-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/coreai/release_vq3pA_skycua_v8_gpu"))
    ap.add_argument("--vision-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/vision/qwen38_vision_int8"))
    ap.add_argument("--export-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/export/release_vq3pA_skycua"))
    ap.add_argument("--backbone", type=Path, default=Path("/Volumes/SSD4TB/SkyCUA-27B/backbone"))
    ap.add_argument("--policy", type=Path, default=Path("/Volumes/SSD4TB/SkyCUA-27B/policy"))
    args = ap.parse_args()

    if args.hybrid:
        sys.path.insert(0, str(COREAI_DIR / "v8_hybrid"))
        from skycua_hybrid_eval import SkyCUAHybridEngine
        engine = SkyCUAHybridEngine(
            args.v8_dir, args.gpu_dir, args.vision_dir, args.export_dir, args.backbone, args.policy, streams=args.streams
        )
        mode_tag = "Shared-Weights ANE+GPU Hybrid"
    else:
        engine = SkyCUAANEEngine(args.coreai_dir, args.vision_dir, args.export_dir, args.backbone, args.policy)
        mode_tag = "ANE-Only"
    lock = threading.Lock()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine, lock, mode_tag=mode_tag, is_hybrid=args.hybrid))
    url = f"http://{args.host}:{args.port}/"
    print(f"\n>>> SkyCUA-27B M6 {mode_tag} Visual Demo live at {url} (Ctrl+C to stop) <<<\n", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down SkyCUA ANE Visual Demo.")
        srv.server_close()


if __name__ == "__main__":
    main()
