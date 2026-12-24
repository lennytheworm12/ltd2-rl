"""Launch a local interactive 2v2 browser arena: You (Slot 1) + NN Ally vs 2 NN Enemies."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import random
from typing import Any
from urllib.parse import parse_qs, urlparse

from ltd2_rl.arena import ArenaConfig, HumanArenaSession

ARENA_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>LTD2 RL — Play vs Diamond NN Arena</title>
<style>
  :root {
    --bg: #0b1019;
    --panel: #131b29;
    --panel2: #192436;
    --border: #26354d;
    --text: #e6eef8;
    --muted: #8ea3bf;
    --gold: #f5c451;
    --myth: #48d1f0;
    --green: #3ddc84;
    --red: #f25f5c;
    --purple: #b388ff;
    --blue: #4ea8de;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: Inter, Segoe UI, system-ui, sans-serif;
    background: var(--bg); color: var(--text); font-size: 13px;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .title-grp { display: flex; align-items: center; gap: 10px; }
  .badge {
    padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 11px;
    letter-spacing: 0.04em; text-transform: uppercase;
  }
  .phase-build { background: rgba(61,220,132,0.18); color: var(--green); border: 1px solid rgba(61,220,132,0.45); }
  .phase-combat { background: rgba(242,95,92,0.2); color: var(--red); border: 1px solid rgba(242,95,92,0.5); }
  .phase-over { background: rgba(245,196,81,0.22); color: var(--gold); border: 1px solid rgba(245,196,81,0.55); }
  .king-bars { display: flex; align-items: center; gap: 14px; }
  .king-box { width: 170px; }
  .king-lbl { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-bottom: 3px; }
  .bar-track { height: 9px; background: #0c1320; border-radius: 5px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill-w { height: 100%; background: linear-gradient(90deg, #2d8cff, #56ccf2); transition: width .2s; }
  .bar-fill-e { height: 100%; background: linear-gradient(90deg, #e63946, #ff758f); transition: width .2s; }
  .controls-top { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  select, input[type=number] {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 7px; font-size: 12px;
  }
  button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 11px; cursor: pointer; font-weight: 600; font-size: 12px;
    transition: background .12s, border-color .12s, transform .05s;
  }
  button:hover:not(:disabled) { background: #22324a; border-color: #3c5478; }
  button:active:not(:disabled) { transform: translateY(1px); }
  button:disabled { opacity: 0.38; cursor: not-allowed; }
  .btn-ready { background: #1c7c4a; border-color: #2fb86f; color: #fff; font-size: 13px; padding: 8px 16px; }
  .btn-ready:hover:not(:disabled) { background: #23965a; }
  .btn-skip { background: #6b4616; border-color: #c78b2a; color: #fff; }
  .btn-warn { background: #6e1f24; border-color: #c9464d; color: #fff; }
  .btn-gold { background: #5a4514; border-color: var(--gold); color: #fff3cc; }
  .btn-cyan { background: #12485c; border-color: var(--myth); color: #d8f8ff; }

  .main {
    display: grid; grid-template-columns: 1fr 330px; gap: 12px; padding: 12px 16px;
    max-width: 1520px; margin: 0 auto;
  }
  @media (max-width: 1120px) { .main { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px;
  }
  .banner {
    background: linear-gradient(90deg, rgba(245,196,81,0.16), rgba(72,209,240,0.12));
    border: 1px solid rgba(245,196,81,0.45); border-radius: 10px; padding: 10px 12px;
    margin-bottom: 10px;
  }
  .banner h3 { margin: 0 0 8px 0; font-size: 14px; color: var(--gold); }
  .chip-row { display: flex; flex-wrap: wrap; gap: 6px; }

  .boards-row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  @media (max-width: 820px) { .boards-row { grid-template-columns: 1fr; } }
  .board-hdr {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 6px; gap: 6px; flex-wrap: wrap;
  }
  .board-title { font-weight: 700; font-size: 13px; }
  .tabs { display: flex; gap: 4px; }
  .tab { padding: 3px 8px; font-size: 11px; border-radius: 5px; }
  .tab.active { background: #294161; border-color: var(--blue); color: #fff; }
  .lane-axis { text-align: center; font-size: 10px; color: var(--muted); letter-spacing: 0.08em; margin: 2px 0; }
  .lane-board {
    position: relative; width: 100%; aspect-ratio: 9 / 14;
    background: #0b1220; border-radius: 8px; border: 1px solid var(--border);
    overflow: hidden; user-select: none;
  }
  .lane-board.build-mode { cursor: crosshair; }
  .lane-floor {
    position: absolute; inset: 0; display: grid;
    grid-template-columns: repeat(9, 1fr); grid-template-rows: repeat(14, 1fr);
    pointer-events: none;
  }
  .floor-tile {
    border-right: 1px solid rgba(48, 68, 99, 0.45);
    border-bottom: 1px solid rgba(48, 68, 99, 0.45);
    background: rgba(20, 30, 46, 0.55);
  }
  .floor-tile.alt { background: rgba(15, 24, 38, 0.55); }
  .lane-board.half-mode.build-mode .floor-tile {
    background-image:
      linear-gradient(to right, transparent calc(50% - 0.5px), rgba(72,209,240,0.12) 50%, transparent calc(50% + 0.5px)),
      linear-gradient(to bottom, transparent calc(50% - 0.5px), rgba(72,209,240,0.12) 50%, transparent calc(50% + 0.5px));
  }
  .tower-box {
    position: absolute; box-sizing: border-box; padding: 1px; z-index: 4;
    cursor: pointer;
  }
  .tower-inner {
    width: 100%; height: 100%; border-radius: 5px; position: relative;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    font-size: 10px; font-weight: 700; line-height: 1.05; text-align: center;
    border: 1.5px solid #4678a8; box-shadow: 0 1px 4px rgba(0,0,0,0.45);
    overflow: hidden;
  }
  .tower-inner.melee { background: linear-gradient(180deg, #274463, #1b3047); border-color: #5a96cf; color: #e6f3ff; }
  .tower-inner.ranged { background: linear-gradient(180deg, #432d68, #2d1e47); border-color: #9b72e0; color: #f2e8ff; }
  .tower-inner.selected { outline: 2px solid var(--gold); outline-offset: -1px; box-shadow: 0 0 10px rgba(245,196,81,0.55); }
  .tower-inner .sub-val { font-size: 8.5px; color: var(--gold); font-weight: 700; margin-top: 1px; }
  .tower-inner .upg-dot {
    position: absolute; top: 1px; right: 3px; color: var(--green); font-size: 10px; font-weight: 900;
  }
  .build-ghost {
    position: absolute; box-sizing: border-box; padding: 1px; z-index: 6;
    pointer-events: none; display: none;
  }
  .build-ghost-inner {
    width: 100%; height: 100%; border-radius: 5px;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    font-size: 9.5px; font-weight: 800; line-height: 1.05; text-align: center;
    border: 2px dashed var(--green); background: rgba(61, 220, 132, 0.28); color: #eafff2;
    box-shadow: 0 0 10px rgba(61, 220, 132, 0.35);
  }
  .build-ghost-inner.half-off {
    border-color: var(--myth); background: rgba(72, 209, 240, 0.26); color: #e6fbff;
    box-shadow: 0 0 10px rgba(72, 209, 240, 0.35);
  }
  .build-ghost-inner.illegal {
    border-color: var(--red); background: rgba(242, 95, 92, 0.32); color: #ffe4e4;
    box-shadow: 0 0 8px rgba(242, 95, 92, 0.35);
  }
  .range-svg {
    position: absolute; inset: 0; width: 100%; height: 100%;
    pointer-events: none; z-index: 5;
  }

  .econ-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; margin-top: 10px; padding: 8px 12px; background: var(--panel2);
    border-radius: 8px; border: 1px solid var(--border);
  }
  .stat-pill { display: inline-flex; align-items: baseline; gap: 5px; margin-right: 10px; }
  .stat-lbl { color: var(--muted); font-size: 11px; }
  .stat-val { font-size: 15px; font-weight: 800; }

  .hud-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }
  @media (max-width: 820px) { .hud-grid { grid-template-columns: 1fr; } }
  .rolls-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 6px; }
  .roll-card {
    background: #141e2e; border: 1px solid var(--border); border-radius: 7px;
    padding: 6px 7px; text-align: left; cursor: pointer;
  }
  .roll-card.sel { border-color: var(--green); background: rgba(61,220,132,0.16); }
  .roll-card.disabled { opacity: 0.4; cursor: not-allowed; }
  .roll-top { display: flex; justify-content: space-between; font-weight: 700; font-size: 12px; }
  .roll-sub { font-size: 10px; color: var(--muted); margin-top: 2px; }

  .merc-grid { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; max-height: 145px; overflow-y: auto; }
  .merc-btn { padding: 4px 7px; font-size: 11px; }
  .merc-btn.affordable { border-color: rgba(72,209,240,0.6); background: rgba(72,209,240,0.12); }

  .tower-bar {
    margin-top: 10px; padding: 8px 10px; background: #1a2638; border: 1px solid var(--gold);
    border-radius: 8px; display: none;
  }
  .tower-bar.visible { display: block; }

  .sidebar { display: flex; flex-direction: column; gap: 10px; }
  .log-box {
    max-height: 220px; overflow-y: auto; font-family: ui-monospace, Consolas, monospace;
    font-size: 11px; line-height: 1.45; color: #c7d6eb;
  }
  .log-line { padding: 2px 0; border-bottom: 1px solid rgba(255,255,255,0.04); }
  table.hist { width: 100%; border-collapse: collapse; font-size: 11px; }
  table.hist th, table.hist td { padding: 3px 4px; border-bottom: 1px solid var(--border); text-align: right; }
  table.hist th:first-child, table.hist td:first-child { text-align: left; }
  .combat-banner {
    background: linear-gradient(90deg, rgba(242,95,92,0.18), rgba(78,168,222,0.12));
    border: 1px solid rgba(242,95,92,0.55); border-radius: 10px; padding: 10px 12px;
    margin-bottom: 10px; display: none;
  }
  .combat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 8px; }
  @media (max-width: 820px) { .combat-grid { grid-template-columns: repeat(2, 1fr); } }
  .lc-card { background: rgba(11,16,25,0.75); border: 1px solid var(--border); border-radius: 7px; padding: 6px 8px; }
  .lc-hdr { display: flex; justify-content: space-between; font-size: 11px; font-weight: 700; margin-bottom: 4px; }
  .lc-bar-row { display: flex; align-items: center; gap: 5px; font-size: 10px; color: var(--muted); margin-top: 3px; }
  .lc-bar-row .bar-track { flex: 1; height: 7px; }
  .wave-banner {
    background: rgba(25,36,54,0.85); border: 1px solid var(--border); border-radius: 8px;
    padding: 7px 11px; margin-bottom: 10px; display: flex; justify-content: space-between;
    align-items: center; flex-wrap: wrap; gap: 8px; font-size: 12px;
  }
  .spinner-pill {
    display: none; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700;
    background: rgba(245,196,81,0.2); color: var(--gold); border: 1px solid rgba(245,196,81,0.5);
  }
  .toast {
    position: fixed; bottom: 14px; right: 16px; background: #5a1a1f; color: #ffd9dc;
    border: 1px solid var(--red); border-radius: 8px; padding: 8px 12px; display: none; z-index: 99;
  }
</style>
</head>
<body>
<header>
  <div class="title-grp">
    <strong style="font-size:15px;">LTD2 RL Arena</strong>
    <span id="wave-pill" class="badge phase-build">Wave 1 / 21</span>
    <span id="phase-pill" class="badge phase-build">Build</span>
    <span id="busy-pill" class="spinner-pill">Simulating...</span>
    <span id="ckpt-lbl" style="font-size:11px;color:var(--muted);"></span>
  </div>
  <div class="king-bars">
    <div class="king-box">
      <div class="king-lbl"><span>West King (You)</span><span id="wk-hp">100%</span></div>
      <div class="bar-track"><div id="wk-bar" class="bar-fill-w" style="width:100%"></div></div>
    </div>
    <div class="king-box">
      <div class="king-lbl"><span>East King (Opp)</span><span id="ek-hp">100%</span></div>
      <div class="bar-track"><div id="ek-bar" class="bar-fill-e" style="width:100%"></div></div>
    </div>
  </div>
  <div class="controls-top">
    <label style="font-size:11px;color:var(--muted);">Ally
      <select id="sel-ally">
        <option value="nn">NN Bot</option>
        <option value="platinum">PlatinumBot</option>
        <option value="gold">GoldBot</option>
      </select>
    </label>
    <label style="font-size:11px;color:var(--muted);">Opp
      <select id="sel-enemy">
        <option value="nn">NN Bots</option>
        <option value="platinum">PlatinumBots</option>
        <option value="gold">GoldBots</option>
      </select>
    </label>
    <input id="inp-seed" type="number" style="width:76px;" title="Match seed" />
    <button id="btn-new">New Match</button>
    <button id="btn-rand">Random Seed</button>
    <label style="font-size:11px;color:var(--muted);display:flex;align-items:center;gap:4px;">
      <input id="chk-advisor" type="checkbox" /> Peek NN Brain
    </label>
  </div>
</header>

<div class="main">
  <div>
    <div id="gameover-banner" class="banner" style="display:none;"></div>
    <div id="draft-banner" class="banner" style="display:none;"></div>
    <div id="combat-banner" class="combat-banner"></div>
    <div id="wave-banner" class="wave-banner"></div>

    <div class="card">
      <div class="boards-row">
        <div>
          <div class="board-hdr">
            <span class="board-title">Your Lane (Slot 1 — West)</span>
            <label style="font-size:11px;color:var(--muted);display:flex;align-items:center;gap:4px;">
              <input id="chk-ranges" type="checkbox" checked /> Show Ranges
            </label>
            <span id="self-hint" style="font-size:11px;color:var(--muted);">Select a roll to build or click a tower</span>
          </div>
          <div class="lane-axis">▲ WAVE SPAWN (FRONT) ▲</div>
          <div id="self-grid" class="lane-board"></div>
          <div class="lane-axis">▼ KING SIDE (BACK) ▼</div>
        </div>

        <div>
          <div class="board-hdr">
            <div class="tabs">
              <button class="tab active" data-tab="ally">Ally (Slot 2)</button>
              <button class="tab" data-tab="e5">Enemy 5 (Fog)</button>
              <button class="tab" data-tab="e6">Enemy 6 (Fog)</button>
            </div>
            <span id="right-meta" style="font-size:11px;color:var(--muted);"></span>
          </div>
          <div class="lane-axis">▲ WAVE SPAWN (FRONT) ▲</div>
          <div id="right-grid" class="lane-board"></div>
          <div class="lane-axis">▼ KING SIDE (BACK) ▼</div>
        </div>
      </div>

      <div id="tower-bar" class="tower-bar"></div>

      <div class="econ-bar">
        <div>
          <span class="stat-pill"><span class="stat-lbl">Gold</span><span id="st-gold" class="stat-val" style="color:var(--gold);">0</span></span>
          <span class="stat-pill"><span class="stat-lbl">Mythium</span><span id="st-myth" class="stat-val" style="color:var(--myth);">0</span></span>
          <span class="stat-pill"><span class="stat-lbl">Workers</span><span id="st-wrk" class="stat-val" style="color:var(--green);">2</span></span>
          <span class="stat-pill"><span class="stat-lbl">Income</span><span id="st-inc" class="stat-val">10</span></span>
          <span class="stat-pill"><span class="stat-lbl">Value / Rec</span><span id="st-val" class="stat-val">0 / 0</span></span>
          <span class="stat-pill"><span class="stat-lbl">MM</span><span id="st-mm" style="font-weight:700;color:var(--purple);">—</span></span>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button id="btn-worker" class="btn-gold" title="Shortcut: W">Train Worker (W)</button>
          <button id="btn-reroll">Reroll</button>
          <button id="btn-redraw" style="display:none;">Redraw</button>
          <button id="btn-moneylend" style="display:none;">Moneylender</button>
          <button id="btn-skip" class="btn-skip" style="display:none;" title="Shortcut: F">Finish Wave (F)</button>
          <label style="font-size:11px;color:var(--muted);display:flex;align-items:center;gap:4px;" title="When checked, pressing Start Wave resolves combat immediately without playback ticks">
            <input id="chk-autoskip" type="checkbox" /> Instant Combat
          </label>
          <button id="btn-ready" class="btn-ready" title="Shortcut: Space">READY / PASS (Space)</button>
        </div>
      </div>

      <div class="hud-grid">
        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong>Fighter Rolls (Keys 1–6)</strong>
            <span id="queued-mercs" style="font-size:11px;color:var(--myth);"></span>
          </div>
          <div id="rolls-grid" class="rolls-grid"></div>
        </div>
        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;gap:6px;flex-wrap:wrap;">
            <div style="display:flex;align-items:center;gap:6px;">
              <strong>Mercenaries &amp; King</strong>
              <button id="btn-autoinc" style="padding:3px 7px;font-size:11px;" title="Auto-spend mythium on pure-income mercs during combat & pre-spawn (Hotkey: A)">Auto-Income: OFF</button>
            </div>
            <div id="king-btns" style="display:flex;gap:4px;"></div>
          </div>
          <div id="merc-grid" class="merc-grid"></div>
        </div>
      </div>
    </div>
  </div>

  <div class="sidebar">
    <div id="advisor-card" class="card" style="display:none;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <strong>NN Brain (Spoiler)</strong>
        <span id="adv-wp" style="font-weight:800;color:var(--green);">50%</span>
      </div>
      <div id="adv-rec" style="font-size:12px;color:var(--gold);margin-bottom:6px;"></div>
      <div id="adv-probs" style="font-size:11px;color:var(--muted);"></div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <strong>Wave History</strong>
        <span id="live-combat-lbl" style="font-size:11px;color:var(--red);"></span>
      </div>
      <div style="max-height:240px;overflow-y:auto;">
        <table class="hist">
          <thead><tr><th>W</th><th>You%</th><th>Ally%</th><th>Opp%</th><th>Wrk</th><th>Val</th></tr></thead>
          <tbody id="hist-body"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <strong style="display:block;margin-bottom:6px;">Match Feed (Strict Fog-of-War)</strong>
      <div id="event-log" class="log-box"></div>
    </div>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
let S = null;
let selectedFighterIdx = null;
let selectedTowerIdx = null;
let rightTab = "ally";
let busy = false;
let combatPaused = false;
let combatTimer = null;
let combatTickCount = 0;

const WAVE_INFO = {
  1: "Crab — Pierce / Fortified",
  2: "Wale — Impact / Swift",
  3: "Hoppers — Magic / Natural",
  4: "Flying Chicken — Pierce / Swift",
  5: "Scorpions — Impact / Natural",
  6: "Rocko — Impact / Fortified",
  7: "Sludges — Magic / Arcane",
  8: "Kobras — Magic / Swift",
  9: "Carapace — Pierce / Natural",
  10: "Granddaddy (Boss) — Impact / Arcane",
  11: "Quill Shooter — Pierce / Natural",
  12: "Mantis — Pierce / Swift",
  13: "Drill Golem — Impact / Fortified",
  14: "Killer Slug — Magic / Arcane",
  15: "Quadrapus — Magic / Natural",
  16: "Cardinal — Pierce / Swift",
  17: "Metal Dragon — Impact / Arcane",
  18: "Wale Chief — Magic / Fortified",
  19: "Dire Toad — Pierce / Natural",
  20: "Maccabeus (Boss) — Magic / Arcane",
  21: "Legion Lord — Pure / Boss"
};

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.style.display = "none"; }, 3200);
}

async function api(path, body = null) {
  clearTimeout(combatTimer);
  combatTimer = null;
  busy = true;
  document.getElementById("busy-pill").style.display = "inline-block";
  try {
    const showAdv = document.getElementById("chk-advisor").checked;
    const sep = path.includes("?") ? "&" : "?";
    const url = `${path}${sep}advisor=${showAdv ? 1 : 0}`;
    const opts = body ? {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    } : { method: "GET" };
    const r = await fetch(url, opts);
    const data = await r.json();
    if (!r.ok) {
      showToast(data.error || "Action failed");
      return;
    }
    S = data;
    render();
  } catch (e) {
    showToast(String(e));
  } finally {
    busy = false;
    document.getElementById("busy-pill").style.display = "none";
    scheduleCombatAutoPlay();
  }
}

async function doAction(atype, arg0 = 0, arg1 = 0) {
  if (busy || !S || S.done) return;
  if (atype === 4) selectedTowerIdx = null;
  const skipCombat = (atype === 0) && document.getElementById("chk-autoskip").checked;
  await api("/api/action", { atype, arg0, arg1, skip_combat: skipCombat });
}

function isCombatLikePhase(ph) {
  return ph === "Combat" || ph === "Intermission";
}

function scheduleCombatAutoPlay() {
  clearTimeout(combatTimer);
  combatTimer = null;
  if (!S || S.done || !isCombatLikePhase(S.phase)) {
    combatPaused = false;
    combatTickCount = 0;
    return;
  }
  if (combatPaused || busy) return;
  combatTimer = setTimeout(async () => {
    combatTimer = null;
    if (busy || combatPaused || !S || S.done || !isCombatLikePhase(S.phase)) return;
    combatTickCount += 1;
    await doAction(0, 0, 0);
  }, 380);
}

function toggleCombatPause() {
  if (!S || S.done || !isCombatLikePhase(S.phase)) return;
  combatPaused = !combatPaused;
  render();
  scheduleCombatAutoPlay();
}

function buildFloorHtml() {
  let s = '<div class="lane-floor">';
  for (let r = 0; r < 14; r++) {
    for (let c = 0; c < 9; c++) {
      s += `<div class="floor-tile ${(r + c) % 2 ? 'alt' : ''}"></div>`;
    }
  }
  return s + '</div>';
}

const AURA_UNITS = new Set([
  "butcher_unit_id", "head_chef_unit_id", "aps_unit_id", "mps_unit_id",
  "starcaller_unit_id", "ocean_templar_unit_id", "whitemane_unit_id",
  "lioness_unit_id", "leviathan_unit_id", "disciple_unit_id", "alpha_male_unit_id"
]);

function svgCircle(cx, cy, r, stroke, fill, dash = "") {
  const d = dash ? ` stroke-dasharray="${dash}"` : "";
  return `<circle cx="${cx}" cy="${cy}" r="${r}" stroke="${stroke}" stroke-width="0.06" fill="${fill}"${d} />`;
}

function renderGrid(containerId, rows, cols, towers, legalCells, interactive) {
  const el = document.getElementById(containerId);
  const isHalf = cols === 17;
  const step = isHalf ? 0.5 : 1.0;
  const inBuildMode = Boolean(interactive && selectedFighterIdx !== null && legalCells && !S.done);
  const showPlacedRanges = interactive && document.getElementById("chk-ranges").checked;
  el.classList.toggle("half-mode", isHalf);
  el.classList.toggle("build-mode", inBuildMode);

  el.innerHTML = buildFloorHtml();
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "range-svg");
  svg.setAttribute("viewBox", "0 0 9 14");

  let staticSvgHtml = "";
  const drawStaticRanges = (hoverTower = null) => {
    let out = "";
    if (showPlacedRanges) {
      for (const t of towers) {
        const cx = 0.5 + t.col * step;
        const cy = 0.5 + t.row * step;
        const rTiles = (t.range || 100) / 100.0;
        const isSel = (selectedTowerIdx === t.tower_slot_idx) || (hoverTower && hoverTower.tower_slot_idx === t.tower_slot_idx);
        if (!t.is_melee || isSel) {
          const stroke = isSel ? "rgba(245,196,81,0.92)" : "rgba(179,136,255,0.42)";
          const fill = isSel ? "rgba(245,196,81,0.08)" : "rgba(179,136,255,0.03)";
          out += svgCircle(cx, cy, rTiles, stroke, fill, isSel ? "" : "0.22 0.16");
        }
        if (AURA_UNITS.has(t.unit_type)) {
          out += svgCircle(cx, cy, 1.15, "rgba(245,196,81,0.8)", "rgba(245,196,81,0.07)", "0.14 0.10");
        }
      }
    } else if (hoverTower || selectedTowerIdx !== null) {
      const t = hoverTower || towers.find(x => x.tower_slot_idx === selectedTowerIdx);
      if (t) {
        const cx = 0.5 + t.col * step;
        const cy = 0.5 + t.row * step;
        out += svgCircle(cx, cy, (t.range || 100) / 100.0, "rgba(245,196,81,0.9)", "rgba(245,196,81,0.08)");
        if (AURA_UNITS.has(t.unit_type)) {
          out += svgCircle(cx, cy, 1.15, "rgba(245,196,81,0.85)", "rgba(245,196,81,0.08)", "0.14 0.10");
        }
      }
    }
    return out;
  };
  staticSvgHtml = drawStaticRanges();
  svg.innerHTML = staticSvgHtml;

  const frag = document.createDocumentFragment();
  frag.appendChild(svg);

  for (const t of towers) {
    const box = document.createElement("div");
    box.className = "tower-box";
    box.style.left = `${(t.col * step / 9.0) * 100}%`;
    box.style.top = `${(t.row * step / 14.0) * 100}%`;
    box.style.width = `${(1.0 / 9.0) * 100}%`;
    box.style.height = `${(1.0 / 14.0) * 100}%`;

    const inner = document.createElement("div");
    inner.className = "tower-inner " + (t.is_melee ? "melee" : "ranged");
    if (interactive && selectedTowerIdx === t.tower_slot_idx) inner.classList.add("selected");
    const upgMark = (interactive && t.legal_upgrades && t.legal_upgrades.length > 0)
      ? '<span class="upg-dot">↑</span>' : '';
    inner.innerHTML = `${upgMark}<span>${t.short}</span><span class="sub-val">${t.value}</span>`;
    const gx = (0.5 + t.col * step).toFixed(1);
    const gz = (13.5 - t.row * step).toFixed(1);
    const rngTiles = ((t.range || 100) / 100.0).toFixed(2);
    box.title = `${t.name} @ (${gx}, ${gz}) | val ${t.value}\nHP ${Math.round(t.hp)} | DPS ${t.dps.toFixed(1)} | ${t.attack_type}/${t.armor_type} | Range ${rngTiles} tiles` +
      (t.buffs && t.buffs.length ? `\nBuffs: ${t.buffs.join(", ")}` : "");
    if (interactive) {
      box.onmouseenter = () => {
        if (!inBuildMode) svg.innerHTML = drawStaticRanges(t);
      };
      box.onmouseleave = () => {
        if (!inBuildMode) svg.innerHTML = staticSvgHtml;
      };
      box.onclick = (ev) => {
        ev.stopPropagation();
        selectedFighterIdx = null;
        selectedTowerIdx = (selectedTowerIdx === t.tower_slot_idx) ? null : t.tower_slot_idx;
        render();
      };
    }
    box.appendChild(inner);
    frag.appendChild(box);
  }

  let ghost = null;
  let ghostInner = null;
  if (inBuildMode) {
    ghost = document.createElement("div");
    ghost.className = "build-ghost";
    ghost.style.width = `${(1.0 / 9.0) * 100}%`;
    ghost.style.height = `${(1.0 / 14.0) * 100}%`;
    ghostInner = document.createElement("div");
    ghostInner.className = "build-ghost-inner";
    ghost.appendChild(ghostInner);
    frag.appendChild(ghost);
  }
  el.appendChild(frag);

  if (inBuildMode && ghost && ghostInner) {
    const selRoll = S.self.rolls.find(r => r.fighter_idx === selectedFighterIdx);
    const selRangeTiles = selRoll ? ((selRoll.range || 100) / 100.0) : 1.0;
    const selIsAura = selRoll ? AURA_UNITS.has(selRoll.id) : false;
    const snapFromEvent = (ev) => {
      const rect = el.getBoundingClientRect();
      const fx = ((ev.clientX - rect.left) / rect.width) * 9.0;
      const fy = ((ev.clientY - rect.top) / rect.height) * 14.0;
      const c = Math.max(0, Math.min(cols - 1, Math.round((fx - 0.5) / step)));
      const r = Math.max(0, Math.min(rows - 1, Math.round((fy - 0.5) / step)));
      return { r, c, idx: r * cols + c };
    };
    el.onmousemove = (ev) => {
      const { r, c, idx } = snapFromEvent(ev);
      const ok = Boolean(legalCells[idx]);
      const halfOff = isHalf && (r % 2 === 1 || c % 2 === 1);
      ghost.style.display = "block";
      ghost.style.left = `${(c * step / 9.0) * 100}%`;
      ghost.style.top = `${(r * step / 14.0) * 100}%`;
      ghostInner.className = "build-ghost-inner" + (!ok ? " illegal" : (halfOff ? " half-off" : ""));
      const gx = (0.5 + c * step).toFixed(1);
      const gz = (13.5 - r * step).toFixed(1);
      ghostInner.innerHTML = `<span>${selRoll ? selRoll.short : "Build"}</span><span style="font-size:8px;">${gx},${gz}</span>`;

      const cx = 0.5 + c * step;
      const cy = 0.5 + r * step;
      const stroke = !ok ? "rgba(242,95,92,0.85)" : (halfOff ? "rgba(72,209,240,0.9)" : "rgba(61,220,132,0.9)");
      const fill = !ok ? "rgba(242,95,92,0.08)" : "rgba(61,220,132,0.08)";
      let extraSvg = svgCircle(cx, cy, selRangeTiles, stroke, fill, "0.22 0.14");
      if (selIsAura) {
        extraSvg += svgCircle(cx, cy, 1.15, "rgba(245,196,81,0.95)", "rgba(245,196,81,0.12)", "0.14 0.10");
      }
      svg.innerHTML = staticSvgHtml + extraSvg;
    };
    el.onmouseleave = () => {
      ghost.style.display = "none";
      svg.innerHTML = staticSvgHtml;
    };
    el.onclick = (ev) => {
      const { idx } = snapFromEvent(ev);
      if (legalCells[idx]) {
        doAction(2, selectedFighterIdx, idx);
      } else {
        showToast("Blocked — overlaps an existing 1×1 fighter");
      }
    };
  } else {
    el.onmousemove = null;
    el.onmouseleave = null;
    el.onclick = null;
  }
}

function render() {
  if (!S) return;
  document.getElementById("wave-pill").textContent = `Wave ${S.wave} / ${S.max_waves}`;
  const phEl = document.getElementById("phase-pill");
  const isPre = S.phase === "Build" && S.remaining_ms <= 1500 && S.wave > 1;
  phEl.textContent = S.done ? "Game Over" : (isPre ? "Pre-Spawn" : S.phase);
  phEl.className = "badge " + (S.done ? "phase-over" : (S.phase === "Combat" ? "phase-combat" : "phase-build"));
  document.getElementById("ckpt-lbl").textContent = `${S.ckpt_name} (${S.grid_rows}×${S.grid_cols})`;
  document.getElementById("inp-seed").value = S.seed;
  document.getElementById("sel-ally").value = S.ally_bot;
  document.getElementById("sel-enemy").value = S.enemy_bot;

  const wk = S.west_king || { hp: 1, max_hp: 1 };
  const ek = S.east_king || { hp: 1, max_hp: 1 };
  const wPct = Math.max(0, Math.min(100, 100 * wk.hp / Math.max(1, wk.max_hp)));
  const ePct = Math.max(0, Math.min(100, 100 * ek.hp / Math.max(1, ek.max_hp)));
  document.getElementById("wk-hp").textContent = `${wPct.toFixed(1)}% (A${wk.attack_stacks||0}/S${wk.spell_stacks||0}/R${wk.regen_stacks||0})`;
  document.getElementById("ek-hp").textContent = `${ePct.toFixed(1)}% (A${ek.attack_stacks||0}/S${ek.spell_stacks||0}/R${ek.regen_stacks||0})`;
  document.getElementById("wk-bar").style.width = `${wPct}%`;
  document.getElementById("ek-bar").style.width = `${ePct}%`;

  // Game Over banner
  const goEl = document.getElementById("gameover-banner");
  if (S.done) {
    goEl.style.display = "block";
    const headline = S.human_won ? "VICTORY! You beat the NN bots!" : (S.winner === "draw" ? "DRAW!" : "DEFEAT — The NN bots took West King!");
    goEl.innerHTML = `<h3>${headline} (Ended Wave ${S.wave})</h3>
      <div style="font-size:12px;color:var(--text);">
        Match trace auto-saved to <code>${S.trace_saved_path || "runs/human_games/"}</code> (${S.human_action_count} actions recorded).
        Click <strong>Random Seed</strong> above to play again!
      </div>`;
  } else {
    goEl.style.display = "none";
  }

  // Draft Mastermind / Wave 11 Spell banner
  const drEl = document.getElementById("draft-banner");
  if (!S.done && S.legal.variants && S.legal.variants.length > 0) {
    drEl.style.display = "block";
    drEl.innerHTML = `<h3>Choose Your Mastermind (Wave 1)</h3><div class="chip-row">` +
      S.legal.variants.map(v => `<button class="btn-gold" onclick="doAction(1, ${v.variant_idx}, 0)">${v.name}</button>`).join("") +
      `</div>`;
  } else if (!S.done && S.legal.spells && S.legal.spells.length > 0) {
    drEl.style.display = "block";
    drEl.innerHTML = `<h3>Choose Your Wave 11 Legion Spell</h3><div class="chip-row">` +
      S.legal.spells.map(sp => `<button class="btn-cyan" onclick="doAction(10, ${sp.spell_idx}, 0)">${sp.name}</button>`).join("") +
      `</div>`;
  } else {
    drEl.style.display = "none";
  }

  // Live Combat 4-Lane HUD Banner & Wave Info Banner
  const cbEl = document.getElementById("combat-banner");
  const wbEl = document.getElementById("wave-banner");
  const wDesc = WAVE_INFO[S.wave] || `Wave ${S.wave}`;
  if (!S.done && isCombatLikePhase(S.phase)) {
    const lc = S.live_combat || {};
    const lanes = [
      { id: "1", title: "Your Lane (S1)" },
      { id: "2", title: "Ally Lane (S2)" },
      { id: "5", title: "Enemy 5 (S5)" },
      { id: "6", title: "Enemy 6 (S6)" },
    ];
    const cards = lanes.map(ln => {
      const v = lc[ln.id] || lc[Number(ln.id)];
      if (!v) {
        return `<div class="lc-card"><div class="lc-hdr"><span>${ln.title}</span><span style="color:var(--green);">Cleared / Done</span></div></div>`;
      }
      const fHp = Math.round(100 * v.fighter_hp_frac);
      const cHp = Math.round(100 * v.creep_hp_frac);
      const fAl = Math.round(100 * v.fighter_alive_frac);
      const cAl = Math.round(100 * v.creep_alive_frac);
      return `<div class="lc-card">
        <div class="lc-hdr"><span>${ln.title}</span><span style="color:var(--muted);">${fAl}% vs ${cAl}% alive</span></div>
        <div class="lc-bar-row"><span style="width:42px;color:var(--blue);">Def ${fHp}%</span><div class="bar-track"><div class="bar-fill-w" style="width:${fHp}%"></div></div></div>
        <div class="lc-bar-row"><span style="width:42px;color:var(--red);">Wav ${cHp}%</span><div class="bar-track"><div class="bar-fill-e" style="width:${cHp}%"></div></div></div>
      </div>`;
    }).join("");
    const stepSec = Math.round((S.combat_interval_ms || 2000) / 1000);
    const statusTxt = combatPaused
      ? `COMBAT PAUSED — Wave ${S.wave}: ${wDesc}`
      : `LIVE COMBAT — Wave ${S.wave}: ${wDesc} (~${(combatTickCount + 1) * stepSec}s)`;
    const subTxt = combatPaused
      ? `Paused. Click Resume (Space) to continue playing out the wave, or Skip to Build (F).`
      : `Playing out automatically — you can still train Workers or queue Mercs mid-wave (King upgrades are Build-phase only).`;
    const pauseBtnLbl = combatPaused ? "Resume (Space)" : "Pause (Space)";
    cbEl.style.display = "block";
    cbEl.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <div><strong style="color:var(--red);">${statusTxt}</strong>
      <div style="font-size:11px;color:var(--muted);margin-top:2px;">${subTxt}</div></div>
      <div style="display:flex;gap:6px;">
        <button class="btn-ready" onclick="toggleCombatPause()">${pauseBtnLbl}</button>
        <button class="btn-skip" onclick="api('/api/skip_combat',{})">Skip to Build (F)</button>
      </div>
    </div><div class="combat-grid">${cards}</div>`;
    wbEl.style.display = "none";
  } else {
    cbEl.style.display = "none";
    wbEl.style.display = "flex";
    const lastW = (S.wave_snapshots && S.wave_snapshots.length) ? S.wave_snapshots[S.wave_snapshots.length - 1] : null;
    const preNote = isPre
      ? `<span style="color:var(--gold);font-weight:700;">PRE-SPAWN (1s left): Spend newly gathered mythium/gold, then press Space to start Wave ${S.wave} combat!</span>`
      : `<span><strong>Wave ${S.wave}:</strong> ${wDesc} <span style="color:var(--muted);">(Rec value: ${S.wave_rec_value})</span></span>`;
    const lastNote = lastW
      ? `<span style="color:var(--muted);">Last W${lastW.wave}: You <strong style="color:${lastW.self_leak>0?'var(--red)':'var(--green)'}">${lastW.self_leak}% leak</strong> | Ally ${lastW.ally_leak}% | Opp ${lastW.enemy5_leak}%/${lastW.enemy6_leak}% | Sent→You: <strong style="color:var(--myth)">${lastW.sent_to_self}</strong></span>`
      : `<span style="color:var(--muted);">Pick a Mastermind, place fighters on full or half tiles, then press Space.</span>`;
    wbEl.innerHTML = `${preNote}${lastNote}`;
  }

  // Validate selections
  const selfRollLegal = new Set(S.self.rolls.filter(r => r.legal).map(r => r.fighter_idx));
  if (selectedFighterIdx !== null && !selfRollLegal.has(selectedFighterIdx)) {
    selectedFighterIdx = null;
  }
  if (selectedTowerIdx !== null && !S.self.towers.some(t => t.tower_slot_idx === selectedTowerIdx)) {
    selectedTowerIdx = null;
  }

  // Self board
  renderGrid("self-grid", S.grid_rows, S.grid_cols, S.self.towers, S.legal.build_cells, true);
  const selRoll = S.self.rolls.find(r => r.fighter_idx === selectedFighterIdx);
  document.getElementById("self-hint").textContent = selRoll
    ? `Click any green tile to build ${selRoll.name} (${selRoll.gold_cost}g)`
    : "Select a roll (1–6) to build, or click a placed tower";

  // Right board (Ally / Enemy 5 / Enemy 6)
  let rTowers = [];
  let rMeta = "";
  if (rightTab === "ally" && S.ally) {
    rTowers = S.ally.towers;
    rMeta = `Gold ${S.ally.gold} | Myth ${S.ally.mythium} | Wrk ${S.ally.workers} | Val ${S.ally.value}` +
      (S.ally.variant ? ` | ${S.ally.variant}` : "");
  } else {
    const slotNum = rightTab === "e5" ? 5 : 6;
    const en = (S.enemies || []).find(e => e.slot === slotNum);
    if (en) {
      rTowers = en.towers;
      rMeta = `Revealed Val ${en.revealed_fighter_value}` + (en.variant ? ` | ${en.variant}` : "") +
        (en.spell ? ` | ${en.spell}` : "");
    }
  }
  renderGrid("right-grid", S.grid_rows, S.grid_cols, rTowers, null, false);
  document.getElementById("right-meta").textContent = rMeta;
  document.querySelectorAll(".tab").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.tab === rightTab);
  });

  // Tower action bar
  const tbar = document.getElementById("tower-bar");
  const selTower = S.self.towers.find(t => t.tower_slot_idx === selectedTowerIdx);
  if (selTower && !S.done) {
    tbar.classList.add("visible");
    let html = `<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
      <div><strong>${selTower.name}</strong> (r${selTower.row}, c${selTower.col}) — Val ${selTower.value} | HP ${Math.round(selTower.hp)} | DPS ${selTower.dps.toFixed(1)} | ${selTower.attack_type}/${selTower.armor_type}</div>
      <div class="chip-row">`;
    for (const u of (selTower.legal_upgrades || [])) {
      html += `<button class="btn-gold" onclick="doAction(3, ${selTower.tower_slot_idx}, ${u.fighter_idx})">Upgrade → ${u.name} (${u.cost}g)</button>`;
    }
    for (const ab of (selTower.legal_abilities || [])) {
      const cStr = ab.gold_cost ? ` (${ab.gold_cost}g)` : "";
      html += `<button class="btn-cyan" onclick="doAction(9, ${selTower.tower_slot_idx}, ${ab.ability_idx})">${ab.name}${cStr}</button>`;
    }
    if (selTower.can_champion) {
      html += `<button class="btn-cyan" onclick="doAction(11, ${selTower.tower_slot_idx}, 0)">Place Champion</button>`;
    }
    if (selTower.can_downgrade) {
      html += `<button class="btn-skip" onclick="doAction(5, ${selTower.tower_slot_idx}, 0)">Undo Upgrade</button>`;
    }
    if (selTower.can_sell) {
      html += `<button class="btn-warn" onclick="doAction(4, ${selTower.tower_slot_idx}, 0)">Sell</button>`;
    } else {
      html += `<button class="btn-warn" disabled>Sell</button>`;
    }
    html += `<button onclick="selectedTowerIdx=null;render();">Close</button></div></div>`;
    tbar.innerHTML = html;
  } else {
    tbar.classList.remove("visible");
    tbar.innerHTML = "";
  }

  // Economy bar
  document.getElementById("st-gold").textContent = S.self.gold;
  document.getElementById("st-myth").textContent = S.self.mythium;
  document.getElementById("st-wrk").textContent = S.self.workers + (S.self.training_queue_len ? ` (+${S.self.training_queue_len})` : "");
  document.getElementById("st-inc").textContent = S.self.income;
  const valEl = document.getElementById("st-val");
  valEl.textContent = `${S.self.value} / ${S.wave_rec_value}`;
  valEl.style.color = S.self.value >= S.wave_rec_value ? "var(--green)" : "var(--red)";
  document.getElementById("st-mm").textContent = (S.self.variant || "—") + (S.self.spell ? ` + ${S.self.spell}` : "");

  document.getElementById("btn-worker").disabled = !S.legal.can_train_worker;
  document.getElementById("btn-reroll").disabled = !S.legal.can_reroll;
  document.getElementById("btn-redraw").style.display = S.legal.can_redraw ? "inline-block" : "none";
  document.getElementById("btn-moneylend").style.display = S.legal.can_moneylender ? "inline-block" : "none";
  document.getElementById("btn-skip").style.display = (!S.done && isCombatLikePhase(S.phase)) ? "inline-block" : "none";
  document.getElementById("btn-ready").disabled = (!isCombatLikePhase(S.phase)) && !S.legal.can_pass;
  document.getElementById("btn-ready").textContent =
    isCombatLikePhase(S.phase)
      ? (combatPaused ? "Resume Combat (Space)" : "Pause Combat (Space)")
      : (isPre ? `START WAVE ${S.wave} (Space)` : "READY / END BUILD (Space)");

  // Rolls
  const qm = (S.self.queued_mercs || []).map(m => `${m.count}x ${m.name}`).join(", ");
  document.getElementById("queued-mercs").textContent = qm ? `Queued sends: ${qm}` : "";
  const rEl = document.getElementById("rolls-grid");
  rEl.innerHTML = S.self.rolls.map((r, idx) => {
    const cls = ["roll-card", selectedFighterIdx === r.fighter_idx ? "sel" : "", r.legal ? "" : "disabled"].join(" ");
    return `<button class="${cls}" ${r.legal ? "" : "disabled"} onclick="selectRoll(${r.fighter_idx})">
      <div class="roll-top"><span>[${idx+1}] ${r.name}</span><span style="color:var(--gold);">${r.gold_cost}g</span></div>
      <div class="roll-sub">${r.is_melee ? "Melee" : "Ranged"} | ${r.attack_type}/${r.armor_type} | HP ${Math.round(r.hp)}</div>
    </button>`;
  }).join("");

  // Auto-Income toggle button
  const aiBtn = document.getElementById("btn-autoinc");
  if (aiBtn) {
    aiBtn.textContent = S.auto_income ? "Auto-Income: ON" : "Auto-Income: OFF";
    aiBtn.className = S.auto_income ? "btn-ready" : "";
  }

  // King buttons (Build-phase only in real Legion TD 2)
  const kingTip = S.phase === "Combat" ? ' title="King upgrades can only be purchased during the Build phase"' : "";
  document.getElementById("king-btns").innerHTML = (S.legal.king || []).map(k => {
    const shortLbl = k.label.replace("Upgrade King ", "King ");
    return `<button class="btn-cyan" style="padding:3px 7px;font-size:11px;" ${k.legal ? "" : "disabled"}${kingTip} onclick="doAction(8, ${k.king_idx}, 0)">${shortLbl}</button>`;
  }).join("");

  // Mercs
  document.getElementById("merc-grid").innerHTML = (S.legal.mercs || []).map(m =>
    `<button class="merc-btn ${m.legal ? "affordable" : ""}" ${m.legal ? "" : "disabled"}
       title="${m.name}: ${m.mythium_cost} mythium (+${m.income_bonus} inc) | ${m.attack_type}/${m.armor_type}"
       onclick="doAction(7, ${m.merc_idx}, 0)">${m.name} (${m.mythium_cost})</button>`
  ).join("");

  // Advisor
  const advCard = document.getElementById("advisor-card");
  if (S.advisor) {
    advCard.style.display = "block";
    document.getElementById("adv-wp").textContent = `${(100 * S.advisor.win_prob).toFixed(1)}% Win`;
    document.getElementById("adv-rec").textContent = `Top NN pick: ${S.advisor.recommended.label}`;
    document.getElementById("adv-probs").innerHTML = S.advisor.top_action_types
      .map(a => `${a.label}: <strong>${(100 * a.prob).toFixed(1)}%</strong>`).join(" &middot; ");
  } else {
    advCard.style.display = "none";
  }

  // Live combat indicator
  const lc = S.live_combat || {};
  const lcSelf = lc["1"] || lc[1];
  document.getElementById("live-combat-lbl").textContent = lcSelf
    ? `Live: You ${Math.round(100*lcSelf.fighter_hp_frac)}% HP vs Wave ${Math.round(100*lcSelf.creep_hp_frac)}%`
    : "";

  // Wave history table
  document.getElementById("hist-body").innerHTML = (S.wave_snapshots || []).slice().reverse().map(w =>
    `<tr>
      <td>W${w.wave}</td>
      <td style="color:${w.self_leak>0?'var(--red)':'var(--green)'}">${w.self_leak}%</td>
      <td style="color:${w.ally_leak>0?'var(--red)':'var(--green)'}">${w.ally_leak}%</td>
      <td>${w.enemy5_leak}/${w.enemy6_leak}%</td>
      <td style="color:var(--green)">${w.self_workers}</td>
      <td>${w.self_value}</td>
    </tr>`
  ).join("");

  // Event log
  const logEl = document.getElementById("event-log");
  logEl.innerHTML = (S.recent_events || []).slice().reverse()
    .map(line => `<div class="log-line">${line}</div>`).join("");
}

function selectRoll(fidx) {
  selectedTowerIdx = null;
  selectedFighterIdx = (selectedFighterIdx === fidx) ? null : fidx;
  render();
}

document.querySelectorAll(".tab").forEach(btn => {
  btn.onclick = () => { rightTab = btn.dataset.tab; render(); };
});
document.getElementById("btn-worker").onclick = () => doAction(6, 0, 0);
document.getElementById("btn-reroll").onclick = () => doAction(12, 0, 0);
document.getElementById("btn-redraw").onclick = () => doAction(12, 1, 0);
document.getElementById("btn-moneylend").onclick = () => doAction(13, 0, 0);
document.getElementById("btn-ready").onclick = () => {
  if (S && isCombatLikePhase(S.phase)) toggleCombatPause();
  else doAction(0, 0, 0);
};
document.getElementById("btn-skip").onclick = () => api("/api/skip_combat", {});
document.getElementById("btn-autoinc").onclick = () => {
  if (!S || busy) return;
  api("/api/auto_income", { enabled: !S.auto_income });
};
document.getElementById("chk-advisor").onchange = () => api("/api/state");
document.getElementById("chk-ranges").onchange = () => render();
document.getElementById("btn-new").onclick = () => {
  selectedFighterIdx = null; selectedTowerIdx = null;
  api("/api/new_game", {
    seed: Number(document.getElementById("inp-seed").value || 4242),
    ally_bot: document.getElementById("sel-ally").value,
    enemy_bot: document.getElementById("sel-enemy").value,
  });
};
document.getElementById("btn-rand").onclick = () => {
  selectedFighterIdx = null; selectedTowerIdx = null;
  const s = Math.floor(1000 + Math.random() * 90000);
  api("/api/new_game", {
    seed: s,
    ally_bot: document.getElementById("sel-ally").value,
    enemy_bot: document.getElementById("sel-enemy").value,
  });
};

window.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
  if (!S || S.done || busy) return;
  if (e.code === "Space") {
    e.preventDefault();
    if (isCombatLikePhase(S.phase)) toggleCombatPause();
    else if (S.legal.can_pass) doAction(0, 0, 0);
  }
  else if (e.key === "w" || e.key === "W") { if (S.legal.can_train_worker) doAction(6, 0, 0); }
  else if (e.key === "a" || e.key === "A") { api("/api/auto_income", { enabled: !S.auto_income }); }
  else if (e.key === "f" || e.key === "F") { if (isCombatLikePhase(S.phase)) api("/api/skip_combat", {}); }
  else if (e.key === "Escape") { selectedFighterIdx = null; selectedTowerIdx = null; render(); }
  else if (e.key >= "1" && e.key <= "6") {
    const r = S.self.rolls[Number(e.key) - 1];
    if (r && r.legal) selectRoll(r.fighter_idx);
  }
});

api("/api/state");
</script>
</body>
</html>
"""


def make_handler(session: HumanArenaSession) -> type[BaseHTTPRequestHandler]:
    class ArenaHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # Keep terminal output quiet while playing.

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def _want_advisor(self, parsed: Any) -> bool:
            qs = parse_qs(parsed.query)
            return qs.get("advisor", ["0"])[0] in ("1", "true", "True")

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                raw = ARENA_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/state":
                self._send_json(
                    HTTPStatus.OK,
                    session.state_payload(include_advisor=self._want_advisor(parsed)),
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            adv = self._want_advisor(parsed)
            try:
                body = self._read_json()
                if parsed.path == "/api/action":
                    payload = session.apply_human_action(
                        int(body.get("atype", 0)),
                        int(body.get("arg0", 0)),
                        int(body.get("arg1", 0)),
                        skip_combat=bool(body.get("skip_combat", False)),
                        include_advisor=adv,
                    )
                    self._send_json(HTTPStatus.OK, payload)
                    return
                if parsed.path == "/api/skip_combat":
                    payload = session.skip_to_next_build(include_advisor=adv)
                    self._send_json(HTTPStatus.OK, payload)
                    return
                if parsed.path == "/api/auto_income":
                    payload = session.set_auto_income(
                        bool(body.get("enabled", False)),
                        include_advisor=adv,
                    )
                    self._send_json(HTTPStatus.OK, payload)
                    return
                if parsed.path == "/api/new_game":
                    seed = body.get("seed")
                    if seed is None:
                        seed = random.randint(1000, 99999)
                    payload = session.new_game(
                        seed=int(seed),
                        ally_bot=body.get("ally_bot"),
                        enemy_bot=body.get("enemy_bot"),
                    )
                    self._send_json(HTTPStatus.OK, payload)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return ArenaHandler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--ckpt", required=True, help="Trained policy checkpoint (.pt)")
    p.add_argument("--mode", choices=["1v1", "2v2"], default="2v2")
    p.add_argument("--ally", choices=["nn", "platinum", "gold", "heuristic"], default="nn")
    p.add_argument("--enemy", choices=["nn", "platinum", "gold", "heuristic"], default="nn")
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--max-waves", type=int, default=21)
    p.add_argument("--deterministic", action="store_true", default=False)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--device", default="auto")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--record-dir", default="runs/human_games")
    args = p.parse_args()

    session = HumanArenaSession(
        ArenaConfig(
            map_dir=args.map,
            ckpt_path=args.ckpt,
            mode=args.mode,
            ally_bot=args.ally,
            enemy_bot=args.enemy,
            seed=args.seed,
            max_waves=args.max_waves,
            deterministic=args.deterministic,
            temperature=args.temperature,
            device=args.device,
            record_dir=args.record_dir,
        )
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(session))
    print(
        f"LTD2 RL Playable Arena running at http://{args.host}:{args.port} "
        f"(ckpt={args.ckpt}, mode={args.mode}, ally={args.ally}, enemy={args.enemy}, seed={args.seed})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
