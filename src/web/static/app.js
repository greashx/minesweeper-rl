"use strict";

const PRESETS = {
  "6x6": { rows: 6, cols: 6, mines: 5 },
  "9x9": { rows: 9, cols: 9, mines: 10 },
  "16x16": { rows: 16, cols: 16, mines: 40 },
  "16x30": { rows: 16, cols: 30, mines: 99 },
};

const SPRITES = {
  mine: `<svg class="pixel-sprite tile-mine-svg" viewBox="0 0 16 16" aria-hidden="true" shape-rendering="crispEdges">
    <rect x="7" y="1" width="2" height="14" fill="#000"/>
    <rect x="1" y="7" width="14" height="2" fill="#000"/>
    <rect x="3" y="3" width="2" height="2" fill="#000"/>
    <rect x="11" y="3" width="2" height="2" fill="#000"/>
    <rect x="3" y="11" width="2" height="2" fill="#000"/>
    <rect x="11" y="11" width="2" height="2" fill="#000"/>
    <rect x="4" y="4" width="8" height="8" fill="#000"/>
    <rect x="5" y="3" width="6" height="10" fill="#000"/>
    <rect x="3" y="5" width="10" height="6" fill="#000"/>
    <rect x="5" y="5" width="2" height="2" fill="#fff"/>
  </svg>`,
  wrongFlag: `<svg class="pixel-sprite tile-mine-svg" viewBox="0 0 16 16" aria-hidden="true" shape-rendering="crispEdges">
    <rect x="7" y="1" width="2" height="14" fill="#000"/>
    <rect x="1" y="7" width="14" height="2" fill="#000"/>
    <rect x="4" y="4" width="8" height="8" fill="#000"/>
    <rect x="5" y="3" width="6" height="10" fill="#000"/>
    <rect x="3" y="5" width="10" height="6" fill="#000"/>
    <rect x="5" y="5" width="2" height="2" fill="#fff"/>
    <path d="M2 2h2v2h2v2h4V4h2V2h2v2h-2v2h-2v4h2v2h2v2h-2v-2h-2v-2H6v2H4v2H2v-2h2v-2h2V6H4V4H2V2z" fill="#ff0000"/>
  </svg>`,
  flag: `<svg class="pixel-sprite tile-flag-svg" viewBox="0 0 16 16" aria-hidden="true" shape-rendering="crispEdges">
    <rect x="6" y="2" width="2" height="1" fill="#ff0000"/>
    <rect x="4" y="3" width="4" height="1" fill="#ff0000"/>
    <rect x="3" y="4" width="5" height="2" fill="#ff0000"/>
    <rect x="5" y="6" width="3" height="1" fill="#ff0000"/>
    <rect x="7" y="7" width="1" height="3" fill="#000"/>
    <rect x="5" y="10" width="6" height="2" fill="#000"/>
    <rect x="3" y="12" width="10" height="2" fill="#000"/>
  </svg>`,
  smileyHappy: `<svg class="pixel-sprite smiley-svg" viewBox="0 0 24 24" aria-hidden="true" shape-rendering="crispEdges">
    <rect x="8" y="3" width="8" height="18" fill="#000"/>
    <rect x="6" y="4" width="12" height="16" fill="#000"/>
    <rect x="4" y="6" width="16" height="12" fill="#000"/>
    <rect x="3" y="8" width="18" height="8" fill="#000"/>
    <rect x="8" y="4" width="8" height="16" fill="#ffff00"/>
    <rect x="6" y="5" width="12" height="14" fill="#ffff00"/>
    <rect x="5" y="6" width="14" height="12" fill="#ffff00"/>
    <rect x="4" y="8" width="16" height="8" fill="#ffff00"/>
    <rect x="8" y="8" width="2" height="2" fill="#000"/>
    <rect x="14" y="8" width="2" height="2" fill="#000"/>
    <rect x="7" y="13" width="2" height="2" fill="#000"/>
    <rect x="15" y="13" width="2" height="2" fill="#000"/>
    <rect x="9" y="15" width="6" height="1" fill="#000"/>
  </svg>`,
  smileyTense: `<svg class="pixel-sprite smiley-svg" viewBox="0 0 24 24" aria-hidden="true" shape-rendering="crispEdges">
    <rect x="8" y="3" width="8" height="18" fill="#000"/>
    <rect x="6" y="4" width="12" height="16" fill="#000"/>
    <rect x="4" y="6" width="16" height="12" fill="#000"/>
    <rect x="3" y="8" width="18" height="8" fill="#000"/>
    <rect x="8" y="4" width="8" height="16" fill="#ffff00"/>
    <rect x="6" y="5" width="12" height="14" fill="#ffff00"/>
    <rect x="5" y="6" width="14" height="12" fill="#ffff00"/>
    <rect x="4" y="8" width="16" height="8" fill="#ffff00"/>
    <rect x="8" y="8" width="2" height="2" fill="#000"/>
    <rect x="14" y="8" width="2" height="2" fill="#000"/>
    <rect x="10" y="13" width="4" height="4" fill="#000"/>
    <rect x="11" y="14" width="2" height="2" fill="#ffff00"/>
  </svg>`,
  smileyCool: `<svg class="pixel-sprite smiley-svg" viewBox="0 0 24 24" aria-hidden="true" shape-rendering="crispEdges">
    <rect x="8" y="3" width="8" height="18" fill="#000"/>
    <rect x="6" y="4" width="12" height="16" fill="#000"/>
    <rect x="4" y="6" width="16" height="12" fill="#000"/>
    <rect x="3" y="8" width="18" height="8" fill="#000"/>
    <rect x="8" y="4" width="8" height="16" fill="#ffff00"/>
    <rect x="6" y="5" width="12" height="14" fill="#ffff00"/>
    <rect x="5" y="6" width="14" height="12" fill="#ffff00"/>
    <rect x="4" y="8" width="16" height="8" fill="#ffff00"/>
    <rect x="5" y="8" width="14" height="1" fill="#000"/>
    <rect x="6" y="9" width="5" height="3" fill="#000"/>
    <rect x="13" y="9" width="5" height="3" fill="#000"/>
    <rect x="7" y="9" width="1" height="1" fill="#fff"/>
    <rect x="14" y="9" width="1" height="1" fill="#fff"/>
    <rect x="8" y="14" width="1" height="1" fill="#000"/>
    <rect x="15" y="14" width="1" height="1" fill="#000"/>
    <rect x="9" y="15" width="6" height="1" fill="#000"/>
  </svg>`,
  smileyDead: `<svg class="pixel-sprite smiley-svg" viewBox="0 0 24 24" aria-hidden="true" shape-rendering="crispEdges">
    <rect x="8" y="3" width="8" height="18" fill="#000"/>
    <rect x="6" y="4" width="12" height="16" fill="#000"/>
    <rect x="4" y="6" width="16" height="12" fill="#000"/>
    <rect x="3" y="8" width="18" height="8" fill="#000"/>
    <rect x="8" y="4" width="8" height="16" fill="#ffff00"/>
    <rect x="6" y="5" width="12" height="14" fill="#ffff00"/>
    <rect x="5" y="6" width="14" height="12" fill="#ffff00"/>
    <rect x="4" y="8" width="16" height="8" fill="#ffff00"/>
    <rect x="7" y="8" width="1" height="1" fill="#000"/>
    <rect x="9" y="8" width="1" height="1" fill="#000"/>
    <rect x="8" y="9" width="1" height="1" fill="#000"/>
    <rect x="7" y="10" width="1" height="1" fill="#000"/>
    <rect x="9" y="10" width="1" height="1" fill="#000"/>
    <rect x="14" y="8" width="1" height="1" fill="#000"/>
    <rect x="16" y="8" width="1" height="1" fill="#000"/>
    <rect x="15" y="9" width="1" height="1" fill="#000"/>
    <rect x="14" y="10" width="1" height="1" fill="#000"/>
    <rect x="16" y="10" width="1" height="1" fill="#000"/>
    <rect x="9" y="14" width="6" height="1" fill="#000"/>
    <rect x="8" y="15" width="1" height="1" fill="#000"/>
    <rect x="15" y="15" width="1" height="1" fill="#000"/>
  </svg>`,
};

const LED_SEGMENTS = {
  "0": [1, 1, 1, 1, 1, 1, 0],
  "1": [0, 1, 1, 0, 0, 0, 0],
  "2": [1, 1, 0, 1, 1, 0, 1],
  "3": [1, 1, 1, 1, 0, 0, 1],
  "4": [0, 1, 1, 0, 0, 1, 1],
  "5": [1, 0, 1, 1, 0, 1, 1],
  "6": [1, 0, 1, 1, 1, 1, 1],
  "7": [1, 1, 1, 0, 0, 0, 0],
  "8": [1, 1, 1, 1, 1, 1, 1],
  "9": [1, 1, 1, 1, 0, 1, 1],
  "-": [0, 0, 0, 0, 0, 0, 1],
};

const LED_POLYGONS = [
  "2,1 11,1 9,3 4,3",      // a (top)
  "11,2 12,3 12,10 11,11 10,10 10,3", // b (top-right)
  "11,12 12,13 12,20 11,21 10,20 10,13", // c (bottom-right)
  "4,20 9,20 11,22 2,22",   // d (bottom)
  "2,12 3,13 3,20 2,21 1,20 1,13", // e (bottom-left)
  "2,2 3,3 3,10 2,11 1,10 1,3", // f (top-left)
  "3,10.5 10,10.5 11,11.5 10,12.5 3,12.5 2,11.5", // g (middle)
];

const appState = {
  game: null,
  flags: new Set(),
  overlays: {
    heatmap: true,
    xray: false,
    top3: true,
  },
  isPlaying: false,
  isBusy: false,
  speed: 4,
  playTimer: null,
  bannerMessage: null,
  bannerIsError: false,
};

const dom = {
  modelSelect: document.getElementById("model-select"),
  btnRefreshModels: document.getElementById("btn-refresh-models"),
  presetSelect: document.getElementById("preset-select"),
  seedInput: document.getElementById("seed-input"),
  btnPlay: document.getElementById("btn-play"),
  speedSlider: document.getElementById("speed-slider"),
  speedLabel: document.getElementById("speed-label"),
  btnStep: document.getElementById("btn-step"),
  btnUndo: document.getElementById("btn-undo"),
  btnNew: document.getElementById("btn-new"),
  btnFindLoss: document.getElementById("btn-find-loss"),
  toggleHeatmap: document.getElementById("toggle-heatmap"),
  toggleXray: document.getElementById("toggle-xray"),
  toggleTop3: document.getElementById("toggle-top3"),
  smileyBtn: document.getElementById("smiley-btn"),
  ledMines: document.getElementById("led-mines"),
  ledSteps: document.getElementById("led-steps"),
  boardGrid: document.getElementById("board-grid"),
  flagCountLabel: document.getElementById("flag-count-label"),
  titleModelBadge: document.getElementById("title-model-badge"),
  statusBanner: document.getElementById("status-banner"),
  hudStatus: document.getElementById("hud-status"),
  hudModel: document.getElementById("hud-model"),
  hudBoard: document.getElementById("hud-board"),
  hudStep: document.getElementById("hud-step"),
  hudReward: document.getElementById("hud-reward"),
  hudLastAction: document.getElementById("hud-last-action"),
  hudSafe: document.getElementById("hud-safe"),
  hudProgressBar: document.getElementById("hud-progress-bar"),
  fatalCallout: document.getElementById("fatal-callout"),
  fatalDetails: document.getElementById("fatal-details"),
  topKBody: document.getElementById("top-k-body"),
  tooltip: document.getElementById("tile-tooltip"),
};

function keyOf(r, c) {
  return `${r},${c}`;
}

function formatLed(value) {
  const clamped = Math.max(-99, Math.min(999, Math.trunc(value)));
  if (clamped < 0) {
    return "-" + String(Math.abs(clamped)).padStart(2, "0");
  }
  return String(clamped).padStart(3, "0");
}

function renderLedCounter(container, value) {
  const text = formatLed(value);
  container.setAttribute("aria-label", text);
  const digitsHtml = Array.from(text)
    .map((ch) => {
      const mask = LED_SEGMENTS[ch] || LED_SEGMENTS["0"];
      const polys = LED_POLYGONS.map(
        (pts, idx) =>
          `<polygon points="${pts}" fill="${mask[idx] ? "#ff0000" : "#440000"}"/>`
      ).join("");
      return `<svg class="led-digit" viewBox="0 0 13 23" aria-hidden="true">${polys}</svg>`;
    })
    .join("");
  container.innerHTML = digitsHtml;
}

function setSmiley(mood) {
  const key =
    mood === "won"
      ? "smileyCool"
      : mood === "lost"
        ? "smileyDead"
        : mood === "tense"
          ? "smileyTense"
          : "smileyHappy";
  dom.smileyBtn.innerHTML = SPRITES[key];
}

function setBanner(message, isError = false) {
  appState.bannerMessage = message;
  appState.bannerIsError = isError;
  if (!message) {
    dom.statusBanner.textContent = "";
    dom.statusBanner.classList.add("hidden");
    dom.statusBanner.classList.remove("error");
    return;
  }
  dom.statusBanner.textContent = message;
  dom.statusBanner.classList.remove("hidden");
  dom.statusBanner.classList.toggle("error", isError);
}

async function apiRequest(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data && data.detail ? data.detail : `HTTP ${res.status}`;
    throw new Error(detail);
  }
  return data;
}

function stopAutoPlay() {
  appState.isPlaying = false;
  if (appState.playTimer !== null) {
    clearTimeout(appState.playTimer);
    appState.playTimer = null;
  }
  updateControlStates();
}

function scheduleNextPlayTick() {
  if (!appState.isPlaying) {
    return;
  }
  if (!appState.game || appState.game.status !== "playing") {
    stopAutoPlay();
    return;
  }
  const delayMs = Math.max(40, Math.round(1000 / appState.speed));
  appState.playTimer = setTimeout(async () => {
    appState.playTimer = null;
    if (!appState.isPlaying) {
      return;
    }
    await handleStepAi(true);
    if (appState.isPlaying && appState.game && appState.game.status === "playing") {
      scheduleNextPlayTick();
    } else {
      stopAutoPlay();
    }
  }, delayMs);
}

function togglePlayPause() {
  if (appState.isPlaying) {
    stopAutoPlay();
    return;
  }
  if (!appState.game || appState.game.status !== "playing") {
    return;
  }
  appState.isPlaying = true;
  updateControlStates();
  scheduleNextPlayTick();
}

function pruneRevealedFlags(game) {
  for (const flagKey of Array.from(appState.flags)) {
    const [rStr, cStr] = flagKey.split(",");
    const r = Number(rStr);
    const c = Number(cStr);
    if (
      r < 0 ||
      r >= game.rows ||
      c < 0 ||
      c >= game.cols ||
      game.board[r][c] !== -1
    ) {
      appState.flags.delete(flagKey);
    }
  }
}

function applyGameState(game, { clearFlags = false } = {}) {
  appState.game = game;
  if (clearFlags) {
    appState.flags.clear();
  } else {
    pruneRevealedFlags(game);
  }
  if (game.status !== "playing" && appState.isPlaying) {
    stopAutoPlay();
  }
  renderAll();
}

function computeQBounds(game) {
  let minQ = Infinity;
  let maxQ = -Infinity;
  for (let r = 0; r < game.rows; r += 1) {
    for (let c = 0; c < game.cols; c += 1) {
      if (game.board[r][c] === -1 && game.action_mask[r][c] === 1) {
        const q = game.q_values[r][c];
        if (typeof q === "number" && Number.isFinite(q)) {
          if (q < minQ) minQ = q;
          if (q > maxQ) maxQ = q;
        }
      }
    }
  }
  if (!Number.isFinite(minQ)) {
    return { valid: false, minQ: 0, maxQ: 0 };
  }
  return { valid: true, minQ, maxQ };
}

function heatmapColorForScore(q, bounds) {
  if (!bounds.valid || typeof q !== "number" || !Number.isFinite(q)) {
    return null;
  }
  const span = bounds.maxQ - bounds.minQ;
  const t = span > 1e-6 ? (q - bounds.minQ) / span : 0.5;
  const clamped = Math.max(0, Math.min(1, t));
  // Red (0 deg) -> Yellow (60 deg) -> Green (120 deg)
  const hue = Math.round(clamped * 120);
  return `hsla(${hue}, 88%, 48%, 0.42)`;
}

function updateTileSizeVar(cols) {
  let size = 32;
  if (cols >= 24) {
    size = 22;
  } else if (cols >= 14) {
    size = 26;
  }
  dom.boardGrid.style.setProperty("--tile-size", `${size}px`);
  dom.boardGrid.classList.toggle("compact-tiles", size <= 24);
  dom.boardGrid.style.gridTemplateColumns = `repeat(${cols}, var(--tile-size))`;
}

function renderBoard(game) {
  updateTileSizeVar(game.cols);
  const qBounds = computeQBounds(game);

  const topRankMap = new Map();
  if (Array.isArray(game.top_k)) {
    game.top_k.forEach((item, idx) => {
      topRankMap.set(keyOf(item.row, item.col), idx + 1);
    });
  }

  const fragment = document.createDocumentFragment();
  const isLost = game.status === "lost";
  const isWon = game.status === "won";

  for (let r = 0; r < game.rows; r += 1) {
    for (let c = 0; c < game.cols; c += 1) {
      const cellVal = game.board[r][c];
      const isMine = game.mines[r][c] === 1;
      const isFlagged = appState.flags.has(keyOf(r, c));
      const isLast =
        game.last_action &&
        game.last_action.row === r &&
        game.last_action.col === c;
      const isFatal =
        game.fatal_action &&
        game.fatal_action.row === r &&
        game.fatal_action.col === c;
      const qVal = game.q_values[r][c];
      const rank = topRankMap.get(keyOf(r, c));

      const tile = document.createElement("div");
      tile.classList.add("tile");
      tile.dataset.row = String(r);
      tile.dataset.col = String(c);
      tile.setAttribute("role", "gridcell");

      if (cellVal === -1) {
        tile.classList.add("tile-hidden");

        // Heatmap overlay on hidden tiles during active play
        if (
          appState.overlays.heatmap &&
          game.status === "playing" &&
          !isFlagged
        ) {
          const heatColor = heatmapColorForScore(qVal, qBounds);
          if (heatColor) {
            tile.classList.add("tile-heatmap");
            tile.style.setProperty("--heat-color", heatColor);
          }
        }

        // Loss reveal: show exploded mine, remaining mines, and wrong flags
        if (isLost && isLast && isMine) {
          tile.classList.remove("tile-hidden");
          tile.classList.add("tile-exploded");
          const icon = document.createElement("span");
          icon.className = "tile-mine-icon";
          icon.innerHTML = SPRITES.mine;
          tile.appendChild(icon);
        } else if (isLost && isMine && !isFlagged) {
          tile.classList.remove("tile-hidden");
          tile.classList.add("tile-revealed");
          const icon = document.createElement("span");
          icon.className = "tile-mine-icon";
          icon.innerHTML = SPRITES.mine;
          tile.appendChild(icon);
        } else if (isLost && !isMine && isFlagged) {
          tile.classList.remove("tile-hidden");
          tile.classList.add("tile-revealed");
          const icon = document.createElement("span");
          icon.className = "tile-flag";
          icon.innerHTML = SPRITES.wrongFlag;
          tile.appendChild(icon);
        } else if (isFlagged || (isWon && isMine)) {
          const icon = document.createElement("span");
          icon.className = "tile-flag";
          icon.innerHTML = SPRITES.flag;
          tile.appendChild(icon);
        } else if (appState.overlays.xray && isMine) {
          const icon = document.createElement("span");
          icon.className = "tile-xray-icon";
          icon.innerHTML = SPRITES.mine;
          tile.appendChild(icon);
        }

        if (appState.overlays.top3 && game.status === "playing" && rank) {
          const badge = document.createElement("span");
          badge.className = `top-badge rank-${rank}`;
          badge.textContent = `#${rank}`;
          tile.appendChild(badge);
        }
      } else {
        tile.classList.add("tile-revealed");
        if (cellVal > 0) {
          tile.classList.add(`clue-${cellVal}`);
          tile.textContent = String(cellVal);
        }
      }

      if (isLast) {
        tile.classList.add("tile-last");
      }
      if (isFatal) {
        tile.classList.add("tile-fatal");
      }

      fragment.appendChild(tile);
    }
  }

  dom.boardGrid.replaceChildren(fragment);
}

function renderHeaderAndHud(game) {
  const remainingMines = game.mines_total - appState.flags.size;
  renderLedCounter(dom.ledMines, remainingMines);
  renderLedCounter(dom.ledSteps, game.step);
  dom.flagCountLabel.textContent = `Flags: ${appState.flags.size}`;

  if (game.status === "won") {
    setSmiley("won");
  } else if (game.status === "lost") {
    setSmiley("lost");
  } else {
    setSmiley("happy");
  }

  dom.titleModelBadge.textContent = game.model;
  dom.hudModel.textContent = game.model;
  dom.hudBoard.textContent = `${game.rows}×${game.cols} (${game.mines_total} mines)`;
  dom.hudStep.textContent = String(game.step);

  const rewardSign = game.reward > 0 ? "+" : "";
  dom.hudReward.textContent = `${rewardSign}${Number(game.reward).toFixed(2)}`;

  if (game.last_action) {
    const qStr =
      typeof game.last_action.q_value === "number"
        ? ` (Q=${game.last_action.q_value.toFixed(3)})`
        : "";
    dom.hudLastAction.textContent = `(${game.last_action.row}, ${game.last_action.col})${qStr}`;
  } else {
    dom.hudLastAction.textContent = "—";
  }

  const safeCleared = game.metrics ? game.metrics.safe_cleared : 0;
  const safeTotal = game.metrics ? game.metrics.safe_total : 1;
  dom.hudSafe.textContent = `${safeCleared} / ${safeTotal}`;
  const pct = safeTotal > 0 ? Math.min(100, Math.round((100 * safeCleared) / safeTotal)) : 0;
  dom.hudProgressBar.style.width = `${pct}%`;

  dom.hudStatus.textContent = game.status.toUpperCase();
  dom.hudStatus.className = `hud-val status-pill status-${game.status}`;

  // Fatal callout
  if (game.fatal_action) {
    const fa = game.fatal_action;
    const qStr =
      typeof fa.q_value === "number" ? fa.q_value.toFixed(3) : "n/a";
    dom.fatalDetails.textContent = `Next move hits mine at (${fa.row}, ${fa.col}) | Q=${qStr}. Step → or click cell to trigger loss.`;
    dom.fatalCallout.classList.remove("hidden");
  } else {
    dom.fatalCallout.classList.add("hidden");
    dom.fatalDetails.textContent = "";
  }

  // Top-K Table
  if (Array.isArray(game.top_k) && game.top_k.length > 0) {
    const rows = game.top_k.map((item, idx) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>#${idx + 1}</td><td class="mono-readout">(${item.row}, ${item.col})</td><td class="mono-readout">${Number(item.q_value).toFixed(3)}</td>`;
      return tr;
    });
    dom.topKBody.replaceChildren(...rows);
  } else {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td colspan="3" class="empty-cell">No candidates</td>`;
    dom.topKBody.replaceChildren(tr);
  }
}

function updateControlStates() {
  const game = appState.game;
  const isPlayingStatus = Boolean(game && game.status === "playing");
  dom.btnPlay.textContent = appState.isPlaying ? "⏸ Pause" : "▶ Play";
  dom.btnPlay.disabled = !isPlayingStatus && !appState.isPlaying;
  dom.btnStep.disabled = !isPlayingStatus || appState.isBusy;
  dom.btnUndo.disabled = !game || !game.can_undo || appState.isBusy;
  dom.btnFindLoss.disabled = appState.isBusy;
  dom.btnNew.disabled = appState.isBusy;

  dom.toggleHeatmap.classList.toggle("active", appState.overlays.heatmap);
  dom.toggleHeatmap.setAttribute("aria-pressed", String(appState.overlays.heatmap));

  dom.toggleXray.classList.toggle("active", appState.overlays.xray);
  dom.toggleXray.setAttribute("aria-pressed", String(appState.overlays.xray));

  dom.toggleTop3.classList.toggle("active", appState.overlays.top3);
  dom.toggleTop3.setAttribute("aria-pressed", String(appState.overlays.top3));
}

function renderAll() {
  if (!appState.game) {
    return;
  }
  renderBoard(appState.game);
  renderHeaderAndHud(appState.game);
  updateControlStates();
}

async function refreshCheckpoints() {
  const data = await apiRequest("/api/checkpoints");
  const models = Array.isArray(data.models) ? data.models : ["heuristic", "random"];
  const previous = dom.modelSelect.value;
  dom.modelSelect.replaceChildren();
  for (const name of models) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    dom.modelSelect.appendChild(opt);
  }
  if (models.includes(previous)) {
    dom.modelSelect.value = previous;
  } else {
    dom.modelSelect.value = models[0] || "heuristic";
  }
}

async function handleNewGame() {
  if (appState.isBusy) {
    return;
  }
  stopAutoPlay();
  appState.isBusy = true;
  updateControlStates();
  setBanner(null);

  const preset = PRESETS[dom.presetSelect.value] || PRESETS["9x9"];
  const rawSeed = dom.seedInput.value.trim();
  const seed = rawSeed === "" ? null : Number.parseInt(rawSeed, 10);
  const modelPath = dom.modelSelect.value || "heuristic";

  try {
    const game = await apiRequest("/api/new-game", {
      method: "POST",
      body: JSON.stringify({
        rows: preset.rows,
        cols: preset.cols,
        mines: preset.mines,
        seed: Number.isNaN(seed) ? null : seed,
        model_path: modelPath,
      }),
    });
    applyGameState(game, { clearFlags: true });
  } catch (err) {
    setBanner(`New game failed: ${err.message}`, true);
    if (appState.game && dom.modelSelect.value !== appState.game.model) {
      dom.modelSelect.value = appState.game.model;
    }
  } finally {
    appState.isBusy = false;
    updateControlStates();
  }
}

async function handleStepAi(fromAutoPlay = false) {
  if (appState.isBusy) {
    return;
  }
  if (!appState.game || appState.game.status !== "playing") {
    return;
  }
  if (!fromAutoPlay && appState.isPlaying) {
    stopAutoPlay();
  }
  appState.isBusy = true;
  setBanner(null);
  try {
    const game = await apiRequest("/api/step/ai", {
      method: "POST",
      body: JSON.stringify({ epsilon: 0.0 }),
    });
    applyGameState(game);
  } catch (err) {
    stopAutoPlay();
    setBanner(`Step AI failed: ${err.message}`, true);
  } finally {
    appState.isBusy = false;
    updateControlStates();
  }
}

async function handleStepHuman(row, col) {
  if (appState.isBusy || !appState.game || appState.game.status !== "playing") {
    return;
  }
  if (appState.game.board[row][col] !== -1) {
    return;
  }
  stopAutoPlay();
  appState.flags.delete(keyOf(row, col));
  appState.isBusy = true;
  setBanner(null);
  try {
    const game = await apiRequest("/api/step/human", {
      method: "POST",
      body: JSON.stringify({ row, col }),
    });
    applyGameState(game);
  } catch (err) {
    setBanner(`Move failed: ${err.message}`, true);
  } finally {
    appState.isBusy = false;
    updateControlStates();
  }
}

async function handleUndo() {
  if (appState.isBusy || !appState.game || !appState.game.can_undo) {
    return;
  }
  stopAutoPlay();
  appState.isBusy = true;
  setBanner(null);
  try {
    const game = await apiRequest("/api/history/undo", { method: "POST" });
    applyGameState(game);
  } catch (err) {
    setBanner(`Undo failed: ${err.message}`, true);
  } finally {
    appState.isBusy = false;
    updateControlStates();
  }
}

async function handleFindLoss() {
  if (appState.isBusy) {
    return;
  }
  stopAutoPlay();
  appState.isBusy = true;
  updateControlStates();
  setBanner("Searching up to 200 episodes for a loss...", false);
  try {
    const result = await apiRequest("/api/find-loss", {
      method: "POST",
      body: JSON.stringify({ max_episodes: 200 }),
    });
    if (result.found_loss) {
      applyGameState(result, { clearFlags: true });
      setBanner(
        `Loss found in ${result.episodes_searched} episode(s). Stopped 1 move before fatal click.`,
        false
      );
    } else {
      setBanner(
        `No loss found across ${result.episodes_searched} episodes with "${result.model}". Session left intact.`,
        false
      );
    }
  } catch (err) {
    setBanner(`Find Loss failed: ${err.message}`, true);
  } finally {
    appState.isBusy = false;
    updateControlStates();
  }
}

function showTooltipForTile(tile, clientX, clientY) {
  const game = appState.game;
  if (!game || !tile) {
    dom.tooltip.classList.add("hidden");
    return;
  }
  const r = Number(tile.dataset.row);
  const c = Number(tile.dataset.col);
  if (Number.isNaN(r) || Number.isNaN(c)) {
    dom.tooltip.classList.add("hidden");
    return;
  }
  if (game.board[r][c] !== -1) {
    dom.tooltip.classList.add("hidden");
    return;
  }

  const qVal = game.q_values[r][c];
  const qStr = typeof qVal === "number" ? qVal.toFixed(3) : "n/a";
  const parts = [`(${r}, ${c})`, `Q=${qStr}`];

  if (Array.isArray(game.top_k)) {
    const idx = game.top_k.findIndex((item) => item.row === r && item.col === c);
    if (idx !== -1) {
      parts.push(`Top #${idx + 1}`);
    }
  }
  if (appState.flags.has(keyOf(r, c))) {
    parts.push("Flagged");
  }
  if (game.fatal_action && game.fatal_action.row === r && game.fatal_action.col === c) {
    parts.push("FATAL");
  }
  if (appState.overlays.xray && game.mines[r][c] === 1) {
    parts.push("MINE");
  }

  dom.tooltip.textContent = parts.join(" | ");
  dom.tooltip.classList.remove("hidden");
  const rect = dom.tooltip.getBoundingClientRect();
  const maxLeft = Math.max(8, window.innerWidth - rect.width - 8);
  const maxTop = Math.max(8, window.innerHeight - rect.height - 8);
  const left = Math.min(clientX + 14, maxLeft);
  const top = Math.min(clientY + 14, maxTop);
  dom.tooltip.style.left = `${left}px`;
  dom.tooltip.style.top = `${top}px`;
}

function wireEvents() {
  dom.btnNew.addEventListener("click", handleNewGame);
  dom.smileyBtn.addEventListener("click", handleNewGame);
  dom.modelSelect.addEventListener("change", handleNewGame);
  dom.btnRefreshModels.addEventListener("click", async () => {
    try {
      await refreshCheckpoints();
      setBanner("Checkpoint list refreshed.", false);
    } catch (err) {
      setBanner(`Failed to refresh checkpoints: ${err.message}`, true);
    }
  });
  dom.presetSelect.addEventListener("change", handleNewGame);

  dom.btnPlay.addEventListener("click", togglePlayPause);
  dom.btnStep.addEventListener("click", () => handleStepAi(false));
  dom.btnUndo.addEventListener("click", handleUndo);
  dom.btnFindLoss.addEventListener("click", handleFindLoss);

  dom.speedSlider.addEventListener("input", () => {
    appState.speed = Number.parseInt(dom.speedSlider.value, 10) || 4;
    dom.speedLabel.textContent = `${appState.speed}/s`;
  });

  dom.toggleHeatmap.addEventListener("click", () => {
    appState.overlays.heatmap = !appState.overlays.heatmap;
    renderAll();
  });

  dom.toggleXray.addEventListener("click", () => {
    appState.overlays.xray = !appState.overlays.xray;
    renderAll();
  });

  dom.toggleTop3.addEventListener("click", () => {
    appState.overlays.top3 = !appState.overlays.top3;
    renderAll();
  });

  // Board mouse events
  function clearPressingTiles() {
    dom.boardGrid.querySelectorAll(".tile-pressing").forEach((el) => {
      el.classList.remove("tile-pressing");
    });
  }

  dom.boardGrid.addEventListener("mousedown", (e) => {
    if (e.button === 0 && appState.game && appState.game.status === "playing") {
      const tile = e.target.closest(".tile-hidden");
      if (tile) {
        setSmiley("tense");
        const r = Number(tile.dataset.row);
        const c = Number(tile.dataset.col);
        if (!appState.flags.has(keyOf(r, c))) {
          tile.classList.add("tile-pressing");
        }
      }
    }
  });

  window.addEventListener("mouseup", () => {
    clearPressingTiles();
    if (appState.game && appState.game.status === "playing") {
      setSmiley("happy");
    }
  });

  dom.boardGrid.addEventListener("click", (e) => {
    const tile = e.target.closest(".tile");
    if (!tile) {
      return;
    }
    const r = Number(tile.dataset.row);
    const c = Number(tile.dataset.col);
    handleStepHuman(r, c);
  });

  dom.boardGrid.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    const tile = e.target.closest(".tile");
    if (!tile || !appState.game || appState.game.status !== "playing") {
      return;
    }
    const r = Number(tile.dataset.row);
    const c = Number(tile.dataset.col);
    if (appState.game.board[r][c] !== -1) {
      return;
    }
    const k = keyOf(r, c);
    if (appState.flags.has(k)) {
      appState.flags.delete(k);
    } else {
      appState.flags.add(k);
    }
    renderAll();
  });

  dom.boardGrid.addEventListener("mousemove", (e) => {
    const tile = e.target.closest(".tile");
    showTooltipForTile(tile, e.clientX, e.clientY);
  });

  dom.boardGrid.addEventListener("mouseleave", () => {
    clearPressingTiles();
    dom.tooltip.classList.add("hidden");
  });

  // Keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    const active = document.activeElement;
    if (
      active &&
      (active.tagName === "INPUT" ||
        active.tagName === "SELECT" ||
        active.tagName === "TEXTAREA")
    ) {
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey) {
      return;
    }

    const key = e.key;
    if (key === " ") {
      e.preventDefault();
      togglePlayPause();
    } else if (key === "ArrowRight") {
      e.preventDefault();
      handleStepAi(false);
    } else if (key === "ArrowLeft") {
      e.preventDefault();
      handleUndo();
    } else if (key === "x" || key === "X") {
      e.preventDefault();
      appState.overlays.xray = !appState.overlays.xray;
      renderAll();
    } else if (key === "h" || key === "H") {
      e.preventDefault();
      appState.overlays.heatmap = !appState.overlays.heatmap;
      renderAll();
    } else if (key === "l" || key === "L") {
      e.preventDefault();
      handleFindLoss();
    } else if (key === "n" || key === "N") {
      e.preventDefault();
      handleNewGame();
    }
  });
}

async function init() {
  wireEvents();
  try {
    await refreshCheckpoints();
  } catch (err) {
    setBanner(`Failed to load checkpoints: ${err.message}`, true);
  }
  await handleNewGame();
}

init();
