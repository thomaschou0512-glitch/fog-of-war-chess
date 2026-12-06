"""FastAPI web app for Fog-of-War Chess (3 Predictions Per Side + Full Captured Ledger)."""

from __future__ import annotations

import chess
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from ai_guesser import ALL_SQUARES, guess_piece_probabilities
from game_engine import FogOfWarChessEngine

app = FastAPI(title="Fog-of-War Chess")

VALID_TARGETS = {"Queen", "King", "Rook", "Bishop", "Knight"}
MAX_PREDICTIONS_PER_SIDE = 3

PIECE_TYPE_NAMES: dict[chess.PieceType, str] = {
    chess.PAWN: "Pawn",
    chess.KNIGHT: "Knight",
    chess.BISHOP: "Bishop",
    chess.ROOK: "Rook",
    chess.QUEEN: "Queen",
    chess.KING: "King",
}

PIECE_SORT_ORDER: dict[str, int] = {
    "Queen": 0,
    "Rook": 1,
    "Bishop": 2,
    "Knight": 3,
    "Pawn": 4,
    "King": 5,
}


def _empty_estimation(target_piece: str) -> dict:
    canonical = target_piece.strip().capitalize()
    if canonical not in VALID_TARGETS:
        canonical = "Queen"
    return {
        "target_piece": canonical,
        "probabilities": {sq: 0.0 for sq in ALL_SQUARES},
        "promotion_squares": [],
        "top_squares": [],
    }


class GameSession:
    def __init__(self) -> None:
        self.engine = FogOfWarChessEngine()
        self.target_piece: str = "Queen"
        self.cached_estimation: dict | None = None
        self.cached_for_side: str | None = None
        self.predict_remaining: dict[str, int] = {
            "white": MAX_PREDICTIONS_PER_SIDE,
            "black": MAX_PREDICTIONS_PER_SIDE,
        }

    def clear_prediction(self) -> None:
        self.cached_estimation = None
        self.cached_for_side = None

    def reset(self) -> None:
        self.engine = FogOfWarChessEngine()
        self.target_piece = "Queen"
        self.predict_remaining = {
            "white": MAX_PREDICTIONS_PER_SIDE,
            "black": MAX_PREDICTIONS_PER_SIDE,
        }
        self.clear_prediction()

    def _captured_sorted(self, color: chess.Color) -> list[str]:
        """Captured pieces of ``color``, sorted for display (single source: the engine)."""
        return sorted(
            self.engine.captured_pieces[color],
            key=lambda name: PIECE_SORT_ORDER.get(name, 99),
        )

    @property
    def captured_white(self) -> list[str]:
        return self._captured_sorted(chess.WHITE)

    @property
    def captured_black(self) -> list[str]:
        return self._captured_sorted(chess.BLACK)

    def _enrich_masked_info(self, color: chess.Color, masked_info: dict) -> dict:
        side_str = "white" if color == chess.WHITE else "black"
        my_lost = list(self.captured_white) if color == chess.WHITE else list(self.captured_black)
        enemy_lost = list(self.captured_black) if color == chess.WHITE else list(self.captured_white)

        masked_info.setdefault("viewer_color", side_str)
        masked_info.setdefault("target_piece", self.target_piece)
        masked_info["my_captured"] = my_lost
        masked_info["enemy_captured"] = enemy_lost
        masked_info["captured_summary"] = {
            "self_lost": my_lost,
            "enemy_lost": enemy_lost,
            "white_lost": list(self.captured_white),
            "black_lost": list(self.captured_black),
        }
        return masked_info

    def run_prediction(self) -> dict:
        active_color = self.engine.board.turn
        side_str = "white" if active_color == chess.WHITE else "black"

        if self.predict_remaining.get(side_str, 0) <= 0:
            raise ValueError(f"{side_str.capitalize()} has no AI predictions remaining (0/{MAX_PREDICTIONS_PER_SIDE})")

        masked_info = self.engine.get_masked_board_info(active_color, self.target_piece)
        if isinstance(masked_info, dict):
            self._enrich_masked_info(active_color, masked_info)

        estimation = guess_piece_probabilities(masked_info)
        self.cached_estimation = estimation
        self.cached_for_side = side_str
        self.predict_remaining[side_str] = max(0, self.predict_remaining[side_str] - 1)
        return self.build_state()

    def _build_side_payload(self, color: chess.Color) -> dict:
        side_str = "white" if color == chess.WHITE else "black"
        masked_info = self.engine.get_masked_board_info(color, self.target_piece)
        if isinstance(masked_info, dict):
            self._enrich_masked_info(color, masked_info)
        if self.cached_estimation is not None and self.cached_for_side == side_str:
            estimation = self.cached_estimation
        else:
            estimation = _empty_estimation(self.target_piece)
        return {
            "masked_info": masked_info,
            "estimation": estimation,
        }

    def build_state(self) -> dict:
        winner = self.engine.check_winner()
        winner_str = (
            None
            if winner is None
            else ("white" if winner == chess.WHITE else "black")
        )
        active_side = "white" if self.engine.board.turn == chess.WHITE else "black"
        has_prediction = (
            self.cached_estimation is not None and self.cached_for_side == active_side
        )
        return {
            "active_turn": active_side,
            "winner": winner_str,
            "target_piece": self.target_piece,
            "has_prediction": has_prediction,
            "max_predictions": MAX_PREDICTIONS_PER_SIDE,
            "predict_remaining": dict(self.predict_remaining),
            "captured": {
                "white": list(self.captured_white),
                "black": list(self.captured_black),
            },
            "white": self._build_side_payload(chess.WHITE),
            "black": self._build_side_payload(chess.BLACK),
        }


session = GameSession()


class MoveRequest(BaseModel):
    uci: str


class ConfigRequest(BaseModel):
    target_piece: str | None = None


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Fog-of-War Chess</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 20px;
      font-family: system-ui, -apple-system, sans-serif;
      background: #12151c;
      color: #e6edf3;
      display: flex;
      justify-content: center;
    }
    .page {
      max-width: 1260px;
      width: 100%;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .top-bar {
      background: #1c222e;
      padding: 12px 16px;
      border-radius: 10px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      font-size: 14px;
    }
    .quota-badge {
      background: #273041;
      border: 1px solid #3c485e;
      border-radius: 6px;
      padding: 3px 8px;
      font-size: 12px;
      color: #cbd5e1;
    }
    .winner-banner {
      background: #2b4c2f;
      color: #b7f5bf;
      padding: 10px 14px;
      border-radius: 8px;
      font-weight: 600;
      display: none;
    }
    .main-grid {
      display: grid;
      grid-template-columns: repeat(2, 420px) 340px;
      gap: 18px;
      align-items: start;
    }
    .main-grid.single {
      grid-template-columns: 420px 340px;
    }
    .handoff {
      position: fixed;
      inset: 0;
      background: #0b0f17;
      z-index: 1000;
      display: none;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 20px;
      text-align: center;
    }
    .handoff h1 { font-size: 34px; margin: 0; }
    .handoff p { color: #94a3b8; margin: 0; }
    .handoff button { font-size: 18px; padding: 12px 28px; }
    .board-card {
      background: #1c222e;
      padding: 12px;
      border-radius: 10px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .board-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 13px;
      font-weight: 600;
      color: #cbd5e1;
    }
    .board {
      display: grid;
      grid-template-columns: repeat(8, 1fr);
      grid-template-rows: repeat(8, 1fr);
      width: 396px;
      height: 396px;
      border: 2px solid #30394d;
      border-radius: 6px;
      overflow: hidden;
      user-select: none;
    }
    .captured-box {
      background: #151a24;
      border: 1px solid #2a3346;
      border-radius: 6px;
      padding: 6px 8px;
      display: flex;
      flex-direction: column;
      gap: 5px;
      font-size: 12px;
    }
    .captured-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      min-height: 24px;
    }
    .captured-label {
      font-weight: 600;
      white-space: nowrap;
      color: #9fb3c8;
      font-size: 11px;
    }
    .captured-icons {
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
      align-items: center;
      justify-content: flex-end;
      font-size: 18px;
      line-height: 1;
    }
    .cap-glyph-white {
      color: #f8fafc;
      text-shadow: 0 0 2px rgba(15, 23, 42, 0.95);
    }
    .cap-glyph-black {
      color: #cbd5e1;
      text-shadow: 0 0 2px rgba(0, 0, 0, 0.95);
    }
    .sq {
      position: relative;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      padding: 2px 3px;
      cursor: pointer;
      font-size: 10px;
      min-width: 0;
      min-height: 0;
      overflow: hidden;
    }
    .sq.light { background: #dce2ec; color: #161b22; }
    .sq.dark { background: #6b7d96; color: #f8fafc; }
    .sq.fog {
      background: #05070a;
      color: #94a3b8;
    }
    .sq.selected {
      outline: 3px solid #f59e0b;
      outline-offset: -3px;
      z-index: 2;
    }
    .coord { font-size: 9px; opacity: 0.8; line-height: 1; }
    .piece-glyph {
      font-size: 24px;
      line-height: 1;
      text-align: center;
      margin: auto 0;
    }
    .piece-glyph.friendly {
      color: #0f172a;
      text-shadow: 0 0 2px rgba(255, 255, 255, 0.85);
    }
    .piece-glyph.enemy {
      color: #111827;
      text-shadow: 0 0 2px rgba(255, 255, 255, 0.9);
    }
    .sq-badges {
      display: flex;
      flex-direction: column;
      gap: 1px;
    }
    .prob-tag {
      font-size: 9px;
      font-weight: 600;
      line-height: 1.1;
      text-align: center;
      background: rgba(30, 41, 59, 0.92);
      color: #fde68a;
      border-radius: 3px;
      padding: 1px 2px;
    }
    .promo-tag {
      font-size: 8px;
      font-weight: 700;
      line-height: 1.1;
      text-align: center;
      background: #d97706;
      color: #ffffff;
      border-radius: 3px;
      padding: 1px 2px;
    }
    .sidebar {
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .panel {
      background: #1c222e;
      border-radius: 10px;
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .panel h3 {
      margin: 0;
      font-size: 13px;
      color: #9fb3c8;
    }
    .row {
      display: flex;
      gap: 8px;
      align-items: center;
      flex-wrap: wrap;
    }
    select, button, input {
      background: #273041;
      color: #e6edf3;
      border: 1px solid #3c485e;
      border-radius: 6px;
      padding: 5px 10px;
      font-size: 12px;
    }
    button { cursor: pointer; }
    button:hover:not(:disabled) { background: #334057; }
    button:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }
    button.primary-btn {
      background: #2563eb;
      border-color: #3b82f6;
      color: #ffffff;
      font-weight: 600;
    }
    button.primary-btn:hover:not(:disabled) {
      background: #1d4ed8;
    }
    .events {
      max-height: 180px;
      overflow-y: auto;
      font-size: 12px;
      line-height: 1.45;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .msg-error {
      color: #fca5a5;
      font-size: 12px;
      min-height: 16px;
    }
    .small-muted {
      font-size: 12px;
      color: #94a3b8;
    }
    .promo-bar {
      background: #243044;
      border: 1px solid #4c648a;
      border-radius: 8px;
      padding: 10px 14px;
      display: none;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
      font-size: 13px;
    }
  </style>
</head>
<body>
  <div id="handoff" class="handoff">
    <h1 id="handoffTitle"></h1>
    <p>請把電腦交給這位玩家，確認對方沒有偷看後再按下按鈕。</p>
    <button id="handoffBtn" class="primary-btn" type="button">我準備好了</button>
  </div>
  <div class="page">
    <div class="top-bar">
      <div class="row">
        <span id="turnText">Turn: -</span>
        <span id="selectedText">Selected: None</span>
        <span id="quotaText" class="quota-badge">White: 3/3 | Black: 3/3</span>
      </div>
      <div class="row">
        <label>Target:</label>
        <select id="targetSelect">
          <option value="Queen">Queen</option>
          <option value="King">King</option>
          <option value="Rook">Rook</option>
          <option value="Bishop">Bishop</option>
          <option value="Knight">Knight</option>
        </select>
        <button id="predictNowBtn" class="primary-btn" type="button">Predict Now (3/3)</button>
        <button id="clearPredictBtn" type="button">Hide</button>
        <button id="resetBtn" type="button">Reset</button>
      </div>
    </div>

    <div id="promoBar" class="promo-bar">
      <span id="promoText">選擇升變棋子：</span>
      <button type="button" data-promo="q">皇后 (Q)</button>
      <button type="button" data-promo="r">車 (R)</button>
      <button type="button" data-promo="b">象 (B)</button>
      <button type="button" data-promo="n">馬 (N)</button>
      <button type="button" id="cancelPromoBtn">取消</button>
    </div>

    <div id="winnerBanner" class="winner-banner"></div>
    <label class="small-muted" style="align-self:flex-end;">
      <input type="checkbox" id="showAllToggle" /> Show both views (demo / debug)
    </label>
    <div id="errorMsg" class="msg-error"></div>

    <div id="mainGrid" class="main-grid">
      <div id="cardWhite" class="board-card">
        <div class="board-header">
          <span>White View <span id="whiteQuotaHint" class="small-muted"></span></span>
          <span id="whiteTopHint" class="small-muted"></span>
        </div>
        <div id="boardWhite" class="board"></div>
        <div class="captured-box">
          <div class="captured-row">
            <span class="captured-label">我方被吃（白方陣亡）：</span>
            <div id="whiteSelfLost" class="captured-icons"></div>
          </div>
          <div class="captured-row">
            <span class="captured-label">對方被吃（黑方陣亡）：</span>
            <div id="whiteEnemyLost" class="captured-icons"></div>
          </div>
        </div>
      </div>

      <div id="cardBlack" class="board-card">
        <div class="board-header">
          <span>Black View <span id="blackQuotaHint" class="small-muted"></span></span>
          <span id="blackTopHint" class="small-muted"></span>
        </div>
        <div id="boardBlack" class="board"></div>
        <div class="captured-box">
          <div class="captured-row">
            <span class="captured-label">我方被吃（黑方陣亡）：</span>
            <div id="blackSelfLost" class="captured-icons"></div>
          </div>
          <div class="captured-row">
            <span class="captured-label">對方被吃（白方陣亡）：</span>
            <div id="blackEnemyLost" class="captured-icons"></div>
          </div>
        </div>
      </div>

      <div class="sidebar">
        <div class="panel">
          <h3>手動輸入 UCI</h3>
          <div class="row">
            <input id="uciInput" type="text" placeholder="e.g. e2e4 / a7a8q" style="width: 130px;" />
            <button id="uciBtn" type="button">Move</button>
          </div>
        </div>

        <div class="panel">
          <h3>AI 機率與升變估算</h3>
          <div id="topSquares" class="small-muted"></div>
          <div id="promoSquaresText" class="small-muted"></div>
        </div>

        <div class="panel">
          <h3>事件紀錄（依目前輪到方視角）</h3>
          <div id="eventsList" class="events"></div>
        </div>
      </div>
    </div>
  </div>

<script>
const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"];
const RANKS = ["8", "7", "6", "5", "4", "3", "2", "1"];

const PIECE_GLYPHS = {
  white: {
    King: "♔",
    Queen: "♕",
    Rook: "♖",
    Bishop: "♗",
    Knight: "♘",
    Pawn: "♙",
  },
  black: {
    King: "♚",
    Queen: "♛",
    Rook: "♜",
    Bishop: "♝",
    Knight: "♞",
    Pawn: "♟",
  },
};

let selectedSquare = null;
let pendingPromotion = null;
let currentState = null;
let isPredicting = false;
let showAll = false;

function armHandoff() {
  if (!currentState || currentState.winner) return;
  const side = currentState.active_turn;
  document.getElementById("handoffTitle").textContent =
    `輪到 ${side === "white" ? "白方 White" : "黑方 Black"}`;
  document.getElementById("handoff").style.display = "flex";
}

document.getElementById("handoffBtn").addEventListener("click", () => {
  document.getElementById("handoff").style.display = "none";
});

document.getElementById("showAllToggle").addEventListener("change", (e) => {
  showAll = e.target.checked;
  render(currentState);
});

function setError(msg) {
  document.getElementById("errorMsg").textContent = msg || "";
}

function hidePromoBar() {
  pendingPromotion = null;
  document.getElementById("promoBar").style.display = "none";
}

function showPromoBar(fromSq, toSq) {
  pendingPromotion = { fromSq, toSq };
  document.getElementById("promoText").textContent =
    `兵升變 (${fromSq} -> ${toSq})，選擇要升成的棋子：`;
  document.getElementById("promoBar").style.display = "flex";
}

async function apiGetState() {
  const res = await fetch("/api/state");
  if (!res.ok) throw new Error("Failed to load state");
  return await res.json();
}

async function apiConfig(payload) {
  const res = await fetch("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || "Config error");
  }
  return await res.json();
}

async function apiPredict() {
  const res = await fetch("/api/predict", { method: "POST" });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || "Predict error");
  }
  return await res.json();
}

async function apiClearPredict() {
  const res = await fetch("/api/predict/clear", { method: "POST" });
  if (!res.ok) throw new Error("Clear prediction failed");
  return await res.json();
}

async function apiMove(uci) {
  const res = await fetch("/api/move", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ uci }),
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || "Illegal move");
  }
  return await res.json();
}

async function apiReset() {
  const res = await fetch("/api/reset", { method: "POST" });
  if (!res.ok) throw new Error("Reset failed");
  return await res.json();
}

function isPromotionMove(boardSide, fromSq, toSq) {
  if (!currentState || !currentState[boardSide]) return false;
  const myPieces = currentState[boardSide].masked_info.my_pieces || {};
  const pieceType = myPieces[fromSq];
  if (pieceType !== "Pawn") return false;
  const destRank = toSq[1];
  return (boardSide === "white" && destRank === "8") ||
         (boardSide === "black" && destRank === "1");
}

async function submitUciMove(uci) {
  setError("");
  selectedSquare = null;
  hidePromoBar();
  try {
    currentState = await apiMove(uci);
    armHandoff();
    render(currentState);
  } catch (err) {
    setError(err.message);
    render(currentState);
  }
}

async function handleSquareClick(boardSide, sq) {
  setError("");
  if (!currentState || currentState.active_turn !== boardSide) {
    setError(
      `現在是 ${currentState ? currentState.active_turn : "-"} 的回合，請在 ${currentState ? currentState.active_turn : "-"} 棋盤操作`
    );
    return;
  }
  if (pendingPromotion) {
    setError("請先選擇升變棋子或按取消");
    return;
  }
  if (!selectedSquare) {
    selectedSquare = sq;
    render(currentState);
    return;
  }
  if (selectedSquare === sq) {
    selectedSquare = null;
    render(currentState);
    return;
  }

  const fromSq = selectedSquare;
  const toSq = sq;
  selectedSquare = null;

  if (isPromotionMove(boardSide, fromSq, toSq)) {
    showPromoBar(fromSq, toSq);
    return;
  }

  await submitUciMove(`${fromSq}${toSq}`);
}

function renderCapturedIcons(containerId, pieceList, capturedColor) {
  const el = document.getElementById(containerId);
  el.innerHTML = "";
  if (!pieceList || pieceList.length === 0) {
    const emptySpan = document.createElement("span");
    emptySpan.style.fontSize = "11px";
    emptySpan.style.color = "#64748b";
    emptySpan.textContent = "無";
    el.appendChild(emptySpan);
    return;
  }
  for (const pType of pieceList) {
    const span = document.createElement("span");
    span.className = capturedColor === "white" ? "cap-glyph-white" : "cap-glyph-black";
    span.title = `${capturedColor} ${pType}`;
    span.textContent = PIECE_GLYPHS[capturedColor][pType] || pType;
    el.appendChild(span);
  }
}

function renderSingleBoard(containerId, viewColor, sidePayload, showEst, isActiveSide) {
  const info = sidePayload.masked_info;
  const est = sidePayload.estimation;
  const enemyColor = viewColor === "white" ? "black" : "white";

  const myPieces = info.my_pieces || {};
  const enemyPieces = info.visible_enemy_pieces || {};
  const emptySquares = new Set(info.visible_empty_squares || []);
  const probs = showEst ? (est.probabilities || {}) : {};
  const promoSet = new Set(showEst ? (est.promotion_squares || []) : []);

  const rowIndices = viewColor === "black"
    ? [7, 6, 5, 4, 3, 2, 1, 0]
    : [0, 1, 2, 3, 4, 5, 6, 7];
  const colIndices = viewColor === "black"
    ? [7, 6, 5, 4, 3, 2, 1, 0]
    : [0, 1, 2, 3, 4, 5, 6, 7];

  const boardEl = document.getElementById(containerId);
  boardEl.innerHTML = "";

  for (const r of rowIndices) {
    for (const f of colIndices) {
      const sq = `${FILES[f]}${RANKS[r]}`;
      const isLight = (r + f) % 2 === 0;
      const isVisible =
        Object.prototype.hasOwnProperty.call(myPieces, sq) ||
        Object.prototype.hasOwnProperty.call(enemyPieces, sq) ||
        emptySquares.has(sq);

      const cell = document.createElement("div");
      cell.className = `sq ${isLight ? "light" : "dark"} ${!isVisible ? "fog" : ""}`;
      if (isActiveSide && selectedSquare === sq) {
        cell.classList.add("selected");
      }

      const pVal = showEst ? (probs[sq] || 0) : 0;
      const isPromo = showEst && promoSet.has(sq);

      if (showEst && !isVisible && pVal > 0.01) {
        const alpha = Math.min(0.65, pVal * 2.2);
        cell.style.boxShadow = `inset 0 0 0 9999px rgba(239, 68, 68, ${alpha.toFixed(2)})`;
      }

      const coordEl = document.createElement("span");
      coordEl.className = "coord";
      coordEl.textContent = sq;

      const pieceEl = document.createElement("div");
      pieceEl.className = "piece-glyph";
      if (Object.prototype.hasOwnProperty.call(myPieces, sq)) {
        const pType = myPieces[sq];
        pieceEl.classList.add("friendly");
        pieceEl.textContent = PIECE_GLYPHS[viewColor][pType] || pType;
      } else if (Object.prototype.hasOwnProperty.call(enemyPieces, sq)) {
        const pType = enemyPieces[sq];
        pieceEl.classList.add("enemy");
        pieceEl.textContent = PIECE_GLYPHS[enemyColor][pType] || pType;
      } else {
        pieceEl.textContent = "";
      }

      cell.appendChild(coordEl);
      cell.appendChild(pieceEl);

      const badgesEl = document.createElement("div");
      badgesEl.className = "sq-badges";
      if (isPromo) {
        const promoEl = document.createElement("div");
        promoEl.className = "promo-tag";
        promoEl.textContent = "升變";
        badgesEl.appendChild(promoEl);
      }
      if (showEst && !isVisible && pVal >= 0.01) {
        const probEl = document.createElement("div");
        probEl.className = "prob-tag";
        probEl.textContent = `${(pVal * 100).toFixed(1)}%`;
        badgesEl.appendChild(probEl);
      }
      if (badgesEl.childNodes.length > 0) {
        cell.appendChild(badgesEl);
      }

      cell.addEventListener("click", () => handleSquareClick(viewColor, sq));
      boardEl.appendChild(cell);
    }
  }
}

function render(state) {
  if (!state) return;
  const activeTurn = state.active_turn;
  const hasPred = Boolean(state.has_prediction);
  const activePayload = state[activeTurn] || state.white;
  const activeInfo = activePayload.masked_info;
  const activeEst = activePayload.estimation;

  const maxPred = state.max_predictions ?? 3;
  const rem = state.predict_remaining || { white: maxPred, black: maxPred };
  const activeRem = rem[activeTurn] ?? 0;

  document.getElementById("turnText").textContent =
    `Turn ${activeInfo.turn_number} (${activeTurn})`;
  document.getElementById("selectedText").textContent =
    `Selected: ${selectedSquare || "None"}`;
  document.getElementById("quotaText").textContent =
    `AI 次數｜White: ${rem.white}/${maxPred} ・ Black: ${rem.black}/${maxPred}`;
  document.getElementById("whiteQuotaHint").textContent = `(${rem.white}/${maxPred})`;
  document.getElementById("blackQuotaHint").textContent = `(${rem.black}/${maxPred})`;
  document.getElementById("targetSelect").value = state.target_piece;

  const predictBtn = document.getElementById("predictNowBtn");
  predictBtn.disabled = isPredicting || activeRem <= 0;
  if (isPredicting) {
    predictBtn.textContent = "Predicting...";
  } else if (activeRem <= 0) {
    predictBtn.textContent = `No Predictions Left (0/${maxPred})`;
  } else {
    predictBtn.textContent = `Predict Now (${activeRem}/${maxPred})`;
  }

  const clearBtn = document.getElementById("clearPredictBtn");
  clearBtn.disabled = !hasPred || isPredicting;

  const banner = document.getElementById("winnerBanner");
  if (state.winner) {
    banner.style.display = "block";
    banner.textContent = `Game Over! Winner: ${state.winner.toUpperCase()}`;
  } else {
    banner.style.display = "none";
  }

  const bothVisible = showAll || Boolean(state.winner);
  document.getElementById("cardWhite").style.display =
    (bothVisible || activeTurn === "white") ? "" : "none";
  document.getElementById("cardBlack").style.display =
    (bothVisible || activeTurn === "black") ? "" : "none";
  document.getElementById("mainGrid").classList.toggle("single", !bothVisible);

  renderSingleBoard("boardWhite", "white", state.white, hasPred && activeTurn === "white", activeTurn === "white");
  renderSingleBoard("boardBlack", "black", state.black, hasPred && activeTurn === "black", activeTurn === "black");

  const whiteInfo = state.white.masked_info || {};
  const blackInfo = state.black.masked_info || {};
  renderCapturedIcons("whiteSelfLost", whiteInfo.my_captured || [], "white");
  renderCapturedIcons("whiteEnemyLost", whiteInfo.enemy_captured || [], "black");
  renderCapturedIcons("blackSelfLost", blackInfo.my_captured || [], "black");
  renderCapturedIcons("blackEnemyLost", blackInfo.enemy_captured || [], "white");

  const wTop = (state.white.estimation.top_squares || [])
    .slice(0, 2)
    .map(([sq, v]) => `${sq} ${(v * 100).toFixed(0)}%`)
    .join(", ");
  const bTop = (state.black.estimation.top_squares || [])
    .slice(0, 2)
    .map(([sq, v]) => `${sq} ${(v * 100).toFixed(0)}%`)
    .join(", ");
  document.getElementById("whiteTopHint").textContent = (hasPred && activeTurn === "white" && wTop) ? `Top: ${wTop}` : "";
  document.getElementById("blackTopHint").textContent = (hasPred && activeTurn === "black" && bTop) ? `Top: ${bTop}` : "";

  if (!hasPred) {
    document.getElementById("topSquares").textContent = `Target: ${state.target_piece}（尚未估算）`;
    document.getElementById("promoSquaresText").textContent = "";
  } else {
    const topList = (activeEst.top_squares || [])
      .map(([sq, val]) => `${sq}: ${(val * 100).toFixed(1)}%`)
      .join(", ");
    document.getElementById("topSquares").textContent =
      topList ? `Top (${activeEst.target_piece}): ${topList}` : `Top (${activeEst.target_piece}): None`;

    const promoList = (activeEst.promotion_squares || []).join(", ");
    document.getElementById("promoSquaresText").textContent =
      promoList ? `可能升變格：${promoList}` : "可能升變格：無";
  }

  const eventsEl = document.getElementById("eventsList");
  eventsEl.innerHTML = "";
  for (const ev of activeInfo.recent_events || []) {
    const div = document.createElement("div");
    div.textContent = ev;
    eventsEl.appendChild(div);
  }
}

document.querySelectorAll("#promoBar button[data-promo]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    if (!pendingPromotion) return;
    const promoChar = btn.getAttribute("data-promo");
    const uci = `${pendingPromotion.fromSq}${pendingPromotion.toSq}${promoChar}`;
    await submitUciMove(uci);
  });
});

document.getElementById("cancelPromoBtn").addEventListener("click", () => {
  hidePromoBar();
  setError("已取消升變");
});

document.getElementById("targetSelect").addEventListener("change", async (e) => {
  setError("");
  currentState = await apiConfig({ target_piece: e.target.value });
  render(currentState);
});

document.getElementById("predictNowBtn").addEventListener("click", async () => {
  if (isPredicting) return;
  setError("");
  isPredicting = true;
  render(currentState);
  try {
    currentState = await apiPredict();
  } catch (err) {
    setError(err.message);
  } finally {
    isPredicting = false;
    render(currentState);
  }
});

document.getElementById("clearPredictBtn").addEventListener("click", async () => {
  setError("");
  currentState = await apiClearPredict();
  render(currentState);
});

document.getElementById("resetBtn").addEventListener("click", async () => {
  setError("");
  selectedSquare = null;
  hidePromoBar();
  currentState = await apiReset();
  armHandoff();
  render(currentState);
});

document.getElementById("uciBtn").addEventListener("click", async () => {
  setError("");
  const uci = document.getElementById("uciInput").value.trim();
  if (!uci) return;
  try {
    currentState = await apiMove(uci);
    document.getElementById("uciInput").value = "";
    hidePromoBar();
    armHandoff();
    render(currentState);
  } catch (err) {
    setError(err.message);
  }
});

(async () => {
  currentState = await apiGetState();
  armHandoff();
  render(currentState);
})();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def serve_index() -> str:
    return HTML_PAGE


@app.get("/api/state")
def get_state(target_piece: str | None = None) -> dict:
    if target_piece is not None:
        normalized = target_piece.strip().capitalize()
        if normalized not in VALID_TARGETS:
            raise HTTPException(status_code=400, detail="Invalid target_piece")
        if normalized != session.target_piece:
            session.target_piece = normalized
            session.clear_prediction()
    return session.build_state()


@app.post("/api/config")
def update_config(req: ConfigRequest) -> dict:
    if req.target_piece is not None:
        normalized = req.target_piece.strip().capitalize()
        if normalized not in VALID_TARGETS:
            raise HTTPException(status_code=400, detail="Invalid target_piece")
        if normalized != session.target_piece:
            session.target_piece = normalized
            session.clear_prediction()
    return session.build_state()


@app.post("/api/predict")
def trigger_prediction() -> dict:
    try:
        return session.run_prediction()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AI prediction failed: {exc}") from exc


@app.post("/api/predict/clear")
def clear_prediction() -> dict:
    session.clear_prediction()
    return session.build_state()


@app.post("/api/move")
def make_move(req: MoveRequest) -> dict:
    if session.engine.check_winner() is not None:
        raise HTTPException(status_code=400, detail="Game is already over")

    uci_clean = req.uci.strip().lower()
    try:
        move = chess.Move.from_uci(uci_clean)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid UCI format") from exc

    legal_moves = session.engine.get_pseudo_legal_moves(session.engine.board.turn)
    if move not in legal_moves and move.promotion is None:
        promo_queen = chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)
        if promo_queen in legal_moves:
            move = promo_queen

    if move not in legal_moves:
        raise HTTPException(status_code=400, detail="Illegal move under fog-of-war rules")

    session.engine.push_move(move)
    session.clear_prediction()
    return session.build_state()


@app.post("/api/reset")
def reset_game() -> dict:
    session.reset()
    return session.build_state()