"""AI probability estimator with deterministic impossible-square pruning for Fog-of-War Chess."""

from __future__ import annotations

import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

ALL_SQUARES = [f"{f}{r}" for r in range(1, 9) for f in "abcdefgh"]
ALL_SQUARES_SET = set(ALL_SQUARES)
VALID_TARGETS = ("Queen", "Rook", "Bishop", "Knight", "King")

PIECE_BASE_COUNTS: dict[str, int] = {
    "King": 1,
    "Queen": 1,
    "Rook": 2,
    "Bishop": 2,
    "Knight": 2,
}

SYSTEM_PROMPT = """你是「迷霧西洋棋（Fog-of-War Chess）」的機率推論引擎。
根據目前視角玩家已知的盤面資訊、雙方已陣亡棋子紀錄與事件紀錄，估算敵方「指定目標棋種（target_piece）」出現在各合理候選格（a1~h8）的相對權重，並判斷是否有「兵升變」的可能位置。

推論原則：
1. 明確鎖定目標棋種：weights 只估算指定的 target_piece（限 Queen、Rook、Bishop、Knight、King，不預測未升變的 Pawn）。
2. 嚴格排除不可能格：所有不在「合理候選格（candidate_squares）」或屬於「排除清單（forbidden_squares）」的格子，權重必須為 0。
3. 敵方吃子事件反推（最高優先級）：
   - 若事件紀錄顯示敵方剛剛在某格 X 吃掉我方棋子，且 X 位於合理候選格中，代表動手的敵方棋子此刻極可能停留在 X。
   - 判斷該次吃子是否可能由 target_piece 完成；若符合，應給予格 X 極高的相對權重。
4. 開局配置、阻擋與王車易位（Castling）：
   - 雙方從標準開局陣型開始（白王 e1、白后 d1；黑王 e8、黑后 d8），非馬棋子不可跨越阻擋棋子（但王車易位為合法特殊走法）。
   - 預測 King 或 Rook 時，必須納入王車易位：
     * 短易位（O-O）：白王到 g1、白車到 f1；黑王到 g8、黑車到 f8。
     * 長易位（O-O-O）：白王到 c1、白車到 d1；黑王到 c8、黑車到 d8。
   - 若觀察到敵方王翼的象或馬已移開（例如黑方 f8 主教出現在 e7 等格）且回合數已達中前盤，敵方極可能已完成短易位，務必給予 g8（白方為 g1）高權重；同理后翼出子時也應考量 c8（白方為 c1）。
   - 缺乏直接視野確認下，勿給起始格 100% 權重。
5. 追蹤兵升變：若觀察到敵方兵推進到底線或出現升變線索，將可能的升變落點列入 promotion_squares，並納入對應棋種的候選考量。
6. 結合雙方已陣亡棋子數量：同時參考「我方已陣亡棋子」與「敵方已陣亡棋子」清單，計算場上剩餘的目標棋種數量並合理分配權重。
7. 只輸出指定的 JSON 格式（target_piece、weights、promotion_squares），不輸出任何文字說明。"""


class SquareWeight(BaseModel):
    square: str = Field(description="棋盤格座標，例如 d8、g8、c6")
    weight: float = Field(description="非負相對權重，例如 0.5")


class GeminiPredictionPayload(BaseModel):
    target_piece: str = Field(description="目標棋種（Queen, Rook, Bishop, Knight, King）")
    weights: list[SquareWeight] = Field(
        default_factory=list,
        description="各候選格對應的非負相對權重清單",
    )
    promotion_squares: list[str] = Field(
        default_factory=list,
        description="推論可能由兵升變而來的棋盤格座標清單（a1~h8）",
    )


def _canonical_target(target_piece: Any) -> str:
    if not isinstance(target_piece, str):
        return "Queen"
    cleaned = target_piece.strip().capitalize()
    if cleaned in VALID_TARGETS:
        return cleaned
    return "Queen"


def _extract_forbidden_squares(masked_info: dict[str, Any]) -> set[str]:
    """Extract squares deterministically impossible for target enemy piece."""
    my_pieces = masked_info.get("my_pieces") or {}
    visible_enemy = masked_info.get("visible_enemy_pieces") or {}
    visible_empty = masked_info.get("visible_empty_squares") or []

    forbidden: set[str] = set()
    if isinstance(my_pieces, dict):
        forbidden.update(str(sq).strip().lower() for sq in my_pieces.keys())
    if isinstance(visible_enemy, dict):
        forbidden.update(str(sq).strip().lower() for sq in visible_enemy.keys())
    if isinstance(visible_empty, (list, set, tuple)):
        forbidden.update(str(sq).strip().lower() for sq in visible_empty)

    return {sq for sq in forbidden if sq in ALL_SQUARES_SET}


def _compute_candidate_squares(
    masked_info: dict[str, Any],
    target_piece: str,
    forbidden: set[str],
) -> list[str]:
    """Deterministically prune impossible squares before sending to LLM."""
    viewer_color = str(masked_info.get("viewer_color", "white")).strip().lower()
    enemy_color = "black" if viewer_color == "white" else "white"

    # 國王永遠不會走到敵方底線（黑王不在第 1 排、白王不在第 8 排）
    candidates: list[str] = []
    for sq in ALL_SQUARES:
        if sq in forbidden:
            continue
        rank = sq[1]
        if target_piece == "King":
            if enemy_color == "black" and rank == "1":
                continue
            if enemy_color == "white" and rank == "8":
                continue
        candidates.append(sq)

    return candidates


def _normalize_promotion_squares(
    raw_squares: Any,
    forbidden: set[str],
    viewer_color: str,
) -> list[str]:
    if not isinstance(raw_squares, (list, tuple, set)):
        return []
    enemy_color = "black" if viewer_color == "white" else "white"
    promo_rank = "1" if enemy_color == "black" else "8"

    result: list[str] = []
    seen: set[str] = set()
    for item in raw_squares:
        sq = str(item).strip().lower()
        if (
            sq in ALL_SQUARES_SET
            and sq not in forbidden
            and sq not in seen
            and sq[1] == promo_rank
        ):
            seen.add(sq)
            result.append(sq)
    return result


def normalize_prediction(
    target_piece: str,
    raw_weights: dict[str, Any] | list[Any] | None,
    raw_promotion_squares: Any,
    forbidden: set[str],
    allowed_candidates: set[str] | None = None,
    viewer_color: str = "white",
) -> dict[str, Any]:
    probs: dict[str, float] = {sq: 0.0 for sq in ALL_SQUARES}
    valid_set = allowed_candidates if allowed_candidates is not None else (ALL_SQUARES_SET - forbidden)

    if isinstance(raw_weights, dict):
        items = list(raw_weights.items())
    elif isinstance(raw_weights, list):
        items = []
        for entry in raw_weights:
            if isinstance(entry, SquareWeight):
                items.append((entry.square, entry.weight))
            elif isinstance(entry, dict):
                items.append((entry.get("square", ""), entry.get("weight", 0.0)))
    else:
        items = []

    for sq_raw, val in items:
        sq = str(sq_raw).strip().lower()
        if sq in valid_set and sq not in forbidden:
            if isinstance(val, (int, float)) and val > 0:
                probs[sq] = float(val)

    total = sum(probs.values())
    if total > 0:
        for sq in probs:
            probs[sq] = probs[sq] / total

    top_squares = sorted(
        ((sq, p) for sq, p in probs.items() if p > 0),
        key=lambda item: item[1],
        reverse=True,
    )[:5]

    promo_squares = _normalize_promotion_squares(raw_promotion_squares, forbidden, viewer_color)

    return {
        "target_piece": target_piece,
        "probabilities": probs,
        "promotion_squares": promo_squares,
        "top_squares": top_squares,
    }


def _extract_enemy_captured_list(masked_info: dict[str, Any]) -> list[str]:
    direct = masked_info.get("enemy_captured")
    if isinstance(direct, list):
        return [str(x).strip().capitalize() for x in direct if x]
    summary = masked_info.get("captured_summary")
    if isinstance(summary, dict) and isinstance(summary.get("enemy_lost"), list):
        return [str(x).strip().capitalize() for x in summary["enemy_lost"] if x]
    return []


def _extract_my_captured_list(masked_info: dict[str, Any]) -> list[str]:
    direct = masked_info.get("my_captured")
    if isinstance(direct, list):
        return [str(x).strip().capitalize() for x in direct if x]
    summary = masked_info.get("captured_summary")
    if isinstance(summary, dict) and isinstance(summary.get("self_lost"), list):
        return [str(x).strip().capitalize() for x in summary["self_lost"] if x]
    return []


def _should_skip_api_call(
    masked_info: dict[str, Any],
    target_piece: str,
) -> tuple[bool, dict[str, float], str, str]:
    """Skip Gemini API only when target pieces are all visible or all eliminated."""
    visible_enemy = masked_info.get("visible_enemy_pieces") or {}
    enemy_captured = _extract_enemy_captured_list(masked_info)
    events = masked_info.get("recent_events") or []

    seen_squares: list[str] = []
    if isinstance(visible_enemy, dict):
        for sq, p_type in visible_enemy.items():
            sq_clean = str(sq).strip().lower()
            if sq_clean in ALL_SQUARES_SET and str(p_type).strip().capitalize() == target_piece:
                seen_squares.append(sq_clean)

    events_list = [str(ev) for ev in events] if isinstance(events, list) else []
    events_text = "\n".join(events_list)
    events_lower = events_text.lower()
    has_promotion = ("promot" in events_lower) or ("升變" in events_text)

    max_count = PIECE_BASE_COUNTS.get(target_piece)

    captured_target_count = 0
    if enemy_captured:
        captured_target_count = sum(1 for p in enemy_captured if p == target_piece)
    else:
        t_low = target_piece.lower()
        enemy_capture_patterns = [
            rf"\benemy\s+{t_low}\b.*\bcaptured\b",
            rf"\bcaptured\b.*\benemy\s+{t_low}\b",
            rf"吃掉.*{target_piece}",
            rf"敵方.*{target_piece}.*被吃",
        ]
        for ev in events_list:
            ev_low = ev.lower()
            if any(
                re.search(pat, ev_low if pat.isascii() else ev)
                for pat in enemy_capture_patterns
            ):
                captured_target_count += 1

    if (
        not has_promotion
        and max_count is not None
        and (len(seen_squares) + captured_target_count) >= max_count
        and len(seen_squares) > 0
    ):
        weights = {sq: (1.0 if sq in seen_squares else 0.0) for sq in ALL_SQUARES}
        return (
            True,
            weights,
            f"all surviving {target_piece} visible at {seen_squares} (captured={captured_target_count})",
            f"敵方 {target_piece} 已全部在你的視野內（{', '.join(seen_squares)}），不需要預測，本次不扣除預測次數。",
        )

    if (
        not has_promotion
        and max_count is not None
        and captured_target_count >= max_count
        and len(seen_squares) == 0
    ):
        weights = {sq: 0.0 for sq in ALL_SQUARES}
        return (
            True,
            weights,
            f"all {target_piece} eliminated ({captured_target_count}/{max_count})",
            f"敵方 {target_piece} 已全數被吃掉，不需要預測，本次不扣除預測次數。",
        )

    return False, {}, "", ""


def build_user_prompt(
    masked_info: dict[str, Any],
    target_piece: str,
    forbidden_squares: list[str],
    candidate_squares: list[str],
) -> str:
    my_pieces = masked_info.get("my_pieces") or {}
    visible_enemy = masked_info.get("visible_enemy_pieces") or {}
    visible_empty = masked_info.get("visible_empty_squares") or []
    my_captured = _extract_my_captured_list(masked_info)
    enemy_captured = _extract_enemy_captured_list(masked_info)
    events = masked_info.get("recent_events") or []

    lines = [
        f"視角：{masked_info.get('viewer_color', 'unknown')}",
        f"回合：{masked_info.get('turn_number', 0)}",
        f"指定預測的敵方棋種（target_piece）：{target_piece}",
        f"我方棋子：{my_pieces}",
        f"可見敵方棋子：{visible_enemy}",
        f"我方已陣亡棋子（自己被吃）：{my_captured}",
        f"敵方已陣亡棋子（對方被吃）：{enemy_captured}",
        f"可見空格：{visible_empty}",
        f"排除清單（必為 0）：{forbidden_squares}",
        f"合理候選格（僅限從中分配權重）：{candidate_squares}",
        "事件紀錄：",
    ]

    if isinstance(events, list) and events:
        for ev in events[-30:]:
            lines.append(f"- {ev}")
    else:
        lines.append("- （尚無事件紀錄）")

    lines.append(
        f"\n請針對 target_piece（{target_piece}），僅從合理候選格中輸出相對權重（weights）與可能升變格（promotion_squares）。"
    )
    return "\n".join(lines)


def guess_piece_probabilities(
    masked_info: dict[str, Any],
    model: str | None = None,
) -> dict[str, Any]:
    target_piece = _canonical_target(
        masked_info.get("target_piece") or masked_info.get("target")
    )
    viewer_color = str(masked_info.get("viewer_color", "white")).strip().lower()
    forbidden = _extract_forbidden_squares(masked_info)

    should_skip, fixed_weights, skip_reason, skip_notice = _should_skip_api_call(masked_info, target_piece)
    if should_skip:
        print(f"[AI Guesser] skipped API ({skip_reason}) -> 0 tokens used")
        result = normalize_prediction(
            target_piece=target_piece,
            raw_weights=fixed_weights,
            raw_promotion_squares=[],
            forbidden=set(),
            allowed_candidates=ALL_SQUARES_SET,
            viewer_color=viewer_color,
        )
        result["skipped"] = True
        result["notice"] = skip_notice
        return result

    candidates = _compute_candidate_squares(masked_info, target_piece, forbidden)
    candidate_set = set(candidates)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")

    if not api_key.isascii():
        raise RuntimeError("GEMINI_API_KEY contains non-ASCII characters")

    primary_model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    secondary_model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.6-flash")
    models_to_try = [primary_model]
    if secondary_model and secondary_model != primary_model:
        models_to_try.append(secondary_model)

    prompt = build_user_prompt(
        masked_info=masked_info,
        target_piece=target_piece,
        forbidden_squares=sorted(forbidden),
        candidate_squares=candidates,
    )

    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=10000),
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to initialize Gemini client: {exc}") from exc

    errors: list[str] = []
    for idx, m_name in enumerate(models_to_try):
        start = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=m_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=GeminiPredictionPayload,
                    temperature=0.3,
                ),
            )
            elapsed = time.perf_counter() - start
            parsed = GeminiPredictionPayload.model_validate_json(response.text or "{}")
            print(
                f"[AI Guesser] model={m_name} (slot {idx + 1}/{len(models_to_try)}) "
                f"target={target_piece} latency={elapsed:.2f}s"
            )
            return normalize_prediction(
                target_piece=target_piece,
                raw_weights=parsed.weights,
                raw_promotion_squares=parsed.promotion_squares,
                forbidden=forbidden,
                allowed_candidates=candidate_set,
                viewer_color=viewer_color,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - start
            msg = f"{m_name}: {exc}"
            errors.append(msg)
            print(
                f"[AI Guesser] model={m_name} failed after {elapsed:.2f}s ({exc})"
                + (" -> trying next model" if idx + 1 < len(models_to_try) else "")
            )

    raise RuntimeError(f"All Gemini models failed: {' | '.join(errors)}")