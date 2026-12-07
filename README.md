# Fog-of-War Chess 迷霧西洋棋

一個以 Python 實作的**迷霧西洋棋**（Fog-of-War Chess）網頁遊戲，內建由 Google Gemini 驅動的「敵方棋子位置機率推測」功能，幫你在看不見對手的情況下判斷威脅。

## 遊戲規則

- 你只能看到自己棋子「可移動 / 可攻擊」到的格子，其餘區域被迷霧覆蓋。
- 看不見的敵方棋子不會顯示，你只能靠事件紀錄（例如被吃子）與推理來判斷。
- **沒有將軍限制**：被將軍時不必應將，也可以走入被攻擊的格子。
- **吃掉對方的王即獲勝**。
- 王車易位仍須符合合法條件；兵走到底線可選擇升變為皇后、車、象或馬。
- 兩位玩家在同一台電腦上輪流操作；畫面目前同時顯示白方與黑方視角。

## AI 機率推測

選擇一種目標棋種（Queen / Rook / Bishop / Knight / King），按下預測後：

1. `game_engine.py` 先依規則決定你「知道什麼」（可見格、已陣亡棋子、事件紀錄）。
2. `ai_guesser.py` 以確定性邏輯排除不可能的格子（目前看得見的格子，以及王不可能出現的對方底線）。
3. 剩餘候選格交給 Gemini 估算相對權重，結果以機率熱度顯示在棋盤上。

每位玩家每局最多可使用 3 次 AI 預測。主模型失敗時會自動切換到備援模型；沒有 API Key 時遊戲本身仍可正常進行，只有預測功能無法使用。

## 專案結構

| 檔案 | 說明 |
| --- | --- |
| `app.py` | FastAPI 後端 + 內嵌前端頁面（HTML/JS） |
| `game_engine.py` | 迷霧西洋棋規則，純邏輯，不含 UI 與 API 呼叫 |
| `ai_guesser.py` | Gemini 機率推測與不可能格剪枝 |
| `tests/` | pytest 測試（規則引擎與 API） |
| `requirements.txt` / `requirements-dev.txt` | 執行 / 開發所需套件 |
| `.env.example` | 環境變數範本 |

## 安裝與執行

需求：Python 3.10+ 與 [Google AI Studio API Key](https://aistudio.google.com/apikey)。

```bash
git clone https://github.com/thomaschou0512-glitch/fog-of-war-chess.git
cd fog-of-war-chess

python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # Windows: copy .env.example .env
# 編輯 .env，填入 GEMINI_API_KEY

python -m uvicorn app:app --reload --port 8001
```

開啟瀏覽器前往 <http://127.0.0.1:8001>。

### 環境變數

| 變數 | 說明 | 預設 |
| --- | --- | --- |
| `GEMINI_API_KEY` | Google AI Studio API Key（必填，僅 AI 預測需要） | — |
| `GEMINI_MODEL` | 主模型 | `gemini-3.5-flash-lite` |
| `GEMINI_FALLBACK_MODEL` | 備援模型 | `gemini-3.6-flash` |

> ⚠️ 請勿提交 `.env`；它已列在 `.gitignore`。

## 測試

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## API

| Method | Path | 說明 |
| --- | --- | --- |
| GET | `/api/state` | 取得目前局面 |
| POST | `/api/move` | 走子（UCI，如 `e2e4`） |
| POST | `/api/config` | 設定目標棋種 |
| POST | `/api/predict` | 觸發 AI 預測 |
| POST | `/api/predict/clear` | 清除預測 |
| POST | `/api/reset` | 重新開局 |
