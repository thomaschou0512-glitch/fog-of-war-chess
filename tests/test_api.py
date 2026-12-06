import pytest
from fastapi.testclient import TestClient

import app as app_module

client = TestClient(app_module.app)


@pytest.fixture(autouse=True)
def fresh_game():
    app_module.session.reset()
    yield


def move(uci):
    return client.post("/api/move", json={"uci": uci})


def test_initial_state():
    s = client.get("/api/state").json()
    assert s["active_turn"] == "white"
    assert s["winner"] is None
    assert s["predict_remaining"] == {"white": 3, "black": 3}


def test_legal_move_switches_turn():
    assert move("e2e4").json()["active_turn"] == "black"


def test_illegal_move_rejected():
    assert move("e2e5").status_code == 400
    assert move("a1a2").status_code == 400  # own pawn in the way
    assert move("zzzz").status_code == 400


def test_capture_ledger_comes_from_engine():
    for u in ("e2e4", "d7d5", "e4d5"):
        move(u)
    s = client.get("/api/state").json()
    assert s["captured"]["black"] == ["Pawn"]
    assert s["captured"]["white"] == []
    assert app_module.session.engine.captured_pieces[app_module.chess.BLACK] == ["Pawn"]


def test_captured_list_sorted_by_value():
    app_module.session.engine.captured_pieces[app_module.chess.WHITE] = ["Pawn", "Queen", "Knight"]
    assert app_module.session.captured_white == ["Queen", "Knight", "Pawn"]


def test_reset_clears_captures():
    for u in ("e2e4", "d7d5", "e4d5"):
        move(u)
    client.post("/api/reset")
    s = client.get("/api/state").json()
    assert s["captured"] == {"white": [], "black": []}


def test_invalid_target_piece_rejected():
    assert client.post("/api/config", json={"target_piece": "Pawn"}).status_code == 400
    assert client.post("/api/config", json={"target_piece": "knight"}).status_code == 200
