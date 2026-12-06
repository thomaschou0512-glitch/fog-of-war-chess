import chess
import pytest

from game_engine import FogOfWarChessEngine


def play(engine, *ucis):
    for uci in ucis:
        move = chess.Move.from_uci(uci)
        assert move in engine.get_pseudo_legal_moves(engine.board.turn), uci
        engine.push_move(move)


def engine_from_fen(fen):
    e = FogOfWarChessEngine()
    e.board = chess.Board(fen)
    return e


def sq(*names):
    return {chess.parse_square(n) for n in names}


# ---- movement rules -------------------------------------------------------

def test_opening_has_20_moves():
    assert len(FogOfWarChessEngine().get_pseudo_legal_moves(chess.WHITE)) == 20


def test_check_does_not_restrict_moves():
    # White king on e1 is in check from the rook on e8, but may ignore it.
    e = engine_from_fen("4r2k/8/8/8/8/8/8/R3K3 w - - 0 1")
    assert chess.Move.from_uci("a1a2") in e.get_pseudo_legal_moves(chess.WHITE)


def test_king_may_step_into_attacked_square():
    e = engine_from_fen("7k/8/8/8/8/8/8/r3K3 w - - 0 1")  # rook attacks the 1st rank
    assert chess.Move.from_uci("e1d1") in e.get_pseudo_legal_moves(chess.WHITE)


def test_cannot_capture_own_piece():
    moves = FogOfWarChessEngine().get_pseudo_legal_moves(chess.WHITE)
    assert chess.Move.from_uci("a1a2") not in moves


def test_castling_kingside_available_and_executes():
    e = engine_from_fen("4k3/8/8/8/8/8/8/4K2R w K - 0 1")
    play(e, "e1g1")
    assert e.board.piece_at(chess.G1).piece_type == chess.KING
    assert e.board.piece_at(chess.F1).piece_type == chess.ROOK


def test_castling_blocked_by_piece():
    e = FogOfWarChessEngine()  # bishop/knight still in the way
    assert chess.Move.from_uci("e1g1") not in e.get_pseudo_legal_moves(chess.WHITE)


# ---- captures / winning ---------------------------------------------------

def test_capture_is_recorded_under_captured_color():
    e = engine_from_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    play(e, "e4d5")
    assert e.captured_pieces[chess.BLACK] == ["Pawn"]
    assert e.captured_pieces[chess.WHITE] == []


def test_en_passant_records_captured_pawn():
    e = engine_from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    play(e, "e5d6")
    assert e.captured_pieces[chess.BLACK] == ["Pawn"]
    assert e.board.piece_at(chess.D5) is None


def test_capturing_king_wins():
    e = engine_from_fen("4k3/8/8/8/8/8/8/4R2K w - - 0 1")
    assert e.check_winner() is None
    play(e, "e1e8")
    assert e.check_winner() == chess.WHITE


def test_promotion_move_is_available():
    e = engine_from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    moves = e.get_pseudo_legal_moves(chess.WHITE)
    for p in "qrbn":
        assert chess.Move.from_uci(f"a7a8{p}") in moves


# ---- fog of war: vision & information ------------------------------------

def test_vision_includes_own_pieces_and_reachable_squares():
    e = FogOfWarChessEngine()
    vis = e.get_visible_squares(chess.WHITE)
    assert sq("a1", "e1", "e2", "e3", "e4", "f3") <= vis
    assert not (sq("e5", "e7", "e8") & vis)


def test_hidden_enemy_not_in_masked_info():
    e = FogOfWarChessEngine()
    info = e.get_masked_board_info(chess.WHITE, "Queen")
    assert info["visible_enemy_pieces"] == {}
    assert "e8" not in info["visible_empty_squares"]
    assert len(info["my_pieces"]) == 16


def test_enemy_becomes_visible_when_attackable():
    e = engine_from_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    info = e.get_masked_board_info(chess.WHITE, "Queen")
    assert info["visible_enemy_pieces"] == {"d5": "Pawn"}


def test_masked_info_never_leaks_unseen_enemy_pieces():
    e = FogOfWarChessEngine()
    play(e, "e2e4", "e7e5", "g1f3", "b8c6")
    for color in (chess.WHITE, chess.BLACK):
        info = e.get_masked_board_info(color, "Knight")
        vis = {chess.square_name(s) for s in e.get_visible_squares(color)}
        assert set(info["visible_enemy_pieces"]) <= vis


def test_viewer_events_are_per_side():
    e = FogOfWarChessEngine()
    play(e, "e2e4")
    assert len(e.viewer_events[chess.WHITE]) == 1
    assert len(e.viewer_events[chess.BLACK]) == 1
    assert e.viewer_events[chess.WHITE] != e.viewer_events[chess.BLACK]
