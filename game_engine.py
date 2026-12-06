"""Fog-of-war chess rules. Pure game logic: no UI and no API calls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import chess

PIECE_NAMES: dict[chess.PieceType, str] = {
    chess.PAWN: "Pawn",
    chess.KNIGHT: "Knight",
    chess.BISHOP: "Bishop",
    chess.ROOK: "Rook",
    chess.QUEEN: "Queen",
    chess.KING: "King",
}

_PIECE_EN: dict[chess.PieceType, str] = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}

_COLOR_EN: dict[chess.Color, str] = {
    chess.WHITE: "White",
    chess.BLACK: "Black",
}


@dataclass(frozen=True)
class _MoveEvent:
    turn: int
    mover: chess.Color
    piece_type: chess.PieceType
    from_sq: int
    to_sq: int
    captured_piece: Optional[chess.Piece]
    capture_sq: Optional[int]


class FogOfWarChessEngine:
    """Standard chess board with fog-of-war move, vision, and information rules.

    Being in check does not restrict moves, and capturing the enemy king wins.
    Castling still has to be legal.
    """

    def __init__(self) -> None:
        self.board = chess.Board()
        self.turn_number = self.board.fullmove_number
        # Pieces already removed from the board, grouped by the captured piece's color.
        self.captured_pieces: dict[chess.Color, list[str]] = {
            chess.WHITE: [],
            chess.BLACK: [],
        }
        self._events: list[_MoveEvent] = []
        self.event_log: list[str] = []
        # Immutable perspective logs recorded at the exact moment each move occurs.
        self.viewer_events: dict[chess.Color, list[str]] = {
            chess.WHITE: [],
            chess.BLACK: [],
        }

    def get_pseudo_legal_moves(self, color: chess.Color) -> list[chess.Move]:
        """Return every fog-of-war move for ``color``.

        Uses ``generate_pseudo_legal_moves`` so check can be ignored and the
        enemy king can be captured. Moves onto friendly pieces are dropped.
        Legal castling moves are kept.
        """
        board = self.board.copy(stack=False)
        board.turn = color
        moves: list[chess.Move] = []
        for move in board.generate_pseudo_legal_moves():
            target = board.piece_at(move.to_square)
            if target is not None and target.color == color:
                continue
            moves.append(move)
        return moves

    def push_move(self, move: chess.Move) -> None:
        """Play ``move``, then record captures and immutable viewer-specific logs."""
        board = self.board
        mover = board.turn
        piece = board.piece_at(move.from_square)
        if piece is None:
            raise ValueError(f"no piece on {chess.square_name(move.from_square)}")

        turn = self.turn_number
        captured, capture_sq = self._captured_info(move)
        board.push(move)

        if captured is not None:
            self.captured_pieces[captured.color].append(PIECE_NAMES[captured.piece_type])

        event = _MoveEvent(
            turn=turn,
            mover=mover,
            piece_type=piece.piece_type,
            from_sq=move.from_square,
            to_sq=move.to_square,
            captured_piece=captured,
            capture_sq=capture_sq,
        )
        self._events.append(event)

        # Keep an objective log attribute if anything inspects it directly.
        mover_name = _COLOR_EN[mover]
        piece_name = _PIECE_EN[piece.piece_type]
        from_name = chess.square_name(move.from_square)
        to_name = chess.square_name(move.to_square)
        if captured is not None:
            cap_name = _PIECE_EN[captured.piece_type]
            cap_sq_name = chess.square_name(capture_sq) if capture_sq is not None else to_name
            self.event_log.append(
                f"Turn {turn}: {mover_name} {piece_name} moved {from_name}->{to_name} "
                f"and captured {cap_name} on {cap_sq_name}."
            )
        else:
            self.event_log.append(
                f"Turn {turn}: {mover_name} {piece_name} moved {from_name}->{to_name}."
            )

        # Freeze the event description for each side using their immediate post-move vision.
        for color in (chess.WHITE, chess.BLACK):
            vis = self.get_visible_squares(color)
            self.viewer_events[color].append(self._render_single_event(event, color, vis))

        self.turn_number = self.board.fullmove_number

    def _captured_info(self, move: chess.Move) -> tuple[Optional[chess.Piece], Optional[int]]:
        board = self.board
        if board.is_en_passant(move):
            offset = -8 if board.turn == chess.WHITE else 8
            cap_sq = move.to_square + offset
            return board.piece_at(cap_sq), cap_sq
        if board.is_capture(move):
            return board.piece_at(move.to_square), move.to_square
        return None, None

    def check_winner(self) -> Optional[chess.Color]:
        """Return the side that captured the enemy king, or ``None``."""
        if self.board.king(chess.BLACK) is None:
            return chess.WHITE
        if self.board.king(chess.WHITE) is None:
            return chess.BLACK
        return None

    def get_visible_squares(self, color: chess.Color) -> set[int]:
        """Squares ``color`` can currently see.

        Includes friendly piece squares and destination squares of moves ``color``
        can actually make right now.
        """
        visible: set[int] = set(chess.SquareSet(self.board.occupied_co[color]))
        for move in self.get_pseudo_legal_moves(color):
            visible.add(move.to_square)
        return visible

    def _render_single_event(
        self, ev: _MoveEvent, viewer: chess.Color, visible: set[int]
    ) -> str:
        """Render a single move event from ``viewer``'s immediate perspective."""
        piece_name = _PIECE_EN[ev.piece_type]
        from_name = chess.square_name(ev.from_sq)
        to_name = chess.square_name(ev.to_sq)

        if ev.mover == viewer:
            if ev.captured_piece is not None:
                cap_name = _PIECE_EN[ev.captured_piece.piece_type]
                cap_sq_name = (
                    chess.square_name(ev.capture_sq)
                    if ev.capture_sq is not None
                    else to_name
                )
                return (
                    f"Turn {ev.turn}: Your {piece_name} moved {from_name}->{to_name} "
                    f"and captured enemy {cap_name} on {cap_sq_name}."
                )
            return f"Turn {ev.turn}: Your {piece_name} moved {from_name}->{to_name}."

        enemy_name = _COLOR_EN[ev.mover]
        from_vis = ev.from_sq in visible
        to_vis = ev.to_sq in visible
        cap_vis = ev.capture_sq in visible if ev.capture_sq is not None else False

        if ev.captured_piece is not None:
            cap_name = _PIECE_EN[ev.captured_piece.piece_type]
            cap_sq_name = (
                chess.square_name(ev.capture_sq)
                if ev.capture_sq is not None
                else to_name
            )
            if ev.captured_piece.color == viewer:
                capturer = self.board.piece_at(ev.to_sq)
                if (
                    to_vis
                    and capturer is not None
                    and capturer.color == ev.mover
                    and capturer.piece_type == ev.piece_type
                ):
                    return (
                        f"Turn {ev.turn}: {enemy_name} {piece_name} captured your "
                        f"{cap_name} on {cap_sq_name}."
                    )
                return f"Turn {ev.turn}: Your {cap_name} on {cap_sq_name} was captured."
            if cap_vis or to_vis:
                return f"Turn {ev.turn}: A capture occurred on {cap_sq_name}."
            return f"Turn {ev.turn}: A capture occurred somewhere in the fog."

        if from_vis and to_vis:
            return f"Turn {ev.turn}: {enemy_name} {piece_name} moved {from_name}->{to_name}."
        if to_vis:
            return f"Turn {ev.turn}: {enemy_name} {piece_name} moved to {to_name}."
        if from_vis:
            return f"Turn {ev.turn}: {enemy_name} {piece_name} left {from_name}."
        return f"Turn {ev.turn}: Enemy activity occurred in the fog."

    def get_masked_board_info(self, color: chess.Color, target_piece_name: str) -> dict:
        """Pack board information ``color`` is allowed to know.

        Enemy coordinates outside ``get_visible_squares`` are omitted.
        """
        visible = self.get_visible_squares(color)
        my_pieces: dict[str, str] = {}
        visible_enemy_pieces: dict[str, str] = {}
        visible_empty_squares: list[str] = []

        for square in sorted(visible):
            square_name = chess.square_name(square)
            piece = self.board.piece_at(square)
            if piece is None:
                visible_empty_squares.append(square_name)
            elif piece.color == color:
                my_pieces[square_name] = PIECE_NAMES[piece.piece_type]
            else:
                visible_enemy_pieces[square_name] = PIECE_NAMES[piece.piece_type]

        return {
            "turn_number": self.turn_number,
            "player_color": "white" if color == chess.WHITE else "black",
            "target_piece": target_piece_name,
            "my_pieces": my_pieces,
            "visible_enemy_pieces": visible_enemy_pieces,
            "visible_empty_squares": visible_empty_squares,
            "confirmed_captured_enemies": list(self.captured_pieces[not color]),
            "recent_events": list(self.viewer_events[color]),
        }


if __name__ == "__main__":
    import pprint

    engine = FogOfWarChessEngine()
    view_color = chess.WHITE
    target_piece = "Queen"

    print("Controls:")
    print("  Enter a UCI move (e.g., e2e4, g1f3, e7e5) -> make a move")
    print("  Enter w / b -> switch vision view to White / Black")
    print("  Enter t <PieceName> -> change target piece (e.g., t Knight, t King, t Queen)")
    print("  Enter quit -> exit test\n")

    while True:
        winner = engine.check_winner()
        if winner is not None:
            winner_name = "White" if winner == chess.WHITE else "Black"
            print(f"\n=== Game Over! Winner: {winner_name} ===")
            break

        active_side = "White" if engine.board.turn == chess.WHITE else "Black"
        viewing_side = "White" if view_color == chess.WHITE else "Black"
        info = engine.get_masked_board_info(view_color, target_piece)

        print("-" * 50)
        print(
            f"Current turn: {active_side} | Viewing as: {viewing_side} | Target piece: {target_piece}"
        )
        print(f"Visible squares count: {len(engine.get_visible_squares(view_color))}")
        print("Masked board info:")
        pprint.pp(info)

        cmd = input("\nEnter command or UCI move: ").strip()
        if not cmd:
            continue
        if cmd.lower() == "quit":
            break
        if cmd.lower() == "w":
            view_color = chess.WHITE
            continue
        if cmd.lower() == "b":
            view_color = chess.BLACK
            continue
        if cmd.lower().startswith("t "):
            target_piece = cmd[2:].strip() or "Queen"
            continue

        try:
            move = chess.Move.from_uci(cmd.lower())
        except ValueError:
            print("Invalid format. Please enter a UCI move like e2e4.")
            continue

        legal_moves = engine.get_pseudo_legal_moves(engine.board.turn)
        if move not in legal_moves:
            print("Illegal move under fog-of-war rules. Try again.")
            continue

        engine.push_move(move)