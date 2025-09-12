"""Core data types for Hive game."""

from enum import IntEnum
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# Axial hex coordinate
Hex = Tuple[int, int]  # (q, r), with s = -q-r implicit


class Color(IntEnum):
    WHITE = 0
    BLACK = 1


class Piece(IntEnum):
    QUEEN = 0
    ANT = 1
    SPIDER = 2
    BEETLE = 3
    GRASSHOPPER = 4


@dataclass(frozen=True)
class Bug:
    color: Color
    kind: Piece

    def __repr__(self) -> str:
        color_str = "W" if self.color == Color.WHITE else "B"
        piece_names = {
            Piece.QUEEN: "Q",
            Piece.ANT: "A",
            Piece.SPIDER: "S",
            Piece.BEETLE: "B",
            Piece.GRASSHOPPER: "G",
        }
        return f"{color_str}{piece_names[self.kind]}"


Stack = List[Bug]  # bottom .. top
Board = Dict[Hex, Stack]


@dataclass
class Reserves:
    counts: Dict[Tuple[Color, Piece], int]

    @classmethod
    def initial(cls) -> "Reserves":
        """Create initial reserve counts for base Hive."""
        counts = {}
        for color in [Color.WHITE, Color.BLACK]:
            counts[(color, Piece.QUEEN)] = 1
            counts[(color, Piece.ANT)] = 3
            counts[(color, Piece.SPIDER)] = 2
            counts[(color, Piece.BEETLE)] = 2
            counts[(color, Piece.GRASSHOPPER)] = 3
        return cls(counts)

    def get(self, color: Color, piece: Piece) -> int:
        """Get count of pieces in reserve."""
        return self.counts.get((color, piece), 0)

    def remove(self, color: Color, piece: Piece) -> None:
        """Remove a piece from reserves."""
        key = (color, piece)
        if self.counts.get(key, 0) > 0:
            self.counts[key] -= 1
    
    def copy(self) -> "Reserves":
        """Create a copy of the reserves."""
        return Reserves(self.counts.copy())


@dataclass
class GameState:
    board: Board
    reserves: Reserves
    to_move: Color
    white_queen_placed: bool
    black_queen_placed: bool
    ply: int

    @classmethod
    def initial(cls) -> "GameState":
        """Create initial game state."""
        return cls(
            board={},
            reserves=Reserves.initial(),
            to_move=Color.WHITE,
            white_queen_placed=False,
            black_queen_placed=False,
            ply=0,
        )

    def queen_placed(self, color: Color) -> bool:
        """Check if queen has been placed for given color."""
        if color == Color.WHITE:
            return self.white_queen_placed
        return self.black_queen_placed

    def set_queen_placed(self, color: Color) -> None:
        """Mark queen as placed for given color."""
        if color == Color.WHITE:
            self.white_queen_placed = True
        else:
            self.black_queen_placed = True


class MoveKind(IntEnum):
    PLACE = 0  # from bench
    STEP = 1  # queen step, ground slide 1
    JUMP = 2  # grasshopper line jump
    CLIMB = 3  # beetle step onto top
    SPIDER3 = 4  # exactly 3-step ground slide


@dataclass(frozen=True)
class Move:
    kind: MoveKind
    src: Optional[Hex]  # None for placements
    dst: Hex
    piece: Piece
    path: Optional[Tuple[Hex, ...]] = None  # use for SPIDER3 if desired

    def __repr__(self) -> str:
        if self.kind == MoveKind.PLACE:
            return f"Place {self.piece.name} at {self.dst}"
        return f"Move {self.piece.name} from {self.src} to {self.dst}"
