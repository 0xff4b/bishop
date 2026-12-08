"""Board encoding, move indexing (including underpromotions), and eval helpers.

Everything is canonicalized to the side to move: when Black is to move, ranks
are mirrored (`sq ^ 56`) and piece colors are swapped so the model always plays
"up the board" (from rank 1 toward rank 8). Squares are indexed a1=0 .. h8=63.

Move space (`N_MOVES = 4162`):
  - `0..4095`: `from_sq * 64 + to_sq` (covers all normal moves + queen promotions)
  - `4096..4161`: 66 underpromotion slots = 22 pawn-promotion (from_file, to_file)
    transitions on rank 7 -> rank 8 × 3 pieces (`n`, `b`, `r`).
"""

from __future__ import annotations

import math
import numpy as np

PIECES = "PNBRQK"
OWN = {c: i + 1 for i, c in enumerate(PIECES)}  # 1..6
OPP = {c: i + 7 for i, c in enumerate(PIECES)}  # 7..12
N_PIECE = 13
N_CASTLE = 16
N_EP = 9

# Underpromotion lookup: (from_file, to_file) with |df| <= 1 -> 0..21
_PROMO_TRANSITIONS: list[tuple[int, int]] = []
_PROMO_MAP: dict[tuple[int, int], int] = {}
for _ff in range(8):
    for _df in (-1, 0, 1):
        _tf = _ff + _df
        if 0 <= _tf < 8:
            _PROMO_MAP[(_ff, _tf)] = len(_PROMO_TRANSITIONS)
            _PROMO_TRANSITIONS.append((_ff, _tf))

UNDERPROMO_PIECES = {"n": 0, "b": 1, "r": 2}
N_UNDERPROMO = len(_PROMO_TRANSITIONS) * 3  # 22 * 3 = 66
N_BASE_MOVES = 4096
N_MOVES = N_BASE_MOVES + N_UNDERPROMO  # 4162


def fen_key(fen: str) -> str:
    """Position key matching Pawn/DeepMind's deduplication (board, stm, castle, ep)."""
    return " ".join(fen.split()[:4])


def encode_fen(fen: str) -> tuple[np.ndarray, int, int, bool]:
    """Encode FEN into (pieces[64] uint8, castle_idx 0..15, ep_idx 0..8, flip bool)."""
    parts = fen.split()
    placement, stm, castling, ep = parts[0], parts[1], parts[2], parts[3]
    flip = stm == "b"
    board = np.zeros(64, dtype=np.uint8)
    rank = 7
    file = 0
    for ch in placement:
        if ch == "/":
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            white = ch.isupper()
            p = ch.upper()
            mine = white != flip
            sq = rank * 8 + file
            if flip:
                sq ^= 56
            board[sq] = OWN[p] if mine else OPP[p]
            file += 1
    c = 0
    if castling != "-":
        own_k, own_q, opp_k, opp_q = ("k", "q", "K", "Q") if flip else ("K", "Q", "k", "q")
        c = (
            (own_k in castling)
            | ((own_q in castling) << 1)
            | ((opp_k in castling) << 2)
            | ((opp_q in castling) << 3)
        )
    e = 0 if ep == "-" else ord(ep[0]) - ord("a") + 1
    return board, c, e, flip


def uci_to_idx(uci: str, flip: bool, include_underpromo: bool = True) -> int:
    """Map UCI move string to integer index in 0..4161 (or 0..4095 if include_underpromo=False)."""
    f = (ord(uci[0]) - 97) + 8 * (ord(uci[1]) - 49)
    t = (ord(uci[2]) - 97) + 8 * (ord(uci[3]) - 49)
    if flip:
        f ^= 56
        t ^= 56
    if include_underpromo and len(uci) == 5:
        promo = uci[4].lower()
        if promo in UNDERPROMO_PIECES:
            ff = f & 7
            tf = t & 7
            slot = _PROMO_MAP[(ff, tf)]
            return N_BASE_MOVES + slot * 3 + UNDERPROMO_PIECES[promo]
    return f * 64 + t


def idx_to_squares(idx: int, flip: bool) -> tuple[int, int, str | None]:
    """Invert `uci_to_idx`: returns (from_sq, to_sq, underpromo_char_or_None)."""
    if idx >= N_BASE_MOVES:
        rem = idx - N_BASE_MOVES
        slot, piece_i = divmod(rem, 3)
        ff, tf = _PROMO_TRANSITIONS[slot]
        f = 48 + ff  # rank 7
        t = 56 + tf  # rank 8
        promo = "nbr"[piece_i]
    else:
        f, t = divmod(idx, 64)
        promo = None
    if flip:
        f ^= 56
        t ^= 56
    return f, t, promo


def cp_to_wp(cp: float) -> float:
    """Lichess centipawn -> win-probability curve."""
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def pv_wp_white(pv: dict) -> float:
    """White win probability from a Lichess eval PV dict."""
    if "mate" in pv:
        return 1.0 if pv["mate"] > 0 else 0.0
    return cp_to_wp(pv["cp"])
