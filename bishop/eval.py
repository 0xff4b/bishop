"""Inference engine and evaluation suite:
  - DeepMind 10,000-puzzle exact-sequence accuracy (matches d3xvn/pawn protocol)
  - Direct Head-to-Head match between two models (e.g. Bishop vs Pawn)
  - Stockfish UCI_Elo benchmark (matches d3xvn/pawn play.py)
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import numpy as np
import torch

from bishop.board import encode_fen, uci_to_idx


def encode_boards(boards: list[chess.Board]) -> tuple[np.ndarray, np.ndarray, list[bool]]:
    enc = [encode_fen(b.fen()) for b in boards]
    pieces = np.stack([e[0] for e in enc]).astype(np.int64)
    aux = np.array([(e[1], e[2]) for e in enc], dtype=np.int64)
    return pieces, aux, [e[3] for e in enc]


def legal_moves(board: chess.Board, flip: bool, include_underpromo: bool = True) -> list[tuple[int, chess.Move]]:
    out = []
    for mv in board.legal_moves:
        if not include_underpromo and mv.promotion and mv.promotion != chess.QUEEN:
            continue
        out.append((uci_to_idx(mv.uci(), flip, include_underpromo=include_underpromo), mv))
    return out


class Engine:
    """Batched searchless chess engine wrapper for any Bishop or Pawn PyTorch model."""

    def __init__(self, model: torch.nn.Module, device: str | torch.device | None = None, batch: int = 512):
        self.model = model
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.batch = batch
        self.supports_underpromo = getattr(model, "supports_underpromo", True)

    @torch.inference_mode()
    def predict(self, boards: list[chess.Board]) -> tuple[np.ndarray, np.ndarray, list[bool]]:
        pieces, aux, flips = encode_boards(boards)
        pol_list, val_list = [], []
        self.model.eval()
        for i in range(0, len(boards), self.batch):
            b_t = torch.from_numpy(pieces[i : i + self.batch]).to(self.device)
            a_t = torch.from_numpy(aux[i : i + self.batch]).to(self.device)
            out = self.model(b_t, a_t)
            pol, val_prob = out[0], out[1]
            # If model returns raw value logits instead of prob, check via predict_value_prob hook
            if hasattr(self.model, "value_prob"):
                val_prob = self.model.value_prob(val_prob)
            pol_list.append(pol.float().cpu().numpy())
            val_list.append(val_prob.float().cpu().numpy())
        return np.concatenate(pol_list, axis=0), np.concatenate(val_list, axis=0), flips

    def best_moves(
        self,
        boards: list[chess.Board],
        temperature: float = 0.0,
        rng: np.random.Generator | None = None,
        avoid_repetition: bool = False,
    ) -> list[chess.Move]:
        if not boards:
            return []
        pol, val, flips = self.predict(boards)
        out = []
        for b, logits, v, flip in zip(boards, pol, val, flips):
            legal = legal_moves(b, flip, include_underpromo=self.supports_underpromo)
            if avoid_repetition and v > 0.6:
                fresh = []
                for idx, mv in legal:
                    b.push(mv)
                    if not b.is_repetition(2):
                        fresh.append((idx, mv))
                    b.pop()
                legal = fresh or legal
            scores = logits[[idx for idx, _ in legal]]
            if temperature > 0.0:
                p = np.exp((scores - scores.max()) / temperature)
                k = int((rng or np.random.default_rng()).choice(len(legal), p=p / p.sum()))
            else:
                k = int(scores.argmax())
            out.append(legal[k][1])
        return out


def puzzle_accuracy(
    engine: Engine,
    path: str = "data/puzzles.csv",
    limit: int | None = None,
) -> tuple[float, dict[str, tuple[float, int]]]:
    """DeepMind exact-sequence puzzle protocol (identical to d3xvn/pawn)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))[:limit]
    boards = [chess.Board(r["FEN"]) for r in rows]
    moves = [r["Moves"].split() for r in rows]
    solved: list[bool | None] = [None] * len(rows)
    ply = 0
    while True:
        active = [i for i in range(len(rows)) if solved[i] is None]
        if not active:
            break
        need = []
        for i in active:
            if ply >= len(moves[i]):
                solved[i] = True
            elif ply % 2 == 0:
                boards[i].push_uci(moves[i][ply])
            else:
                need.append(i)
        if need:
            for i, mv in zip(need, engine.best_moves([boards[i] for i in need])):
                if mv.uci() != moves[i][ply]:
                    boards[i].push(mv)
                    solved[i] = boards[i].is_checkmate()
                else:
                    boards[i].push(mv)
        ply += 1
    ratings = np.array([int(r["Rating"]) for r in rows])
    solved_arr = np.array(solved, dtype=bool)
    bands: dict[str, tuple[float, int]] = {}
    for lo in range(0, 3200, 400):
        m = (ratings >= lo) & (ratings < lo + 400)
        if m.any():
            bands[f"{lo}-{lo + 399}"] = (float(solved_arr[m].mean()), int(m.sum()))
    return float(solved_arr.mean()), bands


def head_to_head(
    engine_a: Engine,
    engine_b: Engine,
    games: int = 200,
    open_plies: int = 8,
    temp: float = 0.6,
    avoid_repetition: bool = True,
    seed: int = 42,
) -> dict:
    """Play paired color-swapped games between engine_a and engine_b.

    Each opening is generated by sampling `open_plies` moves with temperature from
    engine_b (or alternating), then played twice with colors swapped so both engines
    play White and Black from the exact same opening positions.
    """
    assert games % 2 == 0, "games must be even for paired color-swapped matches"
    n_pairs = games // 2
    rng = np.random.default_rng(seed)

    # Generate diverse legal opening positions
    openings = [chess.Board() for _ in range(n_pairs)]
    for ply in range(open_plies):
        live = [i for i, b in enumerate(openings) if not b.is_game_over()]
        if not live:
            break
        mover = engine_a if ply % 2 == 0 else engine_b
        picks = mover.best_moves([openings[i] for i in live], temperature=temp, rng=rng)
        for i, mv in zip(live, picks):
            openings[i].push(mv)

    # Duplicate each opening with swapped colors
    boards = []
    a_white = []
    for b in openings:
        boards.append(b.copy())
        a_white.append(True)
        boards.append(b.copy())
        a_white.append(False)

    while True:
        live = [i for i, b in enumerate(boards) if not b.is_game_over(claim_draw=True) and b.ply() < 400]
        if not live:
            break
        a_turn = [i for i in live if (boards[i].turn == chess.WHITE) == a_white[i]]
        b_turn = [i for i in live if (boards[i].turn == chess.WHITE) != a_white[i]]
        if a_turn:
            for i, mv in zip(a_turn, engine_a.best_moves([boards[i] for i in a_turn], 0.0, None, avoid_repetition)):
                boards[i].push(mv)
        if b_turn:
            for i, mv in zip(b_turn, engine_b.best_moves([boards[i] for i in b_turn], 0.0, None, avoid_repetition)):
                boards[i].push(mv)

    w = d = l = 0
    draws = Counter()
    for b, aw in zip(boards, a_white):
        out = b.outcome(claim_draw=True)
        if out is None or out.winner is None:
            d += 1
            draws[out.termination.name.lower() if out else "move_cap"] += 1
        elif out.winner == (chess.WHITE if aw else chess.BLACK):
            w += 1
        else:
            l += 1

    score = (w + 0.5 * d) / games
    elo_diff = 400.0 * math.log10(max(score, 1e-4) / max(1.0 - score, 1e-4))
    return {"wins": w, "draws": d, "losses": l, "score": score, "elo_diff": elo_diff, "draw_types": dict(draws)}


def play_stockfish_level(
    engine: Engine,
    level: int,
    games: int = 100,
    movetime: float = 0.05,
    open_plies: int = 8,
    temp: float = 0.5,
    seed: int = 0,
    avoid_repetition: bool = True,
) -> tuple[int, int, int, float, Counter]:
    rng = np.random.default_rng(seed)
    sfs = [chess.engine.SimpleEngine.popen_uci("stockfish") for _ in range(games)]
    for sf in sfs:
        sf.configure({"UCI_LimitStrength": True, "UCI_Elo": level, "Threads": 1, "Hash": 16})
    boards = [chess.Board() for _ in range(games)]
    model_white = [i % 2 == 0 for i in range(games)]
    limit = chess.engine.Limit(time=movetime)
    try:
        with ThreadPoolExecutor(16) as pool:
            while True:
                live = [i for i, b in enumerate(boards) if not b.is_game_over(claim_draw=True) and b.ply() < 400]
                if not live:
                    break
                mine = [i for i in live if (boards[i].turn == chess.WHITE) == model_white[i]]
                mine_set = set(mine)
                theirs = [i for i in live if i not in mine_set]
                opening = [i for i in mine if boards[i].ply() < open_plies]
                rest = [i for i in mine if boards[i].ply() >= open_plies]
                for group, t in ((opening, temp), (rest, 0.0)):
                    if group:
                        picks = engine.best_moves([boards[i] for i in group], t, rng, avoid_repetition)
                        for i, mv in zip(group, picks):
                            boards[i].push(mv)
                if theirs:
                    for i, res in zip(theirs, pool.map(lambda idx: sfs[idx].play(boards[idx], limit), theirs)):
                        boards[i].push(res.move)
    finally:
        for sf in sfs:
            sf.quit()
    w = d = l = 0
    draws = Counter()
    for b, white in zip(boards, model_white):
        out = b.outcome(claim_draw=True)
        if out is None or out.winner is None:
            d += 1
            draws[out.termination.name.lower() if out else "move_cap"] += 1
        elif out.winner == (chess.WHITE if white else chess.BLACK):
            w += 1
        else:
            l += 1
    score = (w + 0.5 * d) / games
    return w, d, l, score, draws


def mle_elo(results: list[tuple[int, float, int]]) -> int:
    best, best_ll = 1500, -1e18
    for r in range(600, 3400):
        ll = 0.0
        for opp, s, n in results:
            p = 1.0 / (1.0 + 10.0 ** ((opp - r) / 400.0))
            ll += n * (s * math.log(p) + (1.0 - s) * math.log(1.0 - p))
        if ll > best_ll:
            best, best_ll = r, ll
    return best
