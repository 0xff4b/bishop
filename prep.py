"""Stream Lichess evaluation JSONL from stdin into flat memmap-friendly shards.

Example (small local dev split, 2M train + 100K val):
    curl -s https://database.lichess.org/lichess_db_eval.jsonl.zst \
      | zstd -dc | uv run prep.py --max 2000000 --shard 1000000 --val 100000

Example (full RunPod run, 180M+ train, depth-filtered):
    curl -s https://database.lichess.org/lichess_db_eval.jsonl.zst \
      | zstd -dc | uv run prep.py --max 180000000 --min-depth 18

Each shard is a directory `shard_XXX/` (or `val/`) containing flat `.npy` arrays:
  - `boards.npy`:  (N, 64) uint8   : canonicalized piece IDs 0..12
  - `aux.npy`:     (N, 2)  uint8   : (castle 0..15, ep 0..8)
  - `pol_idx.npy`: (N, 5)  uint16  : top-5 move indices (0..4161, 65535 = pad)
  - `pol_wp.npy`:  (N, 5)  float16 : raw side-to-move win prob for each PV (NaN = pad)
  - `value.npy`:   (N,)    float16 : best PV side-to-move win probability

Storing raw `pol_wp` instead of pre-baked softmax probabilities lets us experiment
with policy temperature (`tau`), Q-value auxiliary losses, and tactical weighting
at training time without re-running data prep.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
from multiprocessing import Pool

import chess
import numpy as np

from bishop.board import encode_fen, fen_key, pv_wp_white, uci_to_idx

K = 5
PAD_IDX = 65535
CASTLE_KING_TAKES_ROOK = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}

_EXCLUDE: set[str] = set()
_MIN_DEPTH: int = 0


def puzzle_keys(path: str) -> set[str]:
    """Collect every position FEN key appearing in the DeepMind puzzle benchmark."""
    keys: set[str] = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            board = chess.Board(row["FEN"])
            keys.add(fen_key(board.fen()))
            for mv in row["Moves"].split():
                board.push_uci(mv)
                keys.add(fen_key(board.fen()))
    return keys


def _init_worker(keys: set[str], min_depth: int):
    global _EXCLUDE, _MIN_DEPTH
    _EXCLUDE = keys
    _MIN_DEPTH = min_depth


def _parse_chunk(lines: list[str]):
    n = len(lines)
    boards = np.zeros((n, 64), np.uint8)
    aux = np.zeros((n, 2), np.uint8)
    pol_idx = np.full((n, K), PAD_IDX, np.uint16)
    pol_wp = np.full((n, K), np.nan, np.float16)
    value = np.zeros(n, np.float16)
    j = 0
    for line in lines:
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        fen = d.get("fen")
        evals = d.get("evals")
        if not fen or not evals or fen_key(fen) in _EXCLUDE:
            continue
        ev = max(evals, key=lambda e: (e.get("depth", 0), len(e.get("pvs", ()))))
        if ev.get("depth", 0) < _MIN_DEPTH:
            continue
        b, c, e, flip = encode_fen(fen)
        wps, moves = [], []
        seen_moves: set[int] = set()
        for pv in ev.get("pvs", ())[:K]:
            pv_line = pv.get("line")
            if not pv_line:
                continue
            wp = pv_wp_white(pv)
            mv = pv_line.split()[0]
            # Normalize Chess960 / king-takes-rook castling notation
            if mv in CASTLE_KING_TAKES_ROOK:
                f_sq = (ord(mv[0]) - 97) + 8 * (ord(mv[1]) - 49)
                if flip:
                    f_sq ^= 56
                if b[f_sq] == 6:
                    mv = CASTLE_KING_TAKES_ROOK[mv]
            idx = uci_to_idx(mv, flip, include_underpromo=True)
            if idx in seen_moves:
                continue
            seen_moves.add(idx)
            wps.append(1.0 - wp if flip else wp)
            moves.append(idx)
        if not moves:
            continue
        boards[j] = b
        aux[j] = (c, e)
        for k, (m, w) in enumerate(zip(moves, wps)):
            pol_idx[j, k] = m
            pol_wp[j, k] = w
        value[j] = wps[0]
        j += 1
    return boards[:j], aux[:j], pol_idx[:j], pol_wp[:j], value[:j]


def _chunks(stream, size: int):
    buf = []
    for line in stream:
        buf.append(line)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


def _save_shard(out_dir: str, name: str, parts: list[tuple]):
    shard_dir = os.path.join(out_dir, name)
    os.makedirs(shard_dir, exist_ok=True)
    arrays = [np.concatenate(x) for x in zip(*parts)]
    names = ("boards", "aux", "pol_idx", "pol_wp", "value")
    for arr_name, arr in zip(names, arrays):
        np.save(os.path.join(shard_dir, f"{arr_name}.npy"), arr)


def main():
    ap = argparse.ArgumentParser(description="Preprocess Lichess eval JSONL into flat .npy shards.")
    ap.add_argument("--out", default="data/evals")
    ap.add_argument("--max", type=int, default=180_000_000, help="max training positions")
    ap.add_argument("--shard", type=int, default=2_000_000, help="positions per training shard")
    ap.add_argument("--val", type=int, default=100_000, help="validation positions")
    ap.add_argument("--min-depth", type=int, default=0, help="minimum Stockfish depth to keep")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--skip-lines", type=int, default=0)
    ap.add_argument("--first-shard", type=int, default=0)
    ap.add_argument("--no-val", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    keys = puzzle_keys(args.puzzles)
    print(f"Excluding {len(keys):,} puzzle positions (min_depth={args.min_depth})", flush=True)

    total = 0
    shard_i = args.first_shard
    buf: list[tuple] = []
    buf_n = 0
    val_done = args.no_val
    stream = itertools.islice(sys.stdin, args.skip_lines, None)

    with Pool(args.workers, initializer=_init_worker, initargs=(keys, args.min_depth)) as pool:
        for res in pool.imap(_parse_chunk, _chunks(stream, 20_000)):
            if len(res[0]) == 0:
                continue
            buf.append(res)
            buf_n += len(res[0])
            target = args.val if not val_done else args.shard
            if buf_n >= target:
                name = "val" if not val_done else f"train_{shard_i:03d}"
                _save_shard(args.out, name, buf)
                if val_done:
                    shard_i += 1
                    total += buf_n
                val_done = True
                print(f"wrote {name} ({buf_n:,}) | total train {total:,}", flush=True)
                buf, buf_n = [], 0
                if total >= args.max:
                    break
        if buf and total < args.max:
            name = "val" if not val_done else f"train_{shard_i:03d}"
            _save_shard(args.out, name, buf)
            if val_done:
                total += buf_n
            print(f"wrote {name} ({buf_n:,}) | total train {total:,}", flush=True)

    print(f"Done: {total:,} train positions", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
