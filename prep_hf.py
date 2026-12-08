"""Fast preprocessing of Hugging Face `Lichess/chess-position-evaluations` parquet files
into Bishop's flat memmap-friendly `.npy` shards.

Each parquet file has ~57M PV rows (~15M–20M unique positions, grouped contiguously by
FEN, depth, knodes). Downloading from Hugging Face runs at ~90 MB/s (150x faster than
lichess.org), so 10–15 parquet files (~200M positions) download and preprocess in minutes.

Example:
    python3 prep_hf.py --out data/evals --num-files 12 --max 200000000 --min-depth 18
"""

from __future__ import annotations

import argparse
import csv
import os
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import chess
import numpy as np
import pyarrow.parquet as pq

from bishop.board import cp_to_wp, encode_fen, fen_key, uci_to_idx

K = 5
PAD_IDX = 65535
CASTLE_KING_TAKES_ROOK = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}
HF_BASE = "https://huggingface.co/datasets/Lichess/chess-position-evaluations/resolve/main/data"

_EXCLUDE: set[str] = set()
_MIN_DEPTH: int = 0


def puzzle_keys(path: str) -> set[str]:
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


def _process_row_group(args: tuple[str, int]):
    parquet_path, rg_idx = args
    pf = pq.ParquetFile(parquet_path)
    tbl = pf.read_row_group(rg_idx, columns=["fen", "line", "depth", "cp", "mate"])
    fens = tbl.column("fen").to_pylist()
    lines = tbl.column("line").to_pylist()
    depths = tbl.column("depth").to_pylist()
    cps = tbl.column("cp").to_pylist()
    mates = tbl.column("mate").to_pylist()

    n_rows = len(fens)
    # Upper bound on unique positions in this row group
    max_pos = n_rows
    boards = np.zeros((max_pos, 64), np.uint8)
    aux = np.zeros((max_pos, 2), np.uint8)
    pol_idx = np.full((max_pos, K), PAD_IDX, np.uint16)
    pol_wp = np.full((max_pos, K), np.nan, np.float16)
    value = np.zeros(max_pos, np.float16)

    j = 0
    i = 0
    while i < n_rows:
        fen = fens[i]
        # Advance to find contiguous block of same FEN
        end = i + 1
        while end < n_rows and fens[end] == fen:
            end += 1

        if not fen or fen_key(fen) in _EXCLUDE:
            i = end
            continue

        # Find highest depth in this FEN's rows
        best_depth = -1
        for k in range(i, end):
            d = depths[k]
            if d is not None and d > best_depth:
                best_depth = d
        if best_depth < _MIN_DEPTH:
            i = end
            continue

        b, c, e, flip = encode_fen(fen)
        wps, moves = [], []
        seen_moves: set[int] = set()
        for k in range(i, end):
            if depths[k] != best_depth:
                continue
            pv_line = lines[k]
            if not pv_line:
                continue
            mv = pv_line.split(" ", 1)[0]
            if mv in CASTLE_KING_TAKES_ROOK:
                f_sq = (ord(mv[0]) - 97) + 8 * (ord(mv[1]) - 49)
                if flip:
                    f_sq ^= 56
                if b[f_sq] == 6:
                    mv = CASTLE_KING_TAKES_ROOK[mv]
            try:
                idx = uci_to_idx(mv, flip, include_underpromo=True)
            except (KeyError, IndexError, ValueError):
                continue
            if idx in seen_moves:
                continue
            seen_moves.add(idx)

            m_val = mates[k]
            if m_val is not None:
                wp_white = 1.0 if m_val > 0 else 0.0
            else:
                cp_val = cps[k]
                if cp_val is None:
                    continue
                wp_white = cp_to_wp(cp_val)
            wps.append(1.0 - wp_white if flip else wp_white)
            moves.append(idx)
            if len(moves) == K:
                break

        if moves:
            # Sort PVs by side-to-move win prob descending so index 0 is always best move
            if len(moves) > 1:
                order = sorted(range(len(wps)), key=lambda idx_: wps[idx_], reverse=True)
                moves = [moves[o] for o in order]
                wps = [wps[o] for o in order]
            boards[j] = b
            aux[j] = (c, e)
            for slot, (m, w) in enumerate(zip(moves, wps)):
                pol_idx[j, slot] = m
                pol_wp[j, slot] = w
            value[j] = wps[0]
            j += 1

        i = end

    return boards[:j], aux[:j], pol_idx[:j], pol_wp[:j], value[:j]


def _save_shard(out_dir: str, name: str, parts: list[tuple]):
    shard_dir = os.path.join(out_dir, name)
    os.makedirs(shard_dir, exist_ok=True)
    arrays = [np.concatenate(x) for x in zip(*parts)]
    for arr_name, arr in zip(("boards", "aux", "pol_idx", "pol_wp", "value"), arrays):
        np.save(os.path.join(shard_dir, f"{arr_name}.npy"), arr)


def main():
    ap = argparse.ArgumentParser(description="Fast HF parquet -> Bishop .npy shard preprocessor.")
    ap.add_argument("--out", default="data/evals")
    ap.add_argument("--cache-dir", default="/tmp/hf_lichess")
    ap.add_argument("--start-file", type=int, default=0)
    ap.add_argument("--num-files", type=int, default=12, help="HF parquet files to process (0..19)")
    ap.add_argument("--max", type=int, default=200_000_000, help="max training positions")
    ap.add_argument("--shard", type=int, default=2_000_000)
    ap.add_argument("--val", type=int, default=100_000)
    ap.add_argument("--min-depth", type=int, default=18)
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--workers", type=int, default=min(32, max(1, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--keep-parquet", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    keys = puzzle_keys(args.puzzles)
    print(f"Excluding {len(keys):,} puzzle positions (min_depth={args.min_depth}, workers={args.workers})", flush=True)

    total = 0
    shard_i = 0
    val_done = os.path.exists(os.path.join(args.out, "val", "value.npy"))
    buf: list[tuple] = []
    buf_n = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(keys, args.min_depth),
    ) as pool:
        for file_idx in range(args.start_file, args.start_file + args.num_files):
            if total >= args.max:
                break
            fname = f"data_{file_idx:04d}.parquet"
            local_path = os.path.join(args.cache_dir, fname)
            if not os.path.exists(local_path):
                url = f"{HF_BASE}/{fname}"
                print(f"Downloading {fname}...", flush=True)
                urllib.request.urlretrieve(url, local_path)

            pf = pq.ParquetFile(local_path)
            n_rg = pf.num_row_groups
            print(f"Processing {fname} ({pf.metadata.num_rows:,} rows, {n_rg} row groups)...", flush=True)

            tasks = [(local_path, rg) for rg in range(n_rg)]
            for res in pool.map(_process_row_group, tasks):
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

            if not args.keep_parquet and os.path.exists(local_path):
                os.remove(local_path)

    if buf and total < args.max:
        name = "val" if not val_done else f"train_{shard_i:03d}"
        _save_shard(args.out, name, buf)
        if val_done:
            total += buf_n
        print(f"wrote {name} ({buf_n:,}) | total train {total:,}", flush=True)

    print(f"Done: {total:,} train positions across {shard_i} shards", flush=True)


if __name__ == "__main__":
    main()
