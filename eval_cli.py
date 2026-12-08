"""Evaluate Bishop or Pawn checkpoints: DeepMind puzzles, Head-to-Head vs Pawn, and Stockfish Elo.

Examples:
    # Score Pawn's reference weights on DeepMind 10k puzzles:
    uv run eval_cli.py puzzles --pawn weights/pawn-1m

    # Score a Bishop checkpoint on DeepMind 10k puzzles:
    uv run eval_cli.py puzzles --bishop checkpoints/bishop1m_best

    # Play 200 color-swapped Head-to-Head games: Bishop vs Pawn
    uv run eval_cli.py h2h --bishop checkpoints/bishop1m_best --pawn weights/pawn-1m --games 200

    # Play against Stockfish at fixed UCI_Elo levels
    uv run eval_cli.py stockfish --bishop checkpoints/bishop1m_best --levels 1600 1900 2200 --games 100
"""

from __future__ import annotations

import argparse
import math

import torch

from bishop.eval import Engine, head_to_head, mle_elo, play_stockfish_level, puzzle_accuracy
from bishop.model import load_bishop
from bishop.pawn_compat import load_pawn


def _pick_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser(description="Bishop evaluation CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_puz = sub.add_parser("puzzles", help="Run DeepMind puzzle benchmark")
    p_puz.add_argument("--bishop", type=str, default=None)
    p_puz.add_argument("--pawn", type=str, default=None)
    p_puz.add_argument("--puzzles", default="data/puzzles.csv")
    p_puz.add_argument("--limit", type=int, default=None)
    p_puz.add_argument("--device", default="auto")

    p_h2h = sub.add_parser("h2h", help="Play head-to-head match between Bishop and Pawn (or two Bishops)")
    p_h2h.add_argument("--bishop", required=True, help="Engine A (Bishop checkpoint prefix)")
    p_h2h.add_argument("--pawn", type=str, default=None, help="Engine B (Pawn checkpoint prefix)")
    p_h2h.add_argument("--bishop-b", type=str, default=None, help="Engine B (second Bishop checkpoint prefix)")
    p_h2h.add_argument("--games", type=int, default=200)
    p_h2h.add_argument("--open-plies", type=int, default=8)
    p_h2h.add_argument("--temp", type=float, default=0.6)
    p_h2h.add_argument("--no-avoid-rep", action="store_true")
    p_h2h.add_argument("--device", default="auto")

    p_sf = sub.add_parser("stockfish", help="Play against Stockfish at fixed UCI_Elo levels")
    p_sf.add_argument("--bishop", type=str, default=None)
    p_sf.add_argument("--pawn", type=str, default=None)
    p_sf.add_argument("--levels", type=int, nargs="+", default=[1600, 1900, 2200])
    p_sf.add_argument("--games", type=int, default=100)
    p_sf.add_argument("--movetime", type=float, default=0.05)
    p_sf.add_argument("--no-avoid-rep", action="store_true")
    p_sf.add_argument("--device", default="auto")

    args = ap.parse_args()
    device = _pick_device(args.device)

    if args.cmd == "puzzles":
        if args.bishop:
            model = load_bishop(args.bishop, device=device)
            label = f"Bishop ({args.bishop})"
        elif args.pawn:
            model = load_pawn(args.pawn, device=device)
            label = f"Pawn ({args.pawn})"
        else:
            ap.error("Provide --bishop or --pawn")
        acc, bands = puzzle_accuracy(Engine(model, device=device), path=args.puzzles, limit=args.limit)
        print(f"{label} puzzle accuracy: {acc * 100:.2f}%", flush=True)
        for band, (b_acc, n) in bands.items():
            print(f"  {band:>9s} ({n:4d}): {b_acc * 100:5.1f}%", flush=True)

    elif args.cmd == "h2h":
        eng_a = Engine(load_bishop(args.bishop, device=device), device=device)
        if args.pawn:
            eng_b = Engine(load_pawn(args.pawn, device=device), device=device)
            b_name = f"Pawn({args.pawn})"
        elif args.bishop_b:
            eng_b = Engine(load_bishop(args.bishop_b, device=device), device=device)
            b_name = f"Bishop({args.bishop_b})"
        else:
            ap.error("Provide --pawn or --bishop-b")
        res = head_to_head(
            eng_a,
            eng_b,
            games=args.games,
            open_plies=args.open_plies,
            temp=args.temp,
            avoid_repetition=not args.no_avoid_rep,
        )
        print(
            f"Bishop({args.bishop}) vs {b_name} ({args.games} games): "
            f"+{res['wins']} ={res['draws']} -{res['losses']} | "
            f"score {res['score']*100:.1f}% | Elo diff {res['elo_diff']:+.1f} | draws {res['draw_types']}"
        )

    elif args.cmd == "stockfish":
        if args.bishop:
            model = load_bishop(args.bishop, device=device)
        elif args.pawn:
            model = load_pawn(args.pawn, device=device)
        else:
            ap.error("Provide --bishop or --pawn")
        eng = Engine(model, device=device)
        results = []
        for k, level in enumerate(args.levels):
            w, d, l, s, draws = play_stockfish_level(
                eng, level, games=args.games, movetime=args.movetime, seed=k, avoid_repetition=not args.no_avoid_rep
            )
            perf = level + 400.0 * math.log10(max(s, 1e-3) / max(1.0 - s, 1e-3))
            print(f"vs SF {level}: +{w} ={d} -{l}  score {s:.3f}  perf {perf:.0f}  draws {dict(draws)}", flush=True)
            results.append((level, s, args.games))
        print(f"Estimated Elo (Stockfish UCI_Elo scale): {mle_elo(results)}")


if __name__ == "__main__":
    main()
