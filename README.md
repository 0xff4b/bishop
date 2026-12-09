# Bishop

A **0.99M-parameter** (~2 MB) searchless chess transformer built to beat [`d3xvn/pawn`](https://github.com/d3xvn/pawn) under the exact same **<1M parameter** and **180M-position** training budget.

One forward pass per move: no tree search, no lookahead, no distillation, and no hardcoded chess rules inside the network. It solves **77.69%** of DeepMind's 10,000-puzzle benchmark (vs. Pawn's **74.61%**) and beats `pawn-1m` by **+86.9 Elo** across a 400-game color-swapped match.

![Bishop checkmating Pawn in 24 moves](assets/bishop-vs-pawn.gif)

*Bishop (White) sacrificing a bishop on `h5` (`17. Bxh5 gxh5 18. Qxh5`) and delivering a rook-lift checkmate (`24. Rh3#`) against `d3xvn/pawn` (pure neural inference, zero search).*

---

## Results

Strict apples-to-apples comparison: `<1M` parameters, `180M` training positions from Lichess Stockfish evaluations, raw board inputs (pieces + castling + en passant), zero search, and all 56,488 DeepMind puzzle positions excluded from training.

| Metric | [`d3xvn/pawn`](https://github.com/d3xvn/pawn) (`pawn-1m`) | **Bishop (`bishop_v2_180m`)** | Delta |
|---|---:|---:|---:|
| **Parameters** | 942,057 | **986,675** | +44K (`<1M`) |
| **Weights size (`.safetensors`)** | 2.0 MB | **2.1 MB** | - |
| **Training positions** | 180M | **180M** | 0 |
| **DeepMind 10,000 puzzles (exact sequence)** | 74.61% | **77.69%** | **+3.08%** |
| **Held-out Stockfish best-move accuracy** | 53.9% | **54.87%** | **+0.97%** |
| **Puzzle Elo (logistic MLE / 50%-crossing)** | 1882 / ~2010 | **1952 / ~2090** | **+70 / +80 Elo** |
| **400-game H2H vs `pawn-1m` (paired openings)** | 37.75% | **62.25% (+207 =84 -109)** | **+86.9 Elo** *(95% CI: +57 to +119)* |

### DeepMind 10,000 Puzzles by Rating Band

| Rating | `pawn-1m` | **Bishop (`bishop_v2_180m`)** | Delta |
|---|---:|---:|---:|
| 400–799 | 98.2% | **98.7%** | +0.5% |
| 800–1199 | 94.1% | **95.4%** | +1.3% |
| 1200–1599 | 84.3% | **86.4%** | +2.1% |
| 1600–1999 | 64.7% | **69.8%** | **+5.1%** |
| 2000–2399 | 36.9% | **44.2%** | **+7.3%** |
| 2400–2799 | 13.2% | **15.2%** | **+2.0%** |

### 400-Game Head-to-Head vs `pawn-1m`

200 diverse 8-ply openings, each played twice with colors swapped (both engines using `--avoid-repetition`):

- **Overall**: `+207 =84 -109` (**62.25%**, **+86.9 Elo**)
- **Bishop as White**: `+120 =46 -34` (**71.5%**)
- **Bishop as Black**: `+87 =38 -75` (**53.0%**, a winning score even with Black)

---

## Architecture

An encoder-only transformer over the 64 squares (always canonicalized to the side to move):

- **Weight-Tied Looping (`5 × 3 = 15` effective layers)**: Instead of 8 narrow unique blocks (`dim=96`), Bishop uses **5 wider blocks (`dim=128`) looped 3 times** with a learned per-loop embedding (`loop_emb`), giving nearly 2× the tactical propagation depth inside `<1M` parameters.
- **8-Head 2D Relative Position Bias + Factored Smolgen**: Replaces Pawn's dense `16 × 4096` GAB template bank (~65K params) with per-head $15 \times 15$ $(\Delta\text{rank}, \Delta\text{file})$ relative position biases plus a **low-rank dynamic board-conditioned bias** (`rank=4` per head, modulated by a global board gate). Moving from 4 heads (`head_dim=32`) to **8 heads (`head_dim=16`)** produced the single largest jump in our ablations.
- **Policy Head + Underpromotions (`4,162` moves)**: Bilinear from-square × to-square head (`policy_dim=64`) plus 66 dedicated underpromotion logits (`n`, `b`, `r` on rank 7 → rank 8). Legal moves are masked at inference.
- **HL-Gauss Categorical Value Head**: 32-bin Gaussian-smoothed categorical distribution over $[0, 1]$ win probability instead of scalar BCE, giving cleaner gradients to the backbone.
- **Tactical Sharpness Weighting (`sharp_alpha=1.0`)**: Weights each training position's policy loss by $1 + 1.0 \cdot (\text{wp}_0 - \text{wp}_1)$, focusing gradient signal on sharp/tactical positions where the best move matters most.

### Controlled Ablations (All `<1M` Params, Same 10M Positions)

Every architectural decision was validated on the exact same 10M-position split (`depth >= 18`):

| Config | Params | Val Policy | Val Acc | DeepMind 10k Puzzles | Delta vs Pawn |
|---|---:|---:|---:|---:|---:|
| Pawn baseline (`96×8`, 4h, GAB, scalar BCE, 4096) | 942K | 1.6241 | 49.94% | 64.24% | - |
| `+ 2D RelPos + HL-Gauss(32) + Underpromo(4162)` | 952K | 1.6225 | 50.14% | 64.52% | +0.28% |
| Looped 2× (`112×6×2 = 12L`, RelPos+GAB) | 947K | 1.6198 | 50.16% | 64.53% | +0.29% |
| Looped 3× (`112×6×3 = 18L`, RelPos+GAB) | 948K | 1.5994 | 50.73% | 65.96% | +1.72% |
| Looped 3× + Factored Smolgen (`128×5×3 = 15L`, 4h, `p32`) | 974K | 1.6048 | 50.71% | 66.45% | +2.21% |
| `+ Multi-PV Q-head` (`p48 + q16`, `q=0.2`) | 990K | 1.6037 | 50.58% | 65.73% | +1.49% |
| `+ Deep Loop Supervision` (`0.15`) | 990K | 1.5959 | 50.76% | 65.55% | +1.31% |
| `+ 4 Loops` (`128×5×4 = 20L`, AdaLN + inject + `p64`) | 993K | 1.5992 | 50.76% | 66.08% | +1.84% |
| `+ 16 Heads` (`r=2`, `head_dim=8`, `p64`) | 996K | 1.5824 | 51.14% | 66.28% | +2.04% |
| Sandwich loop `1+(3×4)+1` (`14L`, 8h, `r=4`, `p64`, `sharp=1.0`) | 987K | 1.5919 | 50.88% | 67.25% | +3.01% |
| **`128×5×3` + 8 Heads (`r=4`) + `p64` (clean)** | **987K** | **1.5797** | 51.27% | **67.38%** | **+3.14%** |
| **`128×5×3` + 8 Heads (`r=4`) + `p64` + `sharp_alpha=1.0` (final)** | **987K** | 1.5817 | **51.29%** | **67.96%** | **+3.72%** |

---

## Training

- **Data**: 180M positions (`depth >= 18`, puzzle-leak-free) from the Hugging Face mirror of the public [Lichess evaluation database](https://huggingface.co/datasets/Lichess/chess-position-evaluations) (CC0).
- **Optimizers**: Batched `bfloat16` Newton-Schulz [Muon](https://kellerjordan.github.io/posts/muon/) (`lr=0.02`) for 2D block weights; fused `AdamW` (`lr=3e-3`) for embeddings, norms, and heads.
- **Schedule & Precision**: Batch size `1024`, WSD schedule (500 warmup steps, constant LR, linear decay over final 25%), EMA (`0.9995`), `bfloat16` blocks / `float32` heads.
- **Hardware**: Single RTX 4090 (PyTorch + `torch.compile` + GPU-resident shard preloading) at **~18,244 pos/s** (~2.7 hours total).

---

## Usage

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

**Score DeepMind's 10,000 puzzles:**

```bash
mkdir -p data
curl -L -o data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
uv run eval_cli.py puzzles --bishop weights/bishop_v2_180m
```

**Run a head-to-head match against `d3xvn/pawn`:**

```bash
curl -L -o weights/pawn-1m.json https://raw.githubusercontent.com/d3xvn/pawn/main/weights/pawn-1m.json
curl -L -o weights/pawn-1m.safetensors https://raw.githubusercontent.com/d3xvn/pawn/main/weights/pawn-1m.safetensors
uv run eval_cli.py h2h --bishop weights/bishop_v2_180m --pawn weights/pawn-1m --games 200
```

**Reproduce training:**

```bash
# Preprocess Lichess evaluations from Hugging Face parquet (~90 MB/s)
uv run --with pyarrow prep_hf.py --out data/evals --num-files 14 --max 220000000 --min-depth 18

# Train Bishop v2 (986,675 params, 180M positions, ~2.7h on RTX 4090)
bash scripts/train_v2_180m.sh
```

---

## Repository Layout

| Path | Contents |
|---|---|
| `bishop/board.py` | Side-to-move canonical board encoding and 4,162-move indexing (with underpromotions) |
| `bishop/model.py` | `Bishop` PyTorch model (looped transformer, 2D RelPos + Factored Smolgen, HL-Gauss value, underpromotion head) |
| `bishop/muon.py` | Batched `bfloat16` Newton-Schulz Muon optimizer |
| `bishop/pawn_compat.py` | Exact PyTorch loader for `d3xvn/pawn`'s `.safetensors` weights |
| `bishop/eval.py`, `eval_cli.py` | DeepMind 10k puzzle evaluator, paired H2H match runner, and Stockfish UCI_Elo benchmark |
| `prep.py`, `prep_hf.py` | Leak-free Lichess eval shard preprocessors (zstd stream / Hugging Face parquet) |
| `train.py` | Training loop (`torch.compile`, GPU-resident shards, Muon + AdamW, EMA, sharpness weighting) |
| `weights/` | Final `bishop_v2_180m` weights (~2 MB) and training log |
| `scripts/` | Ablation and full training scripts |

## Acknowledgements

Inspired by [`d3xvn/pawn`](https://github.com/d3xvn/pawn), [Grandmaster-Level Chess Without Search](https://arxiv.org/abs/2402.04494) (Ruoss et al.), and Leela Chess Zero's Smolgen attention. Training data from the Lichess evaluation database (CC0).

## License

MIT
