"""Train Bishop on preprocessed Lichess Stockfish evaluations (MPS on Mac, CUDA on RunPod).

Example (local 2M ablation on M1 Pro):
    uv run train.py --name baseline_2m --positions 2000000 --batch 512 --eval-every 500 --puzzles-every 2000

Example (full 180M+ run on RunPod GPU):
    uv run train.py --name bishop1m_180m --positions 180000000 --batch 1024 --compile --bf16 --ema 0.999
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from bishop.board import N_BASE_MOVES
from bishop.eval import Engine, puzzle_accuracy
from bishop.model import Bishop, Config, count_params, save_bishop
from bishop.muon import Muon

PAD_IDX = 65535


def pick_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MemmapShardDataset:
    """Memory-mapped multi-shard dataset that scales from 2M (Mac) to 500M+ (RunPod) without OOM."""

    def __init__(self, shard_dirs: list[str]):
        self.shards = []
        self.sizes = []
        for d in shard_dirs:
            boards = np.load(os.path.join(d, "boards.npy"), mmap_mode="r")
            aux = np.load(os.path.join(d, "aux.npy"), mmap_mode="r")
            pol_idx = np.load(os.path.join(d, "pol_idx.npy"), mmap_mode="r")
            pol_wp = np.load(os.path.join(d, "pol_wp.npy"), mmap_mode="r")
            value = np.load(os.path.join(d, "value.npy"), mmap_mode="r")
            self.shards.append((boards, aux, pol_idx, pol_wp, value))
            self.sizes.append(len(value))
        self.total = sum(self.sizes)

    def __len__(self) -> int:
        return self.total

    def get_batch_from_shard(self, shard_i: int, idx: np.ndarray):
        boards, aux, pol_idx, pol_wp, value = self.shards[shard_i]
        return (
            torch.from_numpy(np.array(boards[idx], dtype=np.int64)),
            torch.from_numpy(np.array(aux[idx], dtype=np.int64)),
            torch.from_numpy(np.array(pol_idx[idx], dtype=np.int64)),
            torch.from_numpy(np.array(pol_wp[idx], dtype=np.float32)),
            torch.from_numpy(np.array(value[idx], dtype=np.float32)),
        )


def hl_gauss_target(value: torch.Tensor, num_bins: int, sigma_ratio: float = 0.75) -> torch.Tensor:
    """HL-Gauss smooth categorical target distribution over [0, 1]."""
    edges = torch.linspace(0.0, 1.0, num_bins + 1, device=value.device, dtype=torch.float32)
    sigma = sigma_ratio / num_bins
    cdf = 0.5 * (1.0 + torch.erf((edges[None, :] - value[:, None]) / (sigma * math.sqrt(2.0))))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-7)
    return probs / probs.sum(dim=-1, keepdim=True)


def _policy_and_value_loss(
    pol_logits: torch.Tensor,
    val_logits: torch.Tensor,
    safe_idx: torch.Tensor,
    pol_p: torch.Tensor,
    value: torch.Tensor,
    value_bins: int,
    sample_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logp = F.log_softmax(pol_logits, dim=-1)
    gathered = logp.gather(dim=-1, index=safe_idx)
    per_sample_pl = -(gathered * pol_p).sum(dim=-1)
    if sample_weight is not None:
        pl = (per_sample_pl * sample_weight).sum() / sample_weight.sum().clamp_min(1e-6)
    else:
        pl = per_sample_pl.mean()
    if value_bins == 1:
        vl = F.binary_cross_entropy_with_logits(val_logits.squeeze(-1), value)
    else:
        target_dist = hl_gauss_target(value, value_bins)
        vl = -(target_dist * F.log_softmax(val_logits, dim=-1)).sum(dim=-1).mean()
    return pl, vl


def compute_losses(
    model: Bishop,
    boards: torch.Tensor,
    aux: torch.Tensor,
    pol_idx: torch.Tensor,
    pol_wp: torch.Tensor,
    value: torch.Tensor,
    policy_tau: float,
    block_dtype: torch.dtype | None,
    q_weight: float = 0.0,
    deep_sup_weight: float = 0.0,
    sharp_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    need_aux = (q_weight > 0.0 and model.cfg.q_dim > 0) or (deep_sup_weight > 0.0 and model.cfg.loops > 1)
    if need_aux:
        pol_logits, val_logits, inter_heads, x_normed = model(
            boards, aux, block_dtype=block_dtype, return_aux=True
        )
    else:
        pol_logits, val_logits = model(boards, aux, block_dtype=block_dtype)
        inter_heads, x_normed = [], None

    # Mask padded PV slots and (if underpromo disabled) map any underpromo indices out
    valid = pol_idx != PAD_IDX
    if not model.cfg.underpromo:
        valid = valid & (pol_idx < N_BASE_MOVES)
    safe_idx = pol_idx.clamp(0, pol_logits.size(-1) - 1)

    # Compute soft target distribution from raw Stockfish PV win probabilities
    masked_wp = torch.where(valid, pol_wp, torch.full_like(pol_wp, -1e9))
    best_wp = masked_wp.max(dim=-1, keepdim=True).values
    target_logits = (masked_wp - best_wp) / policy_tau
    target_logits = torch.where(valid, target_logits, torch.full_like(target_logits, -1e9))
    pol_p = F.softmax(target_logits, dim=-1)
    pol_p = torch.where(valid, pol_p, torch.zeros_like(pol_p))

    sample_weight = None
    if sharp_alpha > 0.0:
        # Upweight sharp tactical positions where PV1 >> PV2
        has_pv2 = valid[:, 1]
        gap = torch.where(has_pv2, (pol_wp[:, 0] - pol_wp[:, 1]).clamp(0.0, 1.0), torch.zeros_like(value))
        sample_weight = 1.0 + sharp_alpha * gap

    pl, vl = _policy_and_value_loss(
        pol_logits, val_logits, safe_idx, pol_p, value, model.cfg.value_bins, sample_weight=sample_weight
    )
    acc = (pol_logits.argmax(dim=-1) == safe_idx[:, 0]).float().mean()

    extra = torch.zeros_like(pl)
    if deep_sup_weight > 0.0 and inter_heads:
        # Linearly increasing weight across intermediate loops (e.g. loop1 < loop2)
        n_inter = len(inter_heads)
        for i, (ipol, ival) in enumerate(inter_heads):
            w = deep_sup_weight * ((i + 1) / n_inter)
            ipl, ivl = _policy_and_value_loss(
                ipol, ival, safe_idx, pol_p, value, model.cfg.value_bins, sample_weight=sample_weight
            )
            extra = extra + w * (ipl + 0.5 * ivl)

    if q_weight > 0.0 and model.cfg.q_dim > 0 and x_normed is not None:
        # Multi-PV action-value BCE over all valid base-move PVs (0..4095)
        q_valid = valid & (pol_idx < N_BASE_MOVES)
        q_idx = pol_idx.clamp(0, N_BASE_MOVES - 1)
        q_logits = model.q_logits_for_moves(x_normed, q_idx)
        q_targets = torch.where(q_valid, pol_wp, torch.zeros_like(pol_wp)).clamp(0.0, 1.0)
        q_bce = F.binary_cross_entropy_with_logits(q_logits, q_targets, reduction="none")
        q_loss = (q_bce * q_valid.float()).sum() / q_valid.float().sum().clamp_min(1.0)
        extra = extra + q_weight * q_loss

    return pl, vl, acc, extra


def lr_mult(step: int, total_steps: int, warmup: int, decay_frac: float) -> float:
    """Warmup-Stable-Decay (WSD) multiplier matching Pawn's schedule."""
    if step < warmup:
        return step / max(1, warmup)
    decay_start = int(total_steps * (1.0 - decay_frac))
    if step < decay_start:
        return 1.0
    rem = max(1, total_steps - decay_start)
    return max(0.0, (total_steps - step) / rem)


def _prefetched_batches(train_ds: MemmapShardDataset, batch_size: int, steps: int, seed: int, device: torch.device):
    """Yields batches directly from a GPU-resident shard (1 shard ~180MB fits easily in 24GB VRAM)."""
    rng = np.random.default_rng(seed)
    n_shards = len(train_ds.shards)
    shard_order = rng.permutation(n_shards)
    shard_ptr = 0
    on_gpu = device.type == "cuda"

    def load_shard(s_idx: int):
        boards, aux, pol_idx, pol_wp, value = train_ds.shards[s_idx]
        n = len(value)
        perm = rng.permutation(n)
        # Shuffle on CPU, then move the whole ~180MB shard to GPU once (~15ms on PCIe Gen4)
        b_t = torch.from_numpy(np.array(boards)[perm])
        a_t = torch.from_numpy(np.array(aux)[perm])
        pi_t = torch.from_numpy(np.array(pol_idx, dtype=np.int32)[perm])
        pw_t = torch.from_numpy(np.array(pol_wp)[perm])
        v_t = torch.from_numpy(np.array(value)[perm])
        if on_gpu:
            return (
                b_t.to(device),
                a_t.to(device),
                pi_t.to(device),
                pw_t.to(device),
                v_t.to(device),
            )
        return (b_t, a_t, pi_t, pw_t, v_t)

    cur_data = load_shard(int(shard_order[shard_ptr]))
    n_cur = cur_data[4].size(0)
    cur_pos = 0

    for _ in range(steps):
        if cur_pos + batch_size > n_cur:
            shard_ptr += 1
            if shard_ptr >= n_shards:
                shard_order = rng.permutation(n_shards)
                shard_ptr = 0
            cur_data = load_shard(int(shard_order[shard_ptr]))
            n_cur = cur_data[4].size(0)
            cur_pos = 0

        s, e = cur_pos, cur_pos + batch_size
        cur_pos = e
        boards, aux, pol_idx, pol_wp, value = cur_data
        yield (
            boards[s:e].to(device, non_blocking=True) if not on_gpu else boards[s:e],
            aux[s:e].to(device, non_blocking=True) if not on_gpu else aux[s:e],
            pol_idx[s:e].to(device, non_blocking=True) if not on_gpu else pol_idx[s:e],
            pol_wp[s:e].to(device, non_blocking=True) if not on_gpu else pol_wp[s:e],
            value[s:e].to(device, non_blocking=True) if not on_gpu else value[s:e],
        )


def main():
    ap = argparse.ArgumentParser(description="Train Bishop searchless chess transformer.")
    ap.add_argument("--name", default="bishop1m")
    ap.add_argument("--data", default="data/evals")
    ap.add_argument("--max-shards", type=int, default=0, help="If >0, use only first N train shards (for ablations)")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--positions", type=int, default=2_000_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--policy-tau", type=float, default=0.02)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay (e.g. 0.999); 0 disables")
    ap.add_argument("--bf16", action="store_true", help="Run transformer blocks in bfloat16 (heads stay fp32)")
    ap.add_argument("--compile", action="store_true", help="Use torch.compile (best on CUDA)")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--puzzles-every", type=int, default=2000)
    ap.add_argument("--puzzle-limit", type=int, default=1000, help="Puzzles during mid-run eval (final uses all 10k)")
    ap.add_argument("--seed", type=int, default=0)

    # Architecture knobs
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--mlp-mult", type=float, default=2.0)
    ap.add_argument("--bias-type", default="gab", choices=["none", "gab", "relpos_smolgen", "relpos_gab"])
    ap.add_argument("--smolgen-rank", type=int, default=8)
    ap.add_argument("--policy-dim", type=int, default=32)
    ap.add_argument("--value-bins", type=int, default=1)
    ap.add_argument("--no-underpromo", action="store_true")
    ap.add_argument("--loop-adaln", action="store_true")
    ap.add_argument("--input-inject", action="store_true")
    ap.add_argument("--q-dim", type=int, default=0)
    ap.add_argument("--q-weight", type=float, default=0.0)
    ap.add_argument("--deep-sup-weight", type=float, default=0.0)
    ap.add_argument("--sharp-alpha", type=float, default=0.0, help="Upweight policy loss by 1 + alpha*(wp0 - wp1)")
    ap.add_argument("--entry-layers", type=int, default=0, help="Unique entry blocks before looped core")
    ap.add_argument("--exit-layers", type=int, default=0, help="Unique exit blocks after looped core")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = pick_device(args.device)
    block_dtype = torch.bfloat16 if args.bf16 else None

    cfg = Config(
        dim=args.dim,
        layers=args.layers,
        loops=args.loops,
        heads=args.heads,
        mlp_mult=args.mlp_mult,
        bias_type=args.bias_type,
        smolgen_rank=args.smolgen_rank,
        policy_dim=args.policy_dim,
        value_bins=args.value_bins,
        underpromo=not args.no_underpromo,
        loop_adaln=args.loop_adaln,
        input_inject=args.input_inject,
        q_dim=args.q_dim,
        entry_layers=args.entry_layers,
        exit_layers=args.exit_layers,
    )
    raw_model = Bishop(cfg).to(device)
    n_params = count_params(raw_model)
    print(f"{args.name}: {n_params:,} params on {device} (bf16={args.bf16}) {asdict(cfg)}", flush=True)
    if n_params >= 1_000_000:
        print(f"WARNING: model has {n_params:,} params (>= 1M budget)!", flush=True)

    ema_model = copy.deepcopy(raw_model).eval() if args.ema > 0 else None
    model = torch.compile(raw_model) if args.compile else raw_model

    shard_dirs = sorted(glob.glob(os.path.join(args.data, "train_*")))
    if args.max_shards > 0:
        shard_dirs = shard_dirs[: args.max_shards]
    assert shard_dirs, f"No train_* shard directories found in {args.data}"
    val_dir = os.path.join(args.data, "val")
    train_ds = MemmapShardDataset(shard_dirs)
    val_ds = MemmapShardDataset([val_dir])
    print(f"train: {len(train_ds):,} positions ({len(shard_dirs)} shards) | val: {len(val_ds):,}", flush=True)

    # Split parameters: Muon for 2D block weights, AdamW for everything else (matches Pawn)
    muon_params, adam_params = [], []
    for name, p in raw_model.named_parameters():
        if name.startswith("blocks.") and p.ndim == 2:
            muon_params.append(p)
        else:
            adam_params.append(p)
    opt_muon = Muon(muon_params, lr=args.muon_lr, weight_decay=args.weight_decay)
    opt_adam = torch.optim.AdamW(
        adam_params, lr=args.adam_lr, weight_decay=args.weight_decay, fused=(device.type == "cuda")
    )

    steps = args.positions // args.batch
    os.makedirs("checkpoints", exist_ok=True)
    log_f = open(f"checkpoints/{args.name}.log.jsonl", "a")

    @torch.inference_mode()
    def evaluate(eval_model: Bishop):
        eval_model.eval()
        tot = np.zeros(3, dtype=np.float64)
        n = 0
        val_n = len(val_ds)
        for i in range(0, val_n, 1024):
            idx = np.arange(i, min(i + 1024, val_n))
            b, a, pi, pw, v = [t.to(device) for t in val_ds.get_batch_from_shard(0, idx)]
            pl, vl, acc, _ = compute_losses(eval_model, b, a, pi, pw, v, args.policy_tau, block_dtype)
            k = len(idx)
            tot += np.array([pl.item(), vl.item(), acc.item()]) * k
            n += k
        return tot / n

    t0 = time.time()
    t_interval = t0
    run_pl = torch.zeros((), device=device)
    run_vl = torch.zeros((), device=device)
    run_acc = torch.zeros((), device=device)
    last_train = [0.0, 0.0, 0.0]
    best_val = float("inf")

    # Pre-cache parameter lists for EMA
    ema_params = list(ema_model.parameters()) if ema_model is not None else None
    raw_params = list(raw_model.parameters()) if ema_model is not None else None

    # Run entire training step without calling .train() every iteration
    model.train()
    for step, cpu_batch in enumerate(_prefetched_batches(train_ds, args.batch, steps, args.seed, device), start=1):
        # Update LR schedules
        m = lr_mult(step, steps, args.warmup, args.decay_frac)
        for g in opt_muon.param_groups:
            g["lr"] = args.muon_lr * m
        for g in opt_adam.param_groups:
            g["lr"] = args.adam_lr * m

        b, a, pi, pw, v = cpu_batch
        b = b.long()
        a = a.long()
        pi = pi.long()
        pw = pw.float()
        v = v.float()

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        pl, vl, acc, extra = compute_losses(
            model,
            b,
            a,
            pi,
            pw,
            v,
            args.policy_tau,
            block_dtype,
            q_weight=args.q_weight,
            deep_sup_weight=args.deep_sup_weight,
            sharp_alpha=args.sharp_alpha,
        )
        loss = pl + args.value_weight * vl + extra
        loss.backward()
        opt_muon.step()
        opt_adam.step()

        if ema_model is not None and step % 4 == 0:
            with torch.no_grad():
                ema_alpha = 1.0 - (args.ema ** 4)
                torch._foreach_lerp_(ema_params, raw_params, ema_alpha)

        run_pl += pl.detach()
        run_vl += vl.detach()
        run_acc += acc.detach()

        if step % 100 == 0:
            now = time.time()
            r = [run_pl.item() / 100.0, run_vl.item() / 100.0, run_acc.item() / 100.0]
            last_train = r
            run_pl.zero_()
            run_vl.zero_()
            run_acc.zero_()
            pos_s = (100 * args.batch) / max(1e-6, now - t_interval)
            t_interval = now
            eta_m = (steps - step) * args.batch / max(1.0, pos_s) / 60.0
            print(
                f"step {step}/{steps} pol {r[0]:.3f} val {r[1]:.4f} acc {r[2]:.3f} "
                f"| {pos_s:.0f} pos/s eta {eta_m:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == steps:
            target_model = ema_model if ema_model is not None else raw_model
            val_pl, val_vl, val_acc = evaluate(target_model)
            rec = {
                "step": step,
                "seen": step * args.batch,
                "val_pol": float(val_pl),
                "val_value": float(val_vl),
                "val_acc": float(val_acc),
                "train": last_train,
            }
            if val_pl < best_val:
                best_val = val_pl
                save_bishop(target_model, f"checkpoints/{args.name}_best", dtype=torch.bfloat16 if args.bf16 else None)
            if (step % args.puzzles_every == 0 or step == steps) and os.path.exists(args.puzzles):
                save_bishop(target_model, f"checkpoints/{args.name}", dtype=torch.bfloat16 if args.bf16 else None)
                limit = None if step == steps else args.puzzle_limit
                puz_acc, bands = puzzle_accuracy(Engine(target_model, device=device), path=args.puzzles, limit=limit)
                rec["puzzles"] = puz_acc
                rec["puzzle_bands"] = bands
            print("EVAL", json.dumps(rec), flush=True)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            model.train()

    target_model = ema_model if ema_model is not None else raw_model
    save_bishop(target_model, f"checkpoints/{args.name}", dtype=torch.bfloat16 if args.bf16 else None)
    log_f.close()


if __name__ == "__main__":
    main()
