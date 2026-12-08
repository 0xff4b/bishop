"""Exact PyTorch loader for d3xvn/pawn (`pawn-1m.safetensors` + `pawn-1m.json`).

Used for:
  1. Verifying our DeepMind puzzle benchmark reproduces Pawn's 74.6% score.
  2. Direct head-to-head matches between Bishop and Pawn on both macOS (MPS) and RunPod (CUDA).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from bishop.board import N_CASTLE, N_EP, N_PIECE


@dataclass
class PawnConfig:
    dim: int = 96
    layers: int = 8
    heads: int = 4
    mlp_mult: float = 2.0
    gab: bool = True
    gab_pool: int = 4
    gab_hidden: int = 32
    gab_templates: int = 16
    policy_dim: int = 32
    value_dim: int = 8


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight


class _PawnGAB(nn.Module):
    def __init__(self, cfg: PawnConfig):
        super().__init__()
        self.cfg = cfg
        self.compress = nn.Linear(64 * cfg.gab_pool, cfg.gab_hidden)
        self.norm1 = nn.LayerNorm(cfg.gab_hidden)
        self.mix = nn.Linear(cfg.gab_hidden, cfg.heads * cfg.gab_templates)
        self.norm2 = nn.LayerNorm(cfg.gab_templates)

    def forward(self, x: torch.Tensor, templates: nn.Linear) -> torch.Tensor:
        B = x.shape[0]
        c = self.cfg
        z = x.reshape(B, 64, c.gab_pool, -1).mean(dim=-1).reshape(B, -1)
        z = self.norm1(F.gelu(self.compress(z)))
        z = self.norm2(F.gelu(self.mix(z)).reshape(B, c.heads, c.gab_templates))
        return templates(z).reshape(B, c.heads, 64, 64).to(x.dtype)


class _PawnBlock(nn.Module):
    def __init__(self, cfg: PawnConfig):
        super().__init__()
        d, h = cfg.dim, cfg.heads
        self.h = h
        self.hd = d // h
        self.n1 = _RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = _RMSNorm(self.hd)
        self.kn = _RMSNorm(self.hd)
        self.proj = nn.Linear(d, d, bias=False)
        self.gab = _PawnGAB(cfg) if cfg.gab else None
        self.n2 = _RMSNorm(d)
        hid = int(cfg.mlp_mult * d)
        self.up = nn.Linear(d, 2 * hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)

    def forward(self, x: torch.Tensor, templates: nn.Linear | None) -> torch.Tensor:
        B, T, D = x.shape
        y = self.n1(x)
        qkv = self.qkv(y).reshape(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = self.qn(qkv[0]), self.kn(qkv[1]), qkv[2]
        bias = self.gab(y, templates) if self.gab is not None else None
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=self.hd**-0.5)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        g, u = self.up(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class PawnReference(nn.Module):
    """Exact architectural match to d3xvn/pawn for loading its safetensors weights."""

    supports_underpromo = False

    def __init__(self, cfg: PawnConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.piece = nn.Embedding(N_PIECE, d)
        self.square = nn.Parameter(torch.zeros(64, d))
        self.castle = nn.Embedding(N_CASTLE, d)
        self.ep = nn.Embedding(N_EP, d)
        self.templates = nn.Linear(cfg.gab_templates, 64 * 64) if cfg.gab else None
        self.blocks = nn.ModuleList([_PawnBlock(cfg) for _ in range(cfg.layers)])
        self.norm = _RMSNorm(d)
        self.pq = nn.Linear(d, cfg.policy_dim)
        self.pk = nn.Linear(d, cfg.policy_dim)
        self.v1 = nn.Linear(d, cfg.value_dim)
        self.v2 = nn.Linear(64 * cfg.value_dim, 64)
        self.v3 = nn.Linear(64, 1)

    def forward(self, boards: torch.Tensor, aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1])).unsqueeze(1)
        for b in self.blocks:
            x = b(x, self.templates)
        x = self.norm(x.float())
        pol = (self.pq(x) @ self.pk(x).transpose(1, 2)) * (self.cfg.policy_dim**-0.5)
        B = x.shape[0]
        v = F.gelu(self.v2(F.gelu(self.v1(x)).reshape(B, -1)))
        val_prob = torch.sigmoid(self.v3(v).squeeze(-1))
        return pol.reshape(B, -1), val_prob


def load_pawn(path_prefix: str, device: str | torch.device = "cpu") -> PawnReference:
    """Load d3xvn/pawn checkpoint given prefix (e.g. 'weights/pawn-1m')."""
    with open(path_prefix + ".json") as f:
        cfg = PawnConfig(**json.load(f))
    model = PawnReference(cfg)
    raw = load_file(path_prefix + ".safetensors", device="cpu")
    # Convert all tensors to float32 for clean cross-platform inference
    sd = {k: v.float() for k, v in raw.items()}
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, f"Mismatch: missing={missing}, unexpected={unexpected}"
    model.to(device).eval()
    return model
