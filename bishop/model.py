"""Bishop: sub-1M parameter searchless chess transformer (PyTorch).

Supports clean ablations over the exact axes that can beat d3xvn/pawn under 1M params:
  1. `bias_type`:
       - "none": standard self-attention
       - "gab": Pawn's Geometric Attention Bias (shared 16 x 4096 template bank)
       - "relpos_smolgen": 2D relative position bias (15x15) + factored low-rank dynamic
         board-conditioned bias (saves ~50K params vs 16x4096 while adding translation invariance)
       - "relpos_gab": 2D relative position bias + Pawn's GAB
  2. `loops` (Universal / Recycled Transformer):
       - `loops=1`: standard `layers` unique blocks
       - `loops>1`: runs `layers` unique blocks `loops` times (effective depth = `layers * loops`)
         with lightweight per-iteration step embeddings + residual scaling.
  3. `value_bins`:
       - `1`: scalar BCE value head (Pawn baseline)
       - `>1` (e.g. 32 or 64): HL-Gauss categorical value head over [0, 1] win probability
  4. `underpromo`:
       - `True`: 4162 move logits (4096 bilinear + 66 underpromotion logits from rank-7/8 tokens)
       - `False`: 4096 logits (Pawn baseline)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from bishop.board import N_CASTLE, N_EP, N_PIECE, _PROMO_TRANSITIONS


@dataclass
class Config:
    dim: int = 96
    layers: int = 8
    loops: int = 1
    heads: int = 4
    mlp_mult: float = 2.0
    bias_type: str = "gab"  # "none" | "gab" | "relpos_smolgen" | "relpos_gab"
    gab_pool: int = 4
    gab_hidden: int = 32
    gab_templates: int = 16
    smolgen_rank: int = 8
    policy_dim: int = 32
    value_dim: int = 8
    value_bins: int = 1  # 1 = scalar BCE, >1 = HL-Gauss categorical
    underpromo: bool = True
    # Bishop v2 upgrades (default False/0 for full v1 checkpoint compatibility)
    loop_adaln: bool = False    # per-loop FiLM scale/shift on norm1 & norm2 in every block
    input_inject: bool = False  # gated re-injection of initial board embedding x0 at each loop
    q_dim: int = 0              # >0 adds auxiliary bilinear action-value (Q) head for multi-PV training
    entry_layers: int = 0       # unique entry blocks run once before the looped core
    exit_layers: int = 0        # unique exit blocks run once after the looped core


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.d = d
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.d,), self.weight.to(x.dtype), self.eps)


def _make_relpos_index() -> torch.Tensor:
    """Precompute (64, 64) index into 15x15 = 225 relative (dr, df) table."""
    coords = torch.stack(
        [torch.arange(64) // 8, torch.arange(64) % 8], dim=-1
    )  # (64, 2)
    rel = coords[:, None, :] - coords[None, :, :]  # (64, 64, 2) in [-7, 7]
    return (rel[..., 0] + 7) * 15 + (rel[..., 1] + 7)  # (64, 64) in [0, 224]


class GAB(nn.Module):
    """Pawn's Geometric Attention Bias: per-layer mixing weights over a shared template bank."""

    def __init__(self, cfg: Config):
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
        return templates(z).reshape(B, c.heads, 64, 64)


class FactoredSmolgen(nn.Module):
    """Compact board-conditioned attention bias using factored (64, r) x (r, 64) bases.

    Instead of a 16 x 4096 dense template bank (65.5K params), this uses a shared
    low-rank bilinear basis (16 x 2 x 64 x r) or per-square dynamic projections,
    saving ~50K params while preserving per-head board-dependent routing.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.heads = cfg.heads
        self.rank = cfg.smolgen_rank
        self.q_proj = nn.Linear(cfg.dim, cfg.heads * cfg.smolgen_rank, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.heads * cfg.smolgen_rank, bias=False)
        self.g_pool = nn.Linear(cfg.dim, cfg.gab_pool, bias=False)
        self.g_mlp = nn.Sequential(
            nn.Linear(64 * cfg.gab_pool, cfg.gab_hidden),
            nn.LayerNorm(cfg.gab_hidden),
            nn.GELU(),
            nn.Linear(cfg.gab_hidden, cfg.heads * cfg.smolgen_rank),
        )
        self.scale = cfg.smolgen_rank**-0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        H, R = self.heads, self.rank
        # Global board gate modulates each low-rank channel per head
        g = self.g_pool(x).reshape(B, -1)
        gate = self.g_mlp(g).reshape(B, H, 1, R)
        bq = self.q_proj(x).reshape(B, 64, H, R).transpose(1, 2) * gate
        bk = self.k_proj(x).reshape(B, 64, H, R).transpose(1, 2)
        return (bq @ bk.transpose(-1, -2)) * self.scale


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d, h = cfg.dim, cfg.heads
        self.h = h
        self.hd = d // h
        self.bias_type = cfg.bias_type
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = RMSNorm(self.hd)
        self.kn = RMSNorm(self.hd)
        self.proj = nn.Linear(d, d, bias=False)

        self.gab = GAB(cfg) if cfg.bias_type in ("gab", "relpos_gab") else None
        self.smolgen = FactoredSmolgen(cfg) if cfg.bias_type == "relpos_smolgen" else None
        self.relpos = (
            nn.Parameter(torch.zeros(h, 225))
            if cfg.bias_type in ("relpos_smolgen", "relpos_gab")
            else None
        )

        self.n2 = RMSNorm(d)
        hid = int(cfg.mlp_mult * d)
        self.up = nn.Linear(d, 2 * hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)
        if cfg.loop_adaln and cfg.loops > 1:
            # Per-loop (scale1, shift1, scale2, shift2) initialized to 0 (identity at init)
            self.loop_mod = nn.Parameter(torch.zeros(cfg.loops, 4, d))
        else:
            self.loop_mod = None
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.down.weight)

    def forward(
        self,
        x: torch.Tensor,
        templates: nn.Linear | None,
        relpos_idx: torch.Tensor,
        loop_i: int = 0,
    ) -> torch.Tensor:
        B, T, D = x.shape
        y = self.n1(x)
        if self.loop_mod is not None:
            m = self.loop_mod[loop_i].to(y.dtype)
            y = y * (1.0 + m[0]) + m[1]
        qkv = self.qkv(y).reshape(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = self.qn(qkv[0]), self.kn(qkv[1]), qkv[2]

        bias = None
        if self.gab is not None and templates is not None:
            bias = self.gab(y, templates)
        elif self.smolgen is not None:
            bias = self.smolgen(y)
        if self.relpos is not None:
            rp = self.relpos[:, relpos_idx].unsqueeze(0).to(x.dtype)  # (1, H, 64, 64)
            bias = rp if bias is None else bias + rp

        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=self.hd**-0.5)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        z = self.n2(x)
        if self.loop_mod is not None:
            m = self.loop_mod[loop_i].to(z.dtype)
            z = z * (1.0 + m[2]) + m[3]
        g, u = self.up(z).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class Bishop(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.supports_underpromo = cfg.underpromo
        d = cfg.dim

        self.piece = nn.Embedding(N_PIECE, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        self.castle = nn.Embedding(N_CASTLE, d)
        self.ep = nn.Embedding(N_EP, d)

        if cfg.loops > 1:
            self.loop_emb = nn.Parameter(torch.zeros(cfg.loops, 1, 1, d))
            self.inject_gate = (
                nn.Parameter(torch.full((cfg.loops - 1, 1, 1, d), 0.1))
                if cfg.input_inject
                else None
            )
        else:
            self.loop_emb = None
            self.inject_gate = None

        if cfg.bias_type in ("gab", "relpos_gab"):
            self.templates = nn.Linear(cfg.gab_templates, 64 * 64)
            nn.init.normal_(self.templates.weight, std=0.02)
            nn.init.zeros_(self.templates.bias)
        else:
            self.templates = None

        self.register_buffer("relpos_idx", _make_relpos_index(), persistent=False)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])

        # Heads run in float32 (policy logits grow past 100 where bf16 loses precision)
        self.norm = RMSNorm(d)
        self.pq = nn.Linear(d, cfg.policy_dim)
        self.pk = nn.Linear(d, cfg.policy_dim)
        if cfg.underpromo:
            # Tiny head predicting 3 underpromotion logits (n, b, r) per (rank7_from, rank8_to) pair
            self.promo_from = nn.Linear(d, 3, bias=False)
            self.promo_to = nn.Linear(d, 3, bias=True)
            pf_idx = torch.tensor([48 + ff for ff, _ in _PROMO_TRANSITIONS], dtype=torch.long)
            pt_idx = torch.tensor([56 + tf for _, tf in _PROMO_TRANSITIONS], dtype=torch.long)
            self.register_buffer("promo_f_idx", pf_idx, persistent=False)
            self.register_buffer("promo_t_idx", pt_idx, persistent=False)

        self.v1 = nn.Linear(d, cfg.value_dim)
        self.v2 = nn.Linear(64 * cfg.value_dim, 64)
        self.v3 = nn.Linear(64, cfg.value_bins)

        if cfg.q_dim > 0:
            self.qq = nn.Linear(d, cfg.q_dim)
            self.qk = nn.Linear(d, cfg.q_dim)
        else:
            self.qq = None
            self.qk = None

        if cfg.value_bins > 1:
            centers = torch.linspace(0.5 / cfg.value_bins, 1.0 - 0.5 / cfg.value_bins, cfg.value_bins)
            self.register_buffer("bin_centers", centers, persistent=False)

    def value_prob(self, val_logits: torch.Tensor) -> torch.Tensor:
        """Convert raw value head output to expected win probability in [0, 1]."""
        if self.cfg.value_bins == 1:
            return torch.sigmoid(val_logits.squeeze(-1))
        probs = F.softmax(val_logits.float(), dim=-1)
        return (probs * self.bin_centers).sum(dim=-1)

    def _heads(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.norm(x.float())
        pol = (self.pq(x) @ self.pk(x).transpose(1, 2)) * (self.cfg.policy_dim**-0.5)
        B = x.shape[0]
        pol = pol.reshape(B, -1)

        if self.cfg.underpromo:
            base_promo = pol[:, self.promo_f_idx * 64 + self.promo_t_idx].unsqueeze(-1)
            pf = self.promo_from(x[:, self.promo_f_idx])
            pt = self.promo_to(x[:, self.promo_t_idx])
            under = (base_promo + pf + pt).reshape(B, -1)
            pol = torch.cat([pol, under], dim=-1)

        v = F.gelu(self.v2(F.gelu(self.v1(x)).reshape(B, -1)))
        val_logits = self.v3(v)
        return pol, val_logits

    def q_logits_for_moves(self, x_normed: torch.Tensor, move_idx: torch.Tensor) -> torch.Tensor:
        """Compute action-value logits for specific move indices (B, K) using the Q head."""
        # Map underpromotions (>=4096) to their (rank7, rank8) square pair for Q lookup
        from_sq = (move_idx // 64).clamp(0, 63)
        to_sq = (move_idx % 64).clamp(0, 63)
        qq = self.qq(x_normed)  # (B, 64, q_dim)
        qk = self.qk(x_normed)  # (B, 64, q_dim)
        B = x_normed.size(0)
        b_idx = torch.arange(B, device=x_normed.device).unsqueeze(1)
        q_from = qq[b_idx, from_sq]  # (B, K, q_dim)
        q_to = qk[b_idx, to_sq]      # (B, K, q_dim)
        return (q_from * q_to).sum(dim=-1) * (self.cfg.q_dim**-0.5)

    def forward(
        self,
        boards: torch.Tensor,
        aux: torch.Tensor,
        block_dtype: torch.dtype | None = None,
        return_aux: bool = False,
    ):
        """Returns (policy_logits, value_logits), or with return_aux=True also intermediate
        loop outputs and normalized final hidden state for Q-head / deep supervision."""
        x0 = self.piece(boards) + self.square
        x0 = x0 + (self.castle(aux[:, 0]) + self.ep(aux[:, 1])).unsqueeze(1)

        if block_dtype is not None and block_dtype != x0.dtype:
            with torch.amp.autocast(device_type=x0.device.type, dtype=block_dtype):
                x, intermediates = self._run_blocks(x0, collect_intermediates=return_aux)
        else:
            x, intermediates = self._run_blocks(x0, collect_intermediates=return_aux)

        pol, val_logits = self._heads(x)
        if not return_aux:
            return pol, val_logits
        inter_heads = [self._heads(h) for h in intermediates]
        return pol, val_logits, inter_heads, self.norm(x.float())

    def _run_blocks(self, x0: torch.Tensor, collect_intermediates: bool = False):
        x = x0
        intermediates: list[torch.Tensor] = []
        if self.cfg.loops == 1:
            for b in self.blocks:
                x = b(x, self.templates, self.relpos_idx, 0)
            return x, intermediates

        n_entry = self.cfg.entry_layers
        n_exit = self.cfg.exit_layers
        core_end = self.cfg.layers - n_exit
        assert core_end > n_entry, "core must have at least 1 block"

        for b in self.blocks[:n_entry]:
            x = b(x, self.templates, self.relpos_idx, 0)

        for loop_i in range(self.cfg.loops):
            if loop_i > 0 and self.inject_gate is not None:
                x = x + self.inject_gate[loop_i - 1].to(x.dtype) * x0.to(x.dtype)
            x = x + self.loop_emb[loop_i].to(x.dtype)
            for b in self.blocks[n_entry:core_end]:
                x = b(x, self.templates, self.relpos_idx, loop_i)
            if collect_intermediates and loop_i < self.cfg.loops - 1:
                intermediates.append(x)

        for b in self.blocks[core_end:]:
            x = b(x, self.templates, self.relpos_idx, self.cfg.loops - 1)
        return x, intermediates


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_bishop(model: Bishop, path_prefix: str, dtype: torch.dtype | None = None):
    sd = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if dtype is not None and k.startswith(("blocks.", "templates.")):
            t = t.to(dtype)
        sd[k] = t
    save_file(sd, path_prefix + ".safetensors")
    with open(path_prefix + ".json", "w") as f:
        json.dump(asdict(model.cfg), f, indent=2)


def load_bishop(path_prefix: str, device: str | torch.device = "cpu") -> Bishop:
    with open(path_prefix + ".json") as f:
        cfg = Config(**json.load(f))
    model = Bishop(cfg)
    raw = load_file(path_prefix + ".safetensors", device="cpu")
    sd = {k: v.float() for k, v in raw.items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model
