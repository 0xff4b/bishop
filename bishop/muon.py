"""Minimal, standalone Muon optimizer (Newton-Schulz orthogonalized SGD-momentum)
matching Keller Jordan's Muon / MLX Muon used by d3xvn/pawn.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def _zeropower_via_newtonschulz5_batched(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Batched Newton-Schulz orthogonalization over (..., M, N) tensors in bfloat16."""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Fast batched Muon optimizer for 2D hidden weight matrices.

    Groups matrices by shape and runs a single batched bfloat16 Newton-Schulz
    pass per shape group, making Muon ~50-100x faster on GPU than per-tensor loops.
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]

            by_shape: dict[tuple[int, int], list[torch.Tensor]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                by_shape.setdefault((p.size(0), p.size(1)), []).append(p)

            for shape, plist in by_shape.items():
                grads = torch.stack([p.grad for p in plist], dim=0)
                bufs = []
                for p in plist:
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(p.grad)
                    bufs.append(st["momentum_buffer"])
                buf_stack = torch.stack(bufs, dim=0)
                buf_stack.mul_(mu).add_(grads)
                updates = grads.add(buf_stack, alpha=mu) if nesterov else buf_stack
                orths = _zeropower_via_newtonschulz5_batched(updates, steps=ns_steps)
                scale = max(1.0, shape[0] / shape[1]) ** 0.5
                for i, p in enumerate(plist):
                    self.state[p]["momentum_buffer"].copy_(buf_stack[i])
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orths[i], alpha=-lr * scale)
        return loss
