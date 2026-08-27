"""Moonlight's Muon (arXiv:2502.16982 sec 2.2), FSDP2 / DTensor-aware.

This is the *paper's own* variant, not the one in fantastic/optimizers.py, and the difference is the
whole reason Table 7 can be reproduced with a single learning rate for both arms:

    fantastic/optimizers.py (Muon paper Alg. 8):  W <- W - lr * NS(M) * sqrt(max(1, A/B))
    Moonlight eq. (4):                           W <- W - lr * (0.2 * NS(M) * sqrt(max(A, B)) + wd*W)

NS(M) has RMS ~ 1/sqrt(max(A,B)) (Moonlight Lemma 1), so the 0.2*sqrt(max(A,B)) factor pins the
update RMS at ~0.2 for every matrix shape -- which is AdamW's typical update RMS. That is what lets
Moonlight "directly reuse the learning rate and weight decay tuned for AdamW" (sec 2.2), i.e. run
both arms of Table 7 at the paper's single stated 2e-5 cosine schedule. Using our repo's Alg.8
scaling here would silently make the Muon arm run at a ~1/(0.2*max(A,B)) different effective LR.

Hyper-parameters follow the paper: Nesterov momentum mu=0.95, 5 Newton-Schulz steps, coefficients
(3.4445, -4.7750, 2.0315).

Distributed: matches the paper's Algorithm 1 (Distributed Muon). Under FSDP2 the gradient a rank
holds is already reduce-scattered (line 2), so we apply momentum to the local shard (line 4),
all-gather the momentum-buffered update into the full matrix (line 6, DTensor.full_tensor),
Newton-Schulz the full matrix (line 8), and keep only this rank's slice of the result (line 9).
Newton-Schulz is deterministic and every rank feeds it the identical full matrix, so re-sharding the
result is a free local slice -- no second collective.
"""
from __future__ import annotations

import math

import torch
from torch.optim import Optimizer

try:                                                   # available whenever torch.distributed is built
    from torch.distributed.tensor import DTensor, distribute_tensor
except ImportError:                                    # pragma: no cover
    DTensor, distribute_tensor = (), None


def newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Degree-5 Newton-Schulz orthogonalization, Moonlight eq. (2) coefficients. Runs in bf16
    (canonical Muon precision), returns G's dtype."""
    assert G.ndim == 2, G.shape
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16)
    # Work on the WIDE orientation so the Gram matrix X@X.T is [min(A,B), min(A,B)]. NS commutes
    # with transposition (NS(G).T == NS(G.T)), so this only changes cost -- but it changes it a lot:
    # for Qwen's 18944x3584 MLP matrices the tall orientation would build an 18944x18944 Gram matrix
    # (~28x the FLOPs and 700 MB per temporary).
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


def _full(x):
    """DTensor -> replicated plain tensor (all-gather); plain tensor -> itself."""
    return x.full_tensor() if isinstance(x, DTensor) else x


def _local_slice(full: torch.Tensor, ref):
    """`full` is identical on every rank; return the piece of it that lines up with ref's local shard.

    DTensor's Shard(d) placement is torch.chunk(t, mesh_size, dim=d) semantics, so this is a pure
    local slice -- no collective (Algorithm 1 line 9, "discard the rest of U"). Falls back to
    distribute_tensor (which does communicate) if the placement is anything we don't recognise or
    the shapes disagree, e.g. an uneven split that FSDP2 padded."""
    if not isinstance(ref, DTensor):
        return full
    local = ref.to_local()
    pl = ref.placements
    if len(pl) == 1 and pl[0].is_shard():
        dim = pl[0].dim
        mesh = ref.device_mesh
        chunks = torch.chunk(full, mesh.size(), dim=dim)
        r = mesh.get_local_rank()
        if r < len(chunks) and chunks[r].shape == local.shape:
            return chunks[r]
    return distribute_tensor(full, ref.device_mesh, pl).to_local()


class MoonlightMuon(Optimizer):
    """Muon per Moonlight eq. (3)+(4). 2-D parameters only; pair it with AdamW for everything else
    (embeddings, lm_head, norms), sharing the same lr/wd, exactly as the paper prescribes."""

    def __init__(self, params, lr, momentum=0.95, weight_decay=0.0, ns_steps=5, rms_scale=0.2):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                                      ns_steps=ns_steps, rms_scale=rms_scale))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, mu, wd = group["lr"], group["momentum"], group["weight_decay"]
            ns_steps, rms = group["ns_steps"], group["rms_scale"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "mom" not in st:
                    st["mom"] = torch.zeros_like(g)
                buf = st["mom"]
                buf.mul_(mu).add_(g)                    # M_t = mu*M_{t-1} + G_t   (local shard)
                u = g.add(buf, alpha=mu)                # Nesterov: mu*M_t + G_t   (paper footnote 1)

                full = _full(u)                         # all-gather -> [A, B]
                assert full.ndim == 2, f"Muon expects 2-D parameters, got {tuple(full.shape)}"
                A, B = full.shape
                o = _local_slice(newton_schulz5(full, steps=ns_steps), p.data)
                # eq. (4): W <- W - lr*(0.2 * O * sqrt(max(A,B)) + wd*W), applied shard-locally
                w = p.data.to_local() if isinstance(p.data, DTensor) else p.data
                if wd:
                    w.mul_(1 - lr * wd)
                w.add_(o, alpha=-lr * rms * math.sqrt(max(A, B)))
        return loss


def update_rms(o: torch.Tensor, rms_scale: float = 0.2) -> float:
    """RMS of the scaled Muon update for a matrix -- ~0.2 by construction. Used by the trainer's
    sanity logging (and by test_muon_moonlight.py) to verify the RMS matching empirically."""
    A, B = o.shape
    return float((o * rms_scale * math.sqrt(max(A, B))).pow(2).mean().sqrt())
