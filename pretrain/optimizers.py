"""Implements AdamW (Alg. 1) and Muon (Alg. 8) from arXiv:2509.02046v2, as well as 
NorMuon (arXiv:2510.05491) and the Moonlight "rms" scaling variant of Muon.

Both optimizers optionally stash the per-parameter *pre-learning-rate update direction*
in ``state[p]['last_update']`` when ``opt.log_updates`` is set, so the trainer can measure
the norm / stable-rank of the update.
"""
from __future__ import annotations

import torch
import torch.distributed as dist
from torch.optim.optimizer import Optimizer

from model import is_tracked_matrix

# ----- exact hyperparameters: 1.2B @ 1x Chinchilla (paper Tables 160 & 172) -------------
ADAMW_HP = dict(lr=2e-3, betas=(0.9, 0.98), eps=1e-10, weight_decay=0.2)

MUON_MATRIX_HP = dict(lr=4e-3, momentum=0.98, weight_decay=0.1, ns_steps=5, ns_eps=1e-5)
MUON_SCALAR_HP = dict(lr=1.2e-3, betas=(0.8, 0.98), eps=1e-15, weight_decay=0.1)

# Coin-flip (per-step stochastic Muon-or-AdamW on the matrix group). Moonlight RMS-matching puts the
# Muon arm's update at AdamW's scale, so ONE lr + wd serve both arms: anchor them to AdamW's swept
# optimum (Table 160), since that is the scale the matched update lives on.
COINFLIP_HP = dict(lr=ADAMW_HP["lr"],                      # 2e-3, shared by both arms
                   weight_decay=ADAMW_HP["weight_decay"],  # 0.2,  shared by both arms
                   momentum=MUON_MATRIX_HP["momentum"],    # 0.98 (paper Muon), Nesterov
                   nesterov=True,
                   ns_steps=MUON_MATRIX_HP["ns_steps"],    # 5
                   ns_eps=MUON_MATRIX_HP["ns_eps"],        # 1e-5
                   betas=ADAMW_HP["betas"],                # (0.9, 0.98) -- AdamW on matrices
                   eps=ADAMW_HP["eps"],                    # 1e-10
                   muon_rms=0.2)                           # Moonlight target RMS

# NorMuon (arXiv:2510.05491): Muon + per-neuron row normalization. Everything except beta2/scale is
# inherited from the paper's Muon cell, so a NorMuon-vs-Muon comparison isolates the row-norm.
# beta2=0.95 is the NorMuon reference default.
#
# The LR default is deliberately absent: the two `scale` rules live on DIFFERENT LR scales
# ("aspect" ~ Muon's, "rms" ~ AdamW's), so the caller must pass one. See normuon_rownorm.
NORMUON_HP = dict(momentum=MUON_MATRIX_HP["momentum"],      # 0.98 (paper Muon)
                  weight_decay=MUON_MATRIX_HP["weight_decay"],  # 0.1
                  ns_steps=MUON_MATRIX_HP["ns_steps"],      # 5
                  ns_eps=MUON_MATRIX_HP["ns_eps"],          # 1e-5
                  beta2=0.95,
                  nesterov=True)

GRAD_CLIP = 2.0
GLOBAL_BATCH = 256
SEQ_LEN = 4096


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-5):
    """Degree-5 Newton-Schulz (coeffs match paper Alg. 8). Pushes singular values to ~1.
    Runs in bf16 (canonical Muon precision): ~2x faster than fp32 with negligible effect on
    the orthogonalized update's spectrum (stable_rank within ~0.3%)."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16)
    transposed = X.size(0) < X.size(1)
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


def zeropower_batched(G: torch.Tensor, steps: int = 5, eps: float = 1e-5):
    """Batched degree-5 Newton-Schulz over [B, m, n]: orthogonalize each slice independently (same
    coeffs/precision as the 2-D version). Used by head-wise Muon (one slice per attention head). All
    slices in a batch share a shape, so the transpose decision is uniform; norm is per-slice."""
    assert G.ndim == 3
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16)
    transposed = X.size(-2) < X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)             # per-slice Frobenius norm
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)                               # batched (bmm)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


class AdamW(Optimizer):
    """AdamW, paper Algorithm 1 (decoupled weight decay, bias-corrected)."""

    def __init__(self, params, lr, betas=(0.9, 0.98), eps=1e-10, weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, base_lr=lr)
        super().__init__(params, defaults)
        self.log_updates = False

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = (
                group["lr"], group["betas"], group["eps"], group["weight_decay"],
            )
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                m, v = state["m"], state["v"]
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                mhat = m / (1 - b1 ** t)
                vhat = v / (1 - b2 ** t)
                update = mhat / (vhat.sqrt() + eps)        # preconditioned direction
                if self.log_updates:
                    state["last_update"] = update.detach().clone()
                # paper Alg. 1: w_{t+1} = w_t - lr*update - lr*wd*w_t = (1-lr*wd) w_t - lr*update
                # (decoupled WD on the CURRENT weight, not the post-update weight)
                if wd != 0:
                    p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr)


class Muon(Optimizer):
    """Muon, paper Algorithm 8: Nesterov momentum + Newton-Schulz orthogonalization +
    update scaling + decoupled weight decay. For 2-D matrices only.

    ``scale`` selects the orthogonalized-update scaling convention:
      - "aspect" (default, paper Alg. 8): sqrt(max(1, rows/cols)) -- aspect-ratio only, no constant.
        Per-element update RMS is ~1/sqrt(max(m,n)) (=0.0255 for a 1536x1536 matrix). LR anchored to
        Muon's scale (4e-3 at 1.2B).
      - "rms" (Moonlight, arXiv:2502.16982): muon_rms * sqrt(max(rows,cols)) with muon_rms=0.2, which
        normalizes every matrix's per-element update RMS to ~0.2 (~AdamW's). This is the same scaling
        the coin-flip Muon arm uses. It makes the update ~0.2*sqrt(d) bigger than "aspect" on square /
        gate-up matrices (7.84x at d=1536) and ~0.2*sqrt(I) bigger on the down-proj (15.7x) -- NOT a
        global rescale -- so the LR must drop ~8x AND the per-matrix balance shifts. Sweep the LR.
    """

    def __init__(self, params, lr, momentum=0.98, weight_decay=0.1, ns_steps=5, ns_eps=1e-5,
                 scale="aspect", muon_rms=0.2,
                 track_shadow=False, shadow_betas=(0.9, 0.98), shadow_sgd_mom=0.9):
        assert scale in ("aspect", "rms"), f"unknown muon scale '{scale}'"
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                        ns_steps=ns_steps, ns_eps=ns_eps, base_lr=lr, scale=scale, muon_rms=muon_rms,
                        track_shadow=track_shadow, shadow_betas=shadow_betas, shadow_sgd_mom=shadow_sgd_mom)
        super().__init__(params, defaults)
        self.log_updates = False

    def _ortho(self, u, p, ns_steps, ns_eps):
        """Orthogonalize the (momentum-buffered) update. Base Muon: whole-matrix Newton-Schulz.
        Subclasses (MuonHeadwise) override to orthogonalize per attention head."""
        return zeropower_via_newtonschulz5(u, steps=ns_steps, eps=ns_eps)

    def _update_shadow(self, state, g, group):
        """Passively accumulate the moment EMAs the OTHER optimizers would use, on Muon's gradients,
        WITHOUT touching the weights. Saved with the checkpoint so a Muon-trained model can be probed
        for what an Adam (m/v) or SGD (heavy-ball) update would look like at any point. No bias
        correction / eps here -- store the raw EMAs; apply those at probe time."""
        b1, b2 = group["shadow_betas"]
        if "adam_m" not in state:
            state["adam_m"] = torch.zeros_like(g)
            state["adam_v"] = torch.zeros_like(g)
            state["sgd_mom"] = torch.zeros_like(g)
            state["adam_step"] = 0
        state["adam_m"].mul_(b1).add_(g, alpha=1 - b1)         # Adam 1st moment
        state["adam_v"].mul_(b2).addcmul_(g, g, value=1 - b2)  # Adam 2nd moment (the one you named)
        state["sgd_mom"].mul_(group["shadow_sgd_mom"]).add_(g) # SGD heavy-ball buffer
        state["adam_step"] += 1

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mu, wd = group["lr"], group["momentum"], group["weight_decay"]
            ns_steps, ns_eps = group["ns_steps"], group["ns_eps"]
            track = group.get("track_shadow", False)
            scale_mode, muon_rms = group.get("scale", "aspect"), group.get("muon_rms", 0.2)
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                assert g.ndim == 2, "Muon expects 2-D matrix parameters."
                state = self.state[p]
                if "mom" not in state:
                    state["mom"] = torch.zeros_like(g)
                if track:
                    self._update_shadow(state, g, group)      # accumulate Adam m/v + SGD buffers
                buf = state["mom"]
                buf.mul_(mu).add_(g)                       # m = mu*m + g
                u = g.add(buf, alpha=mu)                   # u = g + mu*m  (Nesterov)
                u = self._ortho(u, p, ns_steps, ns_eps)
                if scale_mode == "rms":                            # Moonlight: normalize per-elt RMS -> muon_rms
                    scale = muon_rms * max(p.size(-2), p.size(-1)) ** 0.5
                else:                                              # aspect (paper Alg. 8, default)
                    scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5   # =1 for square attn
                u = u * scale
                if self.log_updates:
                    state["last_update"] = u.detach().clone()
                # paper Alg. 8: w_{t+1} = w_t - lr*u - lr*wd*w_t = (1-lr*wd) w_t - lr*u
                # (decoupled WD on the CURRENT weight, not the post-update weight)
                if wd != 0:
                    p.mul_(1 - lr * wd)
                p.add_(u, alpha=-lr)


class MuonHeadwise(Muon):
    """Muon that orthogonalizes each ATTENTION HEAD's update slice independently (block-wise Newton-
    Schulz), instead of the whole d x d projection. Identical to Muon in every other respect (Nesterov
    momentum, whole-matrix aspect scale, decoupled WD, LR). Only params in `head_specs` are treated
    per-head; all other matrices (MLP) fall through to whole-matrix Muon.

    head_specs: {id(param): (kind, n_heads, head_dim)} where
        kind="qkv": rows are head-structured  [n_h*h_d, d] -> [n_h, h_d, d], NS each [h_d, d] slice
        kind="o"  : cols are head-structured  [d, n_h*h_d] -> [n_h, d, h_d], NS each [d, h_d] slice
    """

    def __init__(self, params, head_specs, **kw):
        super().__init__(params, **kw)
        self.head_specs = head_specs

    def _ortho(self, u, p, ns_steps, ns_eps):
        spec = self.head_specs.get(id(p))
        if spec is None:                                          # MLP etc. -> whole matrix
            return zeropower_via_newtonschulz5(u, steps=ns_steps, eps=ns_eps)
        kind, nh, hd = spec
        m, n = u.shape
        if kind == "qkv":                                        # [nh*hd, d] -> [nh, hd, d]
            U = zeropower_batched(u.view(nh, hd, n), steps=ns_steps, eps=ns_eps)
            return U.reshape(m, n)
        else:                                                    # kind == "o": [d, nh*hd] -> [nh, d, hd]
            U = u.view(m, nh, hd).permute(1, 0, 2).contiguous()
            U = zeropower_batched(U, steps=ns_steps, eps=ns_eps)
            return U.permute(1, 0, 2).reshape(m, n)


def normuon_normalize(O: torch.Tensor, v: torch.Tensor, beta2: float, scale: str, moment: str,
                      eps: float = 1e-10) -> torch.Tensor:
    """normuon_rownorm generalized along a second axis: WHICH second moment to normalize by.

      moment="row"   : NorMuon as published. v is [m,1] -- the per-output-neuron mean of O^2 over
                       columns. Normalizing is then a LEFT DIAGONAL scaling, Ohat = diag(1/sqrt(v)) O,
                       which rescales neurons but PRESERVES the row space that Newton-Schulz whitened.
      moment="coord" : true per-coordinate EMA, v is [m,n] (Adam-style). Normalizing is a HADAMARD
                       division, which does NOT preserve the spectrum -- at t=1 it reduces to
                       sign(O)/sqrt(1-beta2). This is the experiment: does Adam-style coordinate
                       adaptivity on top of orthogonalization help, or undo what makes Muon work?

    `scale` is orthogonal to this and unchanged (see normuon_rownorm's doc): "rms" fixes the update's
    RMS at 0.2 (paper Alg. 1), "aspect" restores Muon's Frobenius norm (released code).

    Bias correction is deliberately omitted for BOTH moments: each scale rule divides by a norm of
    Ohat, which cancels any global scalar on v -- so bias correction is exactly a no-op (up to eps).
    """
    m, n = O.size(-2), O.size(-1)
    O = O.float()
    fro = O.norm()
    if moment == "row":
        v.lerp_((O * O).mean(dim=-1, keepdim=True), 1 - beta2)   # [m,1]
    elif moment == "coord":
        v.lerp_(O * O, 1 - beta2)                                # [m,n]
    else:
        raise ValueError(f"unknown normuon moment {moment!r}, expected 'row' or 'coord'")
    O = O * (1.0 / v.sqrt().add(eps))        # broadcasts for [m,1]; elementwise for [m,n]
    if scale == "rms":
        return O * (0.2 * (m * n) ** 0.5 / (O.norm() + eps))
    if scale == "aspect":
        return O * (fro / (O.norm() + eps) * max(1.0, m / n) ** 0.5)
    raise ValueError(f"unknown normuon scale {scale!r}, expected 'rms' or 'aspect'")


def normuon_rownorm(O: torch.Tensor, v: torch.Tensor, beta2: float, scale: str,
                    eps: float = 1e-10) -> torch.Tensor:
    """NorMuon (arXiv:2510.05491) neuron-wise normalization of an already-orthogonalized update O [m,n].

    Rows of O are output neurons (a Linear weight is [out, in]). Updates the per-row second moment
    v [m,1] in place, then divides each row by sqrt(v) to equalize per-neuron update norms.

    TWO SCALING RULES, because the paper's text and its released code disagree:
      scale="rms":    paper Alg. 1 line 10. eta_hat = 0.2*lr*sqrt(m*n)/||Ohat||_F -- the update is
                      rescaled to an ABSOLUTE RMS of 0.2 (times the caller's lr), uniformly on every
                      matrix. This is the Moonlight-style rule, so it lives on AdamW's LR scale.
      scale="aspect": released normuon.py. Restore O's Frobenius norm, then apply Muon's
                      sqrt(max(1,m/n)) aspect factor -- so ||update||_F is exactly Muon's, and the
                      update RMS falls off as 1/sqrt(fan_in). This lives on MUON's LR scale.
    The two therefore need DIFFERENT learning rates; sweeping them on one grid would be a mistake.

    Both rules divide out any global scale of sqrt(v) (via /||Ohat||_F and via the norm restoration
    respectively), so neither needs bias correction despite v starting at zero.

    Returns the update in fp32; the caller applies p.add_(update, alpha=-lr). NOTE the aspect factor
    lives INSIDE this function, so the caller must NOT also apply Muon's sqrt(max(1,m/n)).

    Everything runs in fp32: zeropower_via_newtonschulz5 returns bf16, and a bf16 running second
    moment is poor numerics.

    Ported from the NanoChat implementation (nanochat/nanochat/muon.py), which was validated against
    the reference: per-variant update equality, RMS/lr == 0.2 for "rms", ||u||_F == Muon's for
    "aspect", and v of shape [m,1].
    """
    m, n = O.size(-2), O.size(-1)
    O = O.float()
    fro = O.norm()
    v.lerp_((O * O).mean(dim=-1, keepdim=True), 1 - beta2)
    O = O * (1.0 / v.sqrt().add(eps))
    if scale == "rms":
        return O * (0.2 * (m * n) ** 0.5 / (O.norm() + eps))
    if scale == "aspect":
        return O * (fro / (O.norm() + eps) * max(1.0, m / n) ** 0.5)
    raise ValueError(f"unknown normuon scale {scale!r}, expected 'rms' or 'aspect'")


class NorMuon(Optimizer):
    """NorMuon (arXiv:2510.05491): Muon (Nesterov momentum + Newton-Schulz) followed by per-neuron
    (row) normalization using an EMA second moment of the ORTHOGONALIZED update.

    Muon drives every singular value to ~1, which equalizes the update across *directions* but leaves
    per-neuron update norms uneven; NorMuon adds a cheap [m,1] second moment to equalize them.
    Memory over Muon: m extra fp32 scalars per m*n matrix (negligible).

    ``scale`` picks the paper's rule ("rms") or the released code's ("aspect") -- see
    normuon_rownorm. They sit on different LR scales.

    Resume: the second-moment buffer lives in self.state, so torch's Optimizer.state_dict() persists
    it automatically -- no custom override needed (unlike CoinFlipMuonAdam's RNG).

    Note the momentum here is the EMA form (buf.lerp_) used by the NorMuon reference, whereas our
    Muon uses the accumulation form (buf.mul_(mu).add_(g)). The two differ only by the constant factor
    (1 - mu), and Newton-Schulz normalizes its input by ||X||_F, so the orthogonalized direction is
    IDENTICAL either way. Kept as the reference has it.
    """

    def __init__(self, params, lr, momentum=0.98, weight_decay=0.1, ns_steps=5, ns_eps=1e-5,
                 beta2=0.95, scale="aspect", moment="row", nesterov=True):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps,
                        ns_eps=ns_eps, beta2=beta2, scale=scale, moment=moment, nesterov=nesterov,
                        base_lr=lr, name="matrix")
        super().__init__(params, defaults)
        self.log_updates = False

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mu, wd = group["lr"], group["momentum"], group["weight_decay"]
            ns_steps, ns_eps = group["ns_steps"], group["ns_eps"]
            beta2, scale, nesterov = group["beta2"], group["scale"], group["nesterov"]
            moment = group["moment"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                assert g.ndim == 2, "NorMuon expects 2-D matrix parameters."
                st = self.state[p]
                if "mom" not in st:
                    st["mom"] = torch.zeros_like(g)
                    # second moment: [m,1] per output neuron (row) or [m,n] per coordinate (coord)
                    st["v"] = (torch.zeros_like(p[..., 0:1], dtype=torch.float32) if moment == "row"
                               else torch.zeros_like(g, dtype=torch.float32))
                buf = st["mom"]
                buf.lerp_(g, 1 - mu)                       # EMA momentum (reference form)
                u = g.lerp(buf, mu) if nesterov else buf   # non-mutating (do not clobber p.grad)
                u = zeropower_via_newtonschulz5(u, steps=ns_steps, eps=ns_eps)
                # normalize + scale. The aspect factor is applied INSIDE, so no extra Muon scale.
                u = normuon_normalize(u, st["v"], beta2, scale, moment)
                if self.log_updates:
                    st["last_update"] = u.detach().clone()
                if wd != 0:
                    p.mul_(1 - lr * wd)                    # decoupled WD, as in Muon
                p.add_(u, alpha=-lr)


@torch.no_grad()
def spectral_power_svd(G: torch.Tensor, p: float = 0.125) -> torch.Tensor:
    """HTMuon heavy-tailed correction (Pang et al. 2026): U S^p V^T via exact SVD (fp32).
    p=0 -> U V^T (Muon polar factor), p=1 -> M (raw SGDM); p in (0,1) is heavier-tailed than Muon.
    Singular values are NOT normalized (unlike Muon's NS, which drives them to ~1)."""
    assert G.ndim == 2
    U, S, Vh = torch.linalg.svd(G.float(), full_matrices=False)
    return ((U * S.pow(p).unsqueeze(-2)) @ Vh).to(G.dtype)


class CoinFlipMuonAdam(Optimizer):
    """Per-step stochastic matrix optimizer: with prob ``muon_prob`` take a Muon step, else AdamW.
    BOTH EMAs (Muon momentum + Adam m/v) are advanced on EVERY step so the picked arm always acts
    from warm state. A single shared LR works via Moonlight RMS-matching (arXiv:2502.16982): the Muon
    update is scaled by ``muon_rms * sqrt(max(m, n))`` so its RMS ~= 0.2 ~= AdamW's, so both arms reuse
    one LR (and WD). ONE coin per step, identical across DDP ranks (seeded CPU generator advanced in
    lockstep) — with DDP-averaged grads, every rank produces the identical update, so params stay in
    sync with no extra communication. 2-D params only.

    ``coin_anneal``: if set, p(Muon) is linearly annealed 1.0 -> 0.0 over ``anneal_steps`` (the per-step
    coin probability = max(0, 1 - t/anneal_steps)), overriding ``muon_prob``.
    Port of nanochat/nanochat/muon.py::CoinFlipMuonAdam + decoupled WD + coin_anneal + update logging."""

    def __init__(self, params, lr=2e-3, muon_prob=0.5, momentum=0.98, nesterov=True, ns_steps=5,
                 ns_eps=1e-5, betas=(0.9, 0.98), eps=1e-10, weight_decay=0.2, muon_rms=0.2,
                 coin_seed=0, coin_anneal=False, anneal_steps=1):
        defaults = dict(lr=lr, muon_prob=muon_prob, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, ns_eps=ns_eps, betas=betas, eps=eps,
                        weight_decay=weight_decay, muon_rms=muon_rms, base_lr=lr, name="matrix")
        super().__init__(params, defaults)
        self.log_updates = False
        self._gen = torch.Generator().manual_seed(coin_seed)   # identical on every rank
        self.coin_anneal = bool(coin_anneal)
        self.anneal_steps = max(1, int(anneal_steps))
        self.last_choice = None
        self.last_prob = None
        self._n_muon = 0
        self._n_total = 0

    # -- exact resume -------------------------------------------------------------------------
    # torch's Optimizer.state_dict() serializes self.state + param_groups but NOT custom attrs, so
    # without these overrides a resumed run would restart the coin sequence from `coin_seed` and (for
    # coin_anneal) restart the schedule at p=1.0 -- silently breaking the exact-resume guarantee.
    def state_dict(self):
        sd = super().state_dict()
        sd["coin"] = {"gen": self._gen.get_state(),      # ByteTensor: the RNG stream position
                      "n_total": self._n_total,
                      "n_muon": self._n_muon}
        return sd

    def load_state_dict(self, sd):
        sd = dict(sd)                                    # don't mutate the caller's dict
        coin = sd.pop("coin", None)
        super().load_state_dict(sd)
        if coin is None:
            raise RuntimeError("checkpoint has no 'coin' state: it predates the coin-flip resume fix, "
                               "so the coin sequence cannot be resumed exactly")
        # `_gen` is a CPU Generator, but train.py loads checkpoints with map_location=<cuda device>,
        # which moves every tensor -- including this ByteTensor -- onto the GPU. set_state() then
        # rejects it. Force it back to a CPU uint8 tensor.
        self._gen.set_state(coin["gen"].detach().to("cpu", torch.uint8))
        self._n_total, self._n_muon = int(coin["n_total"]), int(coin["n_muon"])

    def p_muon(self) -> float:
        """The coin probability that WILL be used on the next step."""
        if self.coin_anneal:
            return max(0.0, 1.0 - self._n_total / self.anneal_steps)
        return float(self.param_groups[0]["muon_prob"])

    def muon_frac(self) -> float:
        """Realized cumulative fraction of Muon steps taken so far."""
        return self._n_muon / max(1, self._n_total)

    @torch.no_grad()
    def step(self):
        prob = self.p_muon()
        use_muon = torch.rand((), generator=self._gen).item() < prob   # one coin / step, all ranks
        self.last_choice = "muon" if use_muon else "adam"
        self.last_prob = prob
        self._n_muon += int(use_muon); self._n_total += 1
        for group in self.param_groups:
            b1, b2 = group["betas"]; eps = group["eps"]; lr = group["lr"]; wd = group["weight_decay"]
            mu, nesterov = group["momentum"], group["nesterov"]
            ns, ns_eps = group["ns_steps"], group["ns_eps"]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                assert g.ndim == 2, "CoinFlipMuonAdam expects 2-D matrix parameters."
                st = self.state[p]
                if "mom" not in st:
                    st["mom"] = torch.zeros_like(g); st["m"] = torch.zeros_like(g)
                    st["v"] = torch.zeros_like(g); st["t"] = 0
                # advance BOTH EMAs every step (do not mutate g), so whichever arm the coin picks
                # always acts from warm state
                st["mom"].lerp_(g, 1 - mu)                 # Muon momentum buffer (EMA)
                st["m"].lerp_(g, 1 - b1)                    # Adam 1st moment
                st["v"].lerp_(g.square(), 1 - b2)          # Adam 2nd moment
                st["t"] += 1; t = st["t"]
                if use_muon:
                    u = g.lerp(st["mom"], mu) if nesterov else st["mom"]
                    u = zeropower_via_newtonschulz5(u, steps=ns, eps=ns_eps)
                    u = u * (group["muon_rms"] * max(p.size(-2), p.size(-1)) ** 0.5)  # Moonlight RMS-match
                else:
                    mhat = st["m"] / (1 - b1 ** t); vhat = st["v"] / (1 - b2 ** t)
                    u = mhat / (vhat.sqrt() + eps)
                if self.log_updates:
                    st["last_update"] = u.detach().clone()
                if wd != 0:
                    p.mul_(1 - lr * wd)                    # decoupled WD (shared, both arms)
                p.add_(u, alpha=-lr)
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0 and self._n_total % 250 == 0:
            print(f"[coinflip] step {self._n_total}: muon_frac={self.muon_frac():.4f} "
                  f"p(Muon)={prob:.3f} (last={self.last_choice})", flush=True)


class HTMuon(Optimizer):
    """Heavy-tailed Muon (Pang et al. 2026): Muon momentum + Nesterov, then U S^p V^T (exact SVD)
    instead of the polar factor U V^T, with Muon's sqrt(max(1, m/n)) scaling and decoupled WD.
    2-D params only, p=0.125.

    Distributed ("Dist") behaviour: exact SVD is expensive, so under DDP (grads already averaged &
    identical on all ranks) the momentum buffers are advanced on *every* rank (cheap lerp, keeps them
    consistent) but only the **owner** rank (round-robin by position within each shape group) computes
    the SVD + applies its update; an ``all_gather`` then replicates every owner's updated param to all
    ranks. On logging steps it falls back to a fully-local path so rank 0 can stash every matrix's
    update without diverging momentum. Single-GPU / non-distributed runs always use the local path."""

    def __init__(self, params, lr=4e-3, momentum=0.95, nesterov=True, p=0.125, weight_decay=0.1):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, p=p,
                        weight_decay=weight_decay, base_lr=lr, name="matrix")
        params = list(params)
        assert all(q.ndim == 2 for q in params), "HTMuon expects 2-D parameters only"
        # group by shape (for the block-cyclic distributed all_gather)
        shapes = sorted({q.shape for q in params})
        groups = []
        for shape in shapes:
            gp = [q for q in params if q.shape == shape]
            groups.append(dict(params=gp, zero_buffer=torch.zeros_like(gp[0])))
        super().__init__(groups, defaults)
        self.log_updates = False

    def _advance(self, group, p):
        st = self.state[p]
        if "momentum_buffer" not in st:
            st["momentum_buffer"] = torch.zeros_like(p.grad)
        st["momentum_buffer"].lerp_(p.grad, 1 - group["momentum"])   # EMA momentum

    def _direction(self, group, p):
        buf = self.state[p]["momentum_buffer"]
        u = p.grad.lerp(buf, group["momentum"]) if group["nesterov"] else buf
        u = spectral_power_svd(u, p=group["p"])
        return u * max(1.0, p.size(-2) / p.size(-1)) ** 0.5

    def _apply(self, group, p):
        u = self._direction(group, p)
        if self.log_updates:
            self.state[p]["last_update"] = u.detach().clone()
        lr, wd = group["lr"], group["weight_decay"]
        if wd != 0:
            p.mul_(1 - lr * wd)                                       # decoupled WD (= Muon's)
        p.add_(u, alpha=-lr)

    @torch.no_grad()
    def step(self):
        distributed = dist.is_initialized() and dist.get_world_size() > 1
        # 1) advance momentum on ALL ranks (cheap; keeps buffers identical everywhere)
        for group in self.param_groups:
            for p in group["params"]:
                assert p.grad is not None
                self._advance(group, p)
        # 2) compute + apply updates
        if not distributed or self.log_updates:
            for group in self.param_groups:              # local path: identical on all ranks
                for p in group["params"]:
                    self._apply(group, p)
            return
        rank, world = dist.get_rank(), dist.get_world_size()
        ag_futures = []
        for group in self.param_groups:                  # sharded path: owner does SVD, all_gather sync
            params = group["params"]; zbuf = group["zero_buffer"]
            for base_i in range(0, len(params), world):
                owner_idx = base_i + rank
                if owner_idx < len(params):
                    self._apply(group, params[owner_idx])
                ag_in = params[owner_idx] if owner_idx < len(params) else zbuf
                ag_out = list(params[base_i:base_i + world])
                ag_out.extend([torch.empty_like(zbuf) for _ in range(world - len(ag_out))])
                ag_futures.append(dist.all_gather(ag_out, ag_in, async_op=True).get_future())
        torch.futures.collect_all(ag_futures).wait()


def spectral_power_p13(G: torch.Tensor, steps: int = 6, c: float = 0.66, eps: float = 1e-7):
    """Muonp fractional spectral power p=1/3 (Dong & Sawin 2026): approximate U S^{1/3} V^T for
    G = U S V^T, matmul-only and bf16-stable. Port of muon-p utils.poly_third: normalize by Frobenius
    norm (sigma_max<=1), operate on the wide orientation, iterate Y <- Y + c(X - Y Y^T Y) (the scalar map
    y+c(x-y^3) has fixed point x^{1/3}). N=steps=6, c=0.66 per the paper."""
    assert G.ndim == 2
    X = G.to(torch.bfloat16) / (G.norm() + eps)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    Y = X
    for _ in range(steps):
        Y = Y - c * (Y @ Y.T @ Y - X)
    if transposed:
        Y = Y.T
    return Y.to(G.dtype)


class MuonP(Optimizer):
    """Muonp (Dong & Sawin 2026): Muon momentum + Nesterov, then U S^{1/3} V^T (fractional spectral power,
    via the matmul-only poly_third iteration) with **unit-RMS** scaling (‖update‖_F = √(m·n)) and decoupled
    weight decay. A one-line ablation of Muon: replaces the NS polar factor (all σ→1, √max(1,m/n) scaling)
    with σ^{1/3}, unit-RMS-normalized. 2-D params only. c=0.66, ns_steps=6. Because unit-RMS re-normalizes,
    the update magnitude is scale-invariant to the momentum magnitude (so the classic-momentum convention
    below, matching this codebase's Muon, is equivalent in scale to nanochat's EMA-momentum MuonP)."""

    def __init__(self, params, lr, momentum=0.98, weight_decay=0.1, ns_steps=6, c=0.66):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps,
                        c=c, base_lr=lr, name="matrix")
        super().__init__(params, defaults)
        self.log_updates = False

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mu, wd = group["lr"], group["momentum"], group["weight_decay"]
            ns, c = group["ns_steps"], group["c"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                assert g.ndim == 2, "MuonP expects 2-D matrix parameters."
                state = self.state[p]
                if "mom" not in state:
                    state["mom"] = torch.zeros_like(g)
                buf = state["mom"]
                buf.mul_(mu).add_(g)                        # m = mu*m + g   (matches this codebase's Muon)
                u = g.add(buf, alpha=mu)                    # u = g + mu*m   (Nesterov)
                u = spectral_power_p13(u, steps=ns, c=c)
                u = u * ((u.size(0) * u.size(1)) ** 0.5 / (u.norm() + 1e-7))   # unit-RMS (Muonp scaling)
                if self.log_updates:
                    state["last_update"] = u.detach().clone()
                if wd != 0:
                    p.mul_(1 - lr * wd)
                p.add_(u, alpha=-lr)


def split_param_groups(model):
    """Return (matrix_params, scalar_params): tracked layer matrices vs everything else
    (embedding, head, norms, biases). Lists of (name, param)."""
    matrix, scalar = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if is_tracked_matrix(name, p):
            matrix.append((name, p))
        else:
            scalar.append((name, p))
    return matrix, scalar


class SGD(Optimizer):
    """Plain SGD with (Nesterov) heavy-ball momentum + decoupled weight decay, for the matrix group.
    The raw-gradient baseline: NO spectral normalization or shape scaling (unlike Muon). It is exactly the
    p=1 endpoint of the Muon^p family (raw momentum matrix M = U S V^T, no spectral reshaping). The momentum
    buffer uses the same classic convention (buf = mu*buf + g) as Muon/MuonP; with mu MATCHED to Muon's 0.98
    the buffer is continuous across an optimizer swap, so --warm-muon-momentum transfers it cleanly (no
    first-step spike — the spike only happens if mu is mismatched)."""

    def __init__(self, params, lr, momentum=0.98, nesterov=True, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        weight_decay=weight_decay, base_lr=lr, name="matrix")
        super().__init__(params, defaults)
        self.log_updates = False

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mu, nest, wd = group["lr"], group["momentum"], group["nesterov"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "mom" not in state:
                    state["mom"] = torch.zeros_like(g)
                buf = state["mom"]
                buf.mul_(mu).add_(g)                       # m = mu*m + g  (classic momentum)
                u = g.add(buf, alpha=mu) if nest else buf  # Nesterov: u = g + mu*m ; else u = m
                if self.log_updates:
                    state["last_update"] = u.detach().clone()
                if wd != 0:
                    p.mul_(1 - lr * wd)
                p.add_(u, alpha=-lr)


def _scalar_adamw(s_params, scalar_lr: float | None = None, scalar_eps: float | None = None):
    """AdamW over the scalar group (embedding / LM head / norms) at MUON_SCALAR_HP, with optional LR /
    eps overrides. The hp dict is passed as BOTH the param-group and the defaults, so ``base_lr`` equals
    the (possibly overridden) lr and the scheduler decays from the right peak.

    Both overrides are needed to reach the paper's non-1.2B settings: at 520M, Muon's scalar group uses
    eta_adam 2.4e-3 (1x) / 1.2e-3 (2x) and eps 1e-25, against the 1.2B's 1.2e-3 and 1e-15.
    """
    shp = {**MUON_SCALAR_HP,
           **({"lr": scalar_lr} if scalar_lr is not None else {}),
           **({"eps": scalar_eps} if scalar_eps is not None else {})}
    return AdamW([{"params": s_params, "name": "scalar", **shp}], **shp)


def build_optimizers(model, which: str, lr: float | None = None, total_steps: int | None = None,
                     scalar_lr: float | None = None, scalar_eps: float | None = None,
                     muon_prob: float = 0.5, coin_seed: int = 0, normuon_scale: str = "aspect",
                     normuon_moment: str = "row", weight_decay: float | None = None,
                     muon_scale: str = "aspect"):
    """Build the optimizer(s) for the run.

    Returns ``optims`` (list of Optimizer). Each param group carries ``name`` in
    {"matrix","scalar"} and ``base_lr`` for the scheduler / logging.

    - adam: a single AdamW over two groups (both lr 2e-3), matching the all-AdamW run.
    - muon: Muon over the matrix group + AdamW over the scalar group (embed/head/norm).
    - coinflip / coinflip_anneal: CoinFlipMuonAdam over the matrix group (Moonlight single shared LR,
      anchored to the AdamW LR 2e-3) + AdamW over the scalar group. `coinflip_anneal` linearly anneals
      p(Muon) 1.0 -> 0.0 over `total_steps`.
    - htmuon: HTMuon (p=0.125, anchored to the Muon LR 4e-3) over the matrix group + AdamW over scalars.

    Matrix-family runs (muon/coinflip/htmuon) keep the non-matrix params on AdamW at MUON_SCALAR_HP,
    identical to the muon baseline, so only the matrix optimizer differs.

    ``lr`` (optional) overrides the main matrix LR (for adam, the single AdamW LR over all params).
    ``scalar_lr`` (optional) overrides the LR of the scalar group (embedding / LM head / norms), which
    otherwise always runs at MUON_SCALAR_HP's 1.2e-3. Used to test how sensitive the matrix-optimizer
    comparison is to that (otherwise never-swept) knob.
    """
    matrix, scalar = split_param_groups(model)
    m_params = [p for _, p in matrix]
    s_params = [p for _, p in scalar]

    if which == "adam":
        hp = {**ADAMW_HP, **({"lr": lr} if lr is not None else {}),
              **({"weight_decay": weight_decay} if weight_decay is not None else {})}
        # scalar_lr must also set base_lr on that group, else the scheduler would decay from hp["lr"]
        shp = {**hp, **({"lr": scalar_lr, "base_lr": scalar_lr} if scalar_lr is not None else {})}
        opt = AdamW(
            [
                {"params": m_params, "name": "matrix", **hp},
                {"params": s_params, "name": "scalar", **shp},
            ],
            **hp,
        )
        return [opt]

    if which == "muon":
        mhp = {**MUON_MATRIX_HP, **({"lr": lr} if lr is not None else {}),
               **({"weight_decay": weight_decay} if weight_decay is not None else {})}
        muon = Muon([{"params": m_params, "name": "matrix", **mhp}], scale=muon_scale, **mhp)
        adam = _scalar_adamw(s_params, scalar_lr, scalar_eps)
        return [muon, adam]

    if which == "muon_shadow":
        # Identical Muon training (bit-for-bit same weight trajectory), but ALSO accumulate the Adam
        # m/v and SGD momentum EMAs on the matrix params (never applied) so the final checkpoint can be
        # probed for what an Adam / SGD update would look like. Shadow Adam uses AdamW's betas (0.9,0.98).
        mhp = {**MUON_MATRIX_HP, **({"lr": lr} if lr is not None else {}),
               **({"weight_decay": weight_decay} if weight_decay is not None else {})}
        muon = Muon([{"params": m_params, "name": "matrix", **mhp}],
                    track_shadow=True, shadow_betas=(ADAMW_HP["betas"][0], ADAMW_HP["betas"][1]),
                    shadow_sgd_mom=0.9, **mhp)
        adam = _scalar_adamw(s_params, scalar_lr, scalar_eps)
        return [muon, adam]

    if which == "muon_headwise":
        # Same as muon, but orthogonalize each attention head's update slice independently.
        mhp = {**MUON_MATRIX_HP, **({"lr": lr} if lr is not None else {}),
               **({"weight_decay": weight_decay} if weight_decay is not None else {})}
        cfg = model.config                                   # LLaMAConfig: nheads/kvheads/emb_dim
        nh, kvh, hd = cfg.nheads, cfg.kvheads, cfg.emb_dim // cfg.nheads
        specs = {}                                           # id(param) -> (kind, n_heads, head_dim)
        for name, p in matrix:
            if "in_proj.query" in name:
                specs[id(p)] = ("qkv", nh, hd)
            elif "in_proj.key" in name or "in_proj.value" in name:
                specs[id(p)] = ("qkv", kvh, hd)              # k/v use kvheads (== nh when no GQA)
            elif "attn.dense" in name:
                specs[id(p)] = ("o", nh, hd)
            # MLP matrices (wg/w1/w2): no spec -> whole-matrix Muon
        muon = MuonHeadwise([{"params": m_params, "name": "matrix", **mhp}], head_specs=specs, **mhp)
        adam = _scalar_adamw(s_params, scalar_lr, scalar_eps)
        return [muon, adam]

    if which in ("coinflip", "coinflip_anneal"):
        # Moonlight RMS-match => one shared LR/WD for both arms, anchored to AdamW's (COINFLIP_HP).
        hp = {**COINFLIP_HP, **({"lr": lr} if lr is not None else {})}
        cf = CoinFlipMuonAdam(m_params, muon_prob=muon_prob, coin_seed=coin_seed,
                              coin_anneal=(which == "coinflip_anneal"),
                              anneal_steps=(total_steps or 1), **hp)
        adam = _scalar_adamw(s_params, scalar_lr, scalar_eps)
        return [cf, adam]

    if which == "normuon":
        # NorMuon replaces Muon on the matrix group; scalars stay on AdamW exactly as in the Muon
        # baseline, so the ONLY difference from `muon` is the row normalization.
        # No LR default: "aspect" sits on Muon's LR scale, "rms" on AdamW's -- the caller must choose.
        if lr is None:
            raise ValueError("normuon requires an explicit --lr: the 'aspect' scale lives on Muon's "
                             "LR scale and 'rms' on AdamW's, so there is no single sensible default")
        nm = NorMuon(m_params, lr=lr, scale=normuon_scale, moment=normuon_moment, **NORMUON_HP)
        adam = _scalar_adamw(s_params, scalar_lr, scalar_eps)
        return [nm, adam]

    if which == "htmuon":
        # HTMuon uses Muon's sqrt(max) scaling => LR anchored to the Muon matrix LR (4e-3), Muon's WD (0.1)
        mlr = lr if lr is not None else MUON_MATRIX_HP["lr"]
        ht = HTMuon(m_params, lr=mlr, momentum=0.95, nesterov=True, p=0.125,
                    weight_decay=MUON_MATRIX_HP["weight_decay"])
        adam = _scalar_adamw(s_params, scalar_lr, scalar_eps)
        return [ht, adam]

    if which == "muonp":
        # MuonP uses unit-RMS scaling => LR anchored MUCH lower (~30-40x below Muon); default falls back to
        # the Muon LR only as a placeholder — SFT always passes an explicit --lr in the muonp grid.
        mlr = lr if lr is not None else MUON_MATRIX_HP["lr"]
        mp = MuonP(m_params, lr=mlr, momentum=0.98, weight_decay=MUON_MATRIX_HP["weight_decay"],
                   ns_steps=6, c=0.66)
        adam = _scalar_adamw(s_params, scalar_lr, scalar_eps)
        return [mp, adam]

    if which == "sgd":
        # raw-gradient baseline (= Muon^p p=1 endpoint): SGD(momentum) on matrices, AdamW on scalars
        # (same split as muon/muonp). momentum MATCHED to Muon's 0.98 so --warm-muon-momentum transfers the
        # buffer cleanly (shared momentum with muon/muonp; only the matrix transform differs). No default LR
        # anchor — raw grads put SGD's useful LR in a very different range, so --lr must be swept explicitly.
        mlr = lr if lr is not None else MUON_MATRIX_HP["lr"]
        sgd = SGD(m_params, lr=mlr, momentum=0.98, nesterov=True, weight_decay=0.0)
        adam = _scalar_adamw(s_params, scalar_lr, scalar_eps)
        return [sgd, adam]

    raise ValueError(f"unknown optimizer '{which}' "
                     "(expected adam|muon|coinflip|coinflip_anneal|htmuon|muonp|sgd)")


def set_log_updates(optims, flag: bool):
    for opt in optims:
        opt.log_updates = flag
        if not flag:
            # free the stashed pre-LR update tensors (large for embedding/head) between
            # logging steps so they don't sit in GPU memory the other ~90% of the time
            for st in opt.state.values():
                st.pop("last_update", None)


def get_last_update(optims, param):
    for opt in optims:
        st = opt.state.get(param)
        if st is not None and "last_update" in st:
            return st["last_update"]
    return None
