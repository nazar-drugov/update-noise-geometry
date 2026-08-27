"""Per-matrix diagnostics.

For each tracked matrix W we log, for param / grad / update:
  - norm/<kind>/<name>        Frobenius norm  ||W||_F
  - stable_rank/<kind>/<name> ||W||_F^2 / sigma_max^2

sigma_max (spectral norm) is estimated with a few power-iteration steps (warm-started across
logging calls) to avoid a full SVD on ~224 matrices every logging step. Stable rank is
scale-invariant, so gradient clipping does not affect stable_rank/grad.
"""
from __future__ import annotations

import torch

from model import tracked_matrix_params, embedding_head_params, short_name
from optimizers import get_last_update


@torch.no_grad()
def _spectral_norm(W: torch.Tensor, cache: dict, key: str, iters: int = 8, eps: float = 1e-12):
    """Top singular value via power iteration on W^T W, warm-started from ``cache[key]``."""
    Wf = W.detach().float()
    m, n = Wf.shape
    v = cache.get(key)
    if v is None or v.shape[0] != n:
        v = torch.randn(n, device=Wf.device, dtype=torch.float32)
        v = v / (v.norm() + eps)
    for _ in range(iters):
        u = Wf @ v
        u = u / (u.norm() + eps)
        v = Wf.t() @ u
        sigma = v.norm()
        v = v / (sigma + eps)
    cache[key] = v.detach()
    return float(sigma)


@torch.no_grad()
def _matrix_stats(W: torch.Tensor, cache: dict, key: str):
    fro = float(W.detach().float().norm())
    spec = _spectral_norm(W, cache, key)
    stable_rank = (fro * fro) / (spec * spec + 1e-20)
    return fro, stable_rank


@torch.no_grad()
def avg_logit_entropy(logits, max_positions: int = 4096, chunk_positions: int = 1024) -> float:
    """Mean entropy (nats) of the softmax over the vocab, averaged across token positions in
    ``logits`` ([batch, seq, vocab]). H = -sum_v p_v log p_v with p = softmax(logits).

    To keep memory tiny (vocab ~128k), it evenly subsamples up to ``max_positions`` positions
    (a few thousand gives a very tight estimate of the per-step mean) and reduces in fp32 in
    small chunks (peak ~1.5 GB)."""
    flat = logits.detach().reshape(-1, logits.shape[-1])
    if flat.shape[0] > max_positions:
        stride = flat.shape[0] // max_positions
        flat = flat[::stride][:max_positions]  # even spread across the batch's sequences
    h_sum, n = 0.0, 0
    for c in flat.split(chunk_positions, dim=0):
        lp = torch.log_softmax(c.float(), dim=-1)
        h_sum += float(-(lp.exp() * lp).sum(dim=-1).sum())
        n += c.shape[0]
    return h_sum / max(n, 1)


class MatrixLogger:
    """Logs norm + stable rank of param/grad/update for every tracked layer matrix."""

    def __init__(self, model, writer):
        self.writer = writer
        # layer matrices (attn/mlp) + the (un)embedding matrices
        self.tracked = {**tracked_matrix_params(model), **embedding_head_params(model)}
        self.tags = {name: short_name(name) for name in self.tracked}
        self._cache: dict[str, torch.Tensor] = {}  # power-iteration warm-start vectors

    def _log(self, kind: str, name: str, tensor: torch.Tensor, step: int):
        tag = self.tags[name]
        fro, srank = _matrix_stats(tensor, self._cache, f"{kind}:{name}")
        self.writer.add_scalar(f"norm/{kind}/{tag}", fro, step)
        self.writer.add_scalar(f"stable_rank/{kind}/{tag}", srank, step)

    @torch.no_grad()
    def log_grad(self, step: int):
        """Call BEFORE gradient clipping so norm/grad reflects the raw gradient."""
        for name, p in self.tracked.items():
            if p.grad is not None:
                self._log("grad", name, p.grad, step)

    @torch.no_grad()
    def log_input_embeddings(self, embedding_module, input_ids, step: int):
        """Stable rank + norm of the token embeddings fed into the model this step.

        Re-runs the embedding lookup eagerly (compile-safe; weights are shared with the
        trained model) on the given microbatch's tokens, treats the result as a
        [batch*seq, emb_dim] matrix, and logs its stable rank / Frobenius norm.
        """
        x = embedding_module(input_ids)            # [B, T, D]
        X = x.reshape(-1, x.shape[-1])             # [B*T, D]
        fro, srank = _matrix_stats(X, self._cache, "input_embeddings")
        self.writer.add_scalar("stable_rank/input_embeddings", srank, step)
        self.writer.add_scalar("norm/input_embeddings", fro, step)

    @torch.no_grad()
    def log_layer_activations(self, model, input_ids, step: int, max_positions: int = 4096):
        """Stable rank + Frobenius norm of three activations per transformer block:

          activation/layers.<i>       the block output -- the residual stream *between* layers
          activation_attn/layers.<i>  the attention sub-layer output (post attn.dense), the
                                      contribution *before* it is added to the residual stream
          activation_mlp/layers.<i>   the MLP/ff_sub_layer output (post w2), the contribution
                                      *before* it is added to the residual stream

        Captures via temporary forward hooks during a single extra eager forward of the given
        microbatch through the (uncompiled) ``model`` -- compile-safe, since it never touches
        the compiled training path. Each activation [B, T, D] is treated as a [B*T, D] matrix,
        row-subsampled to ``max_positions`` (a tight estimate of the activation's effective rank
        in the D=1280 space) and reduced in fp32 inside the hook so only one is resident at a
        time. The attn/mlp hooks fire on the sub-modules before LLaMABlock's ``x = x + residual``.

        Call on rank 0 only, on logging steps; runs in train mode (p_dropout=0, so identical to
        the activations seen during the training forward).
        """
        layers = model.base_model.layers

        def make_hook(prefix: str, i: int):
            def hook(_module, _inp, out):
                x = out[0] if isinstance(out, tuple) else out
                X = x.detach().reshape(-1, x.shape[-1])
                if X.shape[0] > max_positions:
                    stride = X.shape[0] // max_positions
                    X = X[::stride][:max_positions]
                fro, srank = _matrix_stats(X, self._cache, f"{prefix}:layers.{i}")
                self.writer.add_scalar(f"stable_rank/{prefix}/layers.{i}", srank, step)
                self.writer.add_scalar(f"norm/{prefix}/layers.{i}", fro, step)
            return hook

        handles = []
        for i, blk in enumerate(layers):
            handles.append(blk.register_forward_hook(make_hook("activation", i)))
            handles.append(blk.attn.register_forward_hook(make_hook("activation_attn", i)))
            handles.append(blk.ff_sub_layer.register_forward_hook(make_hook("activation_mlp", i)))
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(input_ids, is_causal_mask=True)
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def log_param_and_update(self, optims, step: int):
        """Call AFTER optimizer.step() (with log_updates enabled that step)."""
        for name, p in self.tracked.items():
            self._log("param", name, p, step)
            upd = get_last_update(optims, p)
            if upd is not None:
                self._log("update", name, upd, step)
