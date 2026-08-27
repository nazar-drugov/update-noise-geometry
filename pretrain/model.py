"""FMS LLaMA models matching "Fantastic Pretraining Optimizers" (arXiv:2509.02046)

The models in this file are built on IBM foundation-model-stack. We use ``fused_weights=False``
so attention and MLP projections are separate matrices, which is what lets us track stable-rank
/ norm per individual matrix parameter.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from fms.models.llama import LLaMA, LLaMAConfig

# The 7 matrix parameters per transformer layer that Muon orthogonalizes and that we
# track for rank/norm diagnostics.
LAYER_MATRIX_SUFFIXES = (
    "attn.in_proj.query.weight",
    "attn.in_proj.key.weight",
    "attn.in_proj.value.weight",
    "attn.dense.weight",
    "ff_sub_layer.w1.weight",
    "ff_sub_layer.wg.weight",
    "ff_sub_layer.w2.weight",
)


# The paper's Llama-1.2B (arXiv:2509.02046 Table 2): seq 4096, hidden 1536, inter 6144,
# 32 layers, 24 heads. NO GQA, so kvheads == nheads.
# Instantiated: 1,602,061,824 total / 1,208,059,392 non-embedding. The paper's "1.2B" label is
# the non-embedding count, and the Chinchilla token budget is 20x that.
LLAMA_1P2B = dict(
    src_vocab_size=128256,      # Llama-3 tokenizer vocab
    emb_dim=1536,
    nheads=24,
    kvheads=24,                 # == nheads => full MHA, no GQA
    nlayers=32,
    hidden_grow_factor=4.0,     # -> intermediate 6144
    multiple_of=256,
    activation_fn="swish",      # SwiGLU
    max_expected_seq_len=4096,
    rope_theta=500000.0,
    tie_heads=False,
    fused_weights=False,        # unfused: separate q/k/v and w1/wg/w2 matrices (Muon sees each)
)

# The paper's Llama-520M (Table 2): seq 4096, hidden 1024, inter 4096, 32 layers, 16 heads, no GQA.
# Instantiated: 799,605,760 total / 536,937,472 non-embedding (the paper's "520M" label).
LLAMA_520M = dict(LLAMA_1P2B, emb_dim=1024, nheads=16, kvheads=16)   # inter 4096 via grow=4.0

ARCHS = {"llama_1p2b": LLAMA_1P2B, "llama_520m": LLAMA_520M}


def build_model(overrides: dict | None = None, arch: str = "llama_1p2b") -> LLaMA:
    """Instantiate the FMS LLaMA model. ``arch`` picks the base config (default: the paper's
    1.2B); ``overrides`` lets the smoke test shrink it."""
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}; choose from {sorted(ARCHS)}")
    cfg_kwargs = dict(ARCHS[arch])
    if overrides:
        cfg_kwargs.update(overrides)
    config = LLaMAConfig(**cfg_kwargs)
    model = LLaMA(config)
    # FMS leaves weights uninitialized (garbage that can be huge/non-finite); initialize them.
    model.reset_parameters()
    return model


def non_embedding_params(model: nn.Module) -> int:
    """Parameter count excluding token embedding + LM head -- the paper's model-size label,
    and the basis for the Chinchilla token budget (20 x this)."""
    eh = {id(p) for p in embedding_head_params(model).values()}
    return sum(p.numel() for p in model.parameters() if id(p) not in eh)


class FreqScaledEmbedding(nn.Embedding):
    """nn.Embedding whose output rows are scaled by a fixed per-token weight: E_eff[t] = scale[t]*E[t].

    ``scale`` is a non-persistent buffer (kept out of the checkpoint; recomputed from the .npy each
    launch), so resume / state-dict load is unaffected. ``weight`` stays the learnable Parameter with
    its standard init. See EMBED_FREQ_REWEIGHT.md.
    """

    def __init__(self, num_embeddings, embedding_dim, scale, **kw):
        super().__init__(num_embeddings, embedding_dim, **kw)
        self.register_buffer("scale", scale.view(-1, 1), persistent=False)  # [vocab, 1]

    def forward(self, input):
        return super().forward(input) * self.scale[input]   # [..., 1] broadcasts over emb_dim


def attach_embed_reweight(model: nn.Module, weight_path: str, device) -> nn.Module:
    """Replace the input embedding with a FreqScaledEmbedding using 1/sqrt(freq) row scales from a
    [vocab] .npy. Keeps the SAME learnable weight Parameter (and its init) and lookup semantics."""
    import numpy as np

    w = torch.from_numpy(np.load(weight_path)).float()
    old = model.base_model.embedding
    assert isinstance(old, nn.Embedding), f"expected nn.Embedding, got {type(old)}"
    assert w.numel() == old.num_embeddings, f"weight len {w.numel()} != vocab {old.num_embeddings}"
    new = FreqScaledEmbedding(old.num_embeddings, old.embedding_dim, w)
    new.weight = old.weight                      # keep the same learnable Parameter + init
    new.padding_idx = old.padding_idx            # preserve exact lookup semantics
    new.max_norm = old.max_norm
    new.norm_type = old.norm_type
    new.scale_grad_by_freq = old.scale_grad_by_freq
    new.sparse = old.sparse
    model.base_model.embedding = new.to(device)
    return model


def is_tracked_matrix(name: str, param: torch.Tensor) -> bool:
    """A 2-D weight inside a transformer layer (the matrices Muon preconditions)."""
    return (
        param.ndim == 2
        and ".layers." in name
        and any(name.endswith(suf) for suf in LAYER_MATRIX_SUFFIXES)
    )


def tracked_matrix_params(model: nn.Module) -> dict[str, torch.nn.Parameter]:
    """name -> param for every tracked layer matrix, in model order."""
    return {
        name: p
        for name, p in model.named_parameters()
        if is_tracked_matrix(name, p)
    }


def embedding_head_params(model: nn.Module) -> dict[str, torch.nn.Parameter]:
    """name -> param for the (un)embedding matrices, handling weight tying.

    base_model.embedding.weight is the token embedding; head.weight is the unembedding /
    LM-head (vocab x emb_dim). With tie_heads=True they are the same tensor, so we log it once.
    These are large (vocab=128256 rows) but stable rank only needs Frobenius + top singular
    value (power iteration), so the full matrix is cheap — no downsampling required.
    """
    named = dict(model.named_parameters())
    emb = named.get("base_model.embedding.weight")
    head = named.get("head.weight")
    out: dict[str, torch.nn.Parameter] = {}
    if emb is not None:
        out["base_model.embedding.weight"] = emb
    if head is not None and not (emb is not None and head.data_ptr() == emb.data_ptr()):
        out["head.weight"] = head  # untied unembedding (skipped if tied to embedding)
    return out


def short_name(name: str) -> str:
    """Compact tag for TensorBoard, e.g. layers.0.attn.dense.weight."""
    return name.replace("base_model.", "")
