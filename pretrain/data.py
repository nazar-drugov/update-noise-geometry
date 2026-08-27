"""Data providers for the `fantastic` (paper-conditions) runs.

Yields CPU LongTensors of shape (micro_batch, seq_len + 1); the trainer splits each into
inputs[:, :-1] and targets[:, 1:].

The central property here, and the reason this file differs from replication/data.py:

    **The stream is a pure function of (seed, position).**

`ResumableMemmapData` can rebuild its exact shuffle and scroll to the exact micro-batch it was
serving when a checkpoint was written, in O(1) -- no replaying, no "advance the seed so we don't
see the same samples" fudge. A resumed run therefore consumes precisely the tokens an
uninterrupted run would have consumed, in the same order.

How the position maps to data
-----------------------------
The flat token stream is cut into `n_blocks` blocks of `seq_len` tokens (each batch element reads
`seq_len + 1` tokens, overlapping the next block's first token to form the shifted target).

  epoch e            -> permutation  P_e = default_rng(seed + e).permutation(n_blocks)
  this rank's slice  -> P_e[rank :: world]                         (`per_rank` blocks)
  batches per epoch  -> per_rank // micro_batch                    (tail remainder dropped)
  micro-batch j of e -> blocks  P_e[rank::world][j*mb : (j+1)*mb]

`position` counts micro-batches this rank has yielded, cumulative across epochs. So

  epoch  = position // batches_per_epoch
  offset = position %  batches_per_epoch

and we jump straight to `offset` without touching the preceding data. The epoch tail
(`per_rank % micro_batch` blocks) is dropped so `batches_per_epoch` is exact and the mapping is
total -- otherwise position arithmetic would drift at every epoch boundary.

Every rank derives its slice from the *same* permutation, so the union of ranks at a given step is
a partition of the shuffled data with no overlap and no gaps.

`state_dict()` also carries a fingerprint of the things that would silently change the shuffle
(token count, seq_len, micro_batch, world_size). `load_state_dict()` refuses to load across a
mismatch rather than resuming onto a different data order.
"""
from __future__ import annotations

import os
import numpy as np
import torch

TOKENIZER_ID = os.environ.get("TOKENIZER_ID", "NousResearch/Meta-Llama-3-8B")  # 128256 vocab


def get_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZER_ID)


class DataStateMismatch(RuntimeError):
    """Raised when a checkpoint's dataloader state cannot describe the current stream."""


# --------------------------------------------------------------------------------------- #
class SyntheticData:
    """Random tokens (smoke test, no I/O). Resumable in the same (seed, position) sense."""

    def __init__(self, vocab_size, micro_batch, seq_len, seed=0, position=0):
        self.vocab_size, self.mb, self.t = vocab_size, micro_batch, seq_len
        self.seed, self.position = seed, position

    def __iter__(self):
        while True:
            g = torch.Generator().manual_seed(self.seed + self.position)
            batch = torch.randint(0, self.vocab_size, (self.mb, self.t + 1), generator=g)
            self.position += 1   # see ResumableMemmapData.__iter__: advance before yielding
            yield batch

    def state_dict(self):
        return {"seed": self.seed, "position": self.position, "fingerprint": ["synthetic", self.mb, self.t]}

    def load_state_dict(self, sd):
        if list(sd["fingerprint"]) != ["synthetic", self.mb, self.t]:
            raise DataStateMismatch(f"synthetic fingerprint changed: {sd['fingerprint']}")
        self.seed, self.position = sd["seed"], sd["position"]


# --------------------------------------------------------------------------------------- #
class ResumableMemmapData:
    """Flat uint32 token stream -> shuffled, rank-sharded (seq_len+1) blocks. Loops forever.

    Exactly resumable: the served stream depends only on (seed, position).
    """

    def __init__(self, bin_path, micro_batch, seq_len, rank=0, world_size=1, seed=0, position=0):
        self.path = bin_path
        self.tokens = np.memmap(bin_path, dtype=np.uint32, mode="r")
        self.mb, self.t = micro_batch, seq_len
        self.rank, self.world = rank, world_size
        self.seed = int(seed)
        self.position = int(position)          # micro-batches this rank has yielded
        self.block = seq_len + 1
        # every block is full: n_blocks*t + 1 <= len(tokens), so no short-chunk skipping and the
        # position <-> data mapping stays exact.
        self.n_blocks = (len(self.tokens) - 1) // self.t
        self.per_rank = len(range(self.rank, self.n_blocks, self.world))
        self.batches_per_epoch = self.per_rank // self.mb
        if self.batches_per_epoch == 0:
            raise ValueError(f"{bin_path}: too few blocks ({self.n_blocks}) for "
                             f"micro_batch={self.mb} x world={self.world}")

    # -- shuffle is a pure function of (seed, epoch) -------------------------------------
    def _rank_order(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed + epoch)
        return rng.permutation(self.n_blocks)[self.rank::self.world]

    def _fingerprint(self):
        return [os.path.basename(self.path), int(len(self.tokens)), self.t, self.mb, self.world]

    def _make_batch(self, blocks) -> torch.Tensor:
        out = np.empty((len(blocks), self.block), dtype=np.int64)
        for i, b in enumerate(blocks):
            s = int(b) * self.t
            out[i] = np.asarray(self.tokens[s:s + self.block], dtype=np.int64)
        return torch.from_numpy(out)

    def __iter__(self):
        while True:
            epoch = self.position // self.batches_per_epoch
            offset = self.position % self.batches_per_epoch
            order = self._rank_order(epoch)
            for j in range(offset, self.batches_per_epoch):
                batch = self._make_batch(order[j * self.mb:(j + 1) * self.mb])
                # advance BEFORE yielding: `position` must mean "batches already handed out", so a
                # state_dict() taken while the consumer holds batch j records j+1. Incrementing
                # after the yield lags by one and makes every resume replay a micro-batch.
                self.position += 1
                yield batch
            # next loop iteration recomputes epoch from the advanced position

    # -- checkpointing --------------------------------------------------------------------
    def state_dict(self):
        return {"seed": self.seed, "position": self.position, "fingerprint": self._fingerprint()}

    def load_state_dict(self, sd):
        want, got = self._fingerprint(), list(sd["fingerprint"])
        if want != got:
            raise DataStateMismatch(
                f"dataloader state does not match this stream.\n  checkpoint: {got}\n  current:    {want}\n"
                "(bin file / token count / seq_len / micro_batch / world_size all change the shuffle; "
                "resume with the same values, or start fresh)")
        self.seed, self.position = int(sd["seed"]), int(sd["position"])

    # -- introspection --------------------------------------------------------------------
    def tokens_consumed(self) -> int:
        return self.position * self.mb * self.t

    def epoch(self) -> float:
        return self.position / self.batches_per_epoch


# --------------------------------------------------------------------------------------- #
def make_data(source, *, vocab_size, micro_batch, seq_len, rank, world_size,
              train_bin=None, val_bin=None, split="train", seed=0, position=0):
    if source == "synthetic":
        return SyntheticData(vocab_size, micro_batch, seq_len, seed=seed + rank, position=position)
    if source == "memmap":
        path = train_bin if split == "train" else val_bin
        if not path:
            raise ValueError(f"--{split}-bin is required for --data memmap")
        return ResumableMemmapData(path, micro_batch, seq_len, rank, world_size,
                                   seed=seed, position=position)
    raise ValueError(f"unknown data source '{source}' (fantastic/ uses pretokenized bins only)")
