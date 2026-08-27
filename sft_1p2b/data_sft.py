"""SFT dataloader over the packed 4k bins from tokenize_tulu.py.

Serves (tokens, labels, docids) micro-batches of shape (micro_batch, seq). Unlike the pretraining
loader this iterates a FIXED number of epochs (not an infinite shuffled stream), shuffles whole
packed sequences each epoch, and shards sequences across DDP ranks.

  tokens : uint32 input ids
  labels : int32, -100 on non-assistant / padding positions (the SFT loss mask)
  docids : uint16, per-conversation id within the sequence (for optional block-diagonal attention
           + position-id reset; see train_sft.py --pack-mask)
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch


class SFTData:
    def __init__(self, data_dir, split, micro_batch, rank=0, world_size=1, epochs=2, seed=0):
        meta = json.load(open(os.path.join(data_dir, "meta.json")))
        self.seq = meta["seq_len"]
        self.mb = micro_batch
        self.rank, self.world = rank, world_size
        self.epochs = epochs
        self.seed = seed
        n = meta[f"{split}_sequences"]
        shape = (n, self.seq)
        self.tok = np.memmap(f"{data_dir}/{split}_tokens.bin", dtype=np.uint32, mode="r").reshape(shape)
        self.lab = np.memmap(f"{data_dir}/{split}_labels.bin", dtype=np.int32, mode="r").reshape(shape)
        self.doc = np.memmap(f"{data_dir}/{split}_docids.bin", dtype=np.uint16, mode="r").reshape(shape)
        self.n = n
        # sequences this rank sees per epoch, dropping the tail so batches are full and step counts exact
        self.per_rank = len(range(self.rank, self.n, self.world))
        self.batches_per_epoch = self.per_rank // self.mb

    def steps(self, global_batch):
        """Total optimizer steps for `epochs`, given global batch size in SEQUENCES."""
        seq_per_step = global_batch
        return self.epochs * (self.n // seq_per_step)

    def _make(self, idx):
        t = torch.from_numpy(np.asarray(self.tok[idx], dtype=np.int64))
        l = torch.from_numpy(np.asarray(self.lab[idx], dtype=np.int64))
        d = torch.from_numpy(np.asarray(self.doc[idx], dtype=np.int64))
        return t, l, d

    def __iter__(self):
        for epoch in range(self.epochs):
            order = np.random.default_rng(self.seed + epoch).permutation(self.n)
            order = order[self.rank::self.world][: self.batches_per_epoch * self.mb]
            for b in range(self.batches_per_epoch):
                idx = np.sort(order[b * self.mb:(b + 1) * self.mb])   # sorted -> sequential memmap reads
                yield self._make(idx)
