"""Tokenize allenai/tulu-3-sft-mixture into packed 4k SFT sequences for train_sft.py.

  * Llama-3 chat template (the base tokenizer has none, so we build it from the special tokens that
    ARE in the vocab: begin_of_text 128000, start_header_id 128006, end_header_id 128007, eot_id 128009).
  * ASSISTANT-ONLY loss mask: loss on each assistant turn's content + its <|eot_id|>; everything else
    (system/user turns, all header scaffolding, padding) is masked with label = -100.
  * Greedy first-fit packing into fixed --seq (4096) sequences. A conversation is never split across a
    sequence: if it doesn't fit, the current sequence is padded and flushed. Each token carries a
    per-conversation document id (reset to 0 at every sequence start), so the trainer can reset
    position ids and build a block-diagonal attention mask (no cross-conversation attention).
  * Held-out val split: the first --val-convs conversations.

Outputs, per split, into --out-dir:  {split}_tokens.bin (uint32), {split}_labels.bin (int32,
-100 masked), {split}_docids.bin (uint16), and meta.json. Run via bsub (unlimited fsize + compute-node
internet; see fsize-ulimit-bsub in memory).

    python tokenize_tulu.py --out-dir $MUON_DATA/tulu_sft_4k --seq 4096 --val-convs 2000
    python tokenize_tulu.py --out-dir /tmp/smoke --max-convs 500        # smoke
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

TOKENIZER_ID = os.environ.get("TOKENIZER_ID", "NousResearch/Meta-Llama-3-8B")
BOS, EOS, SH, EH, EOT = 128000, 128001, 128006, 128007, 128009
IGN = -100
PAD = EOS  # padding token id; always masked (label -100) and isolated by docid, so value is cosmetic


def build_headers(tok):
    """Per-role header ids: <|start_header_id|> role <|end_header_id|> \n\n  (constant per role)."""
    nn = tok("\n\n", add_special_tokens=False)["input_ids"]
    return {role: [SH] + tok(role, add_special_tokens=False)["input_ids"] + [EH] + nn
            for role in ("system", "user", "assistant")}


def conv_to_seq(messages, tok, hdr, maxlen):
    """One conversation -> (token ids, label ids). Loss only on assistant content + its eot."""
    toks, labs = [BOS], [IGN]
    for m in messages:
        role = m.get("role", "user")
        role = role if role in hdr else "user"
        content = m.get("content") or ""
        h = hdr[role]
        toks += h
        labs += [IGN] * len(h)
        c = tok(content, add_special_tokens=False)["input_ids"]
        toks += c + [EOT]
        if role == "assistant":
            labs += c + [EOT]                     # supervise the response and its terminator
        else:
            labs += [IGN] * (len(c) + 1)
    return toks[:maxlen], labs[:maxlen]


class PackWriter:
    """Greedy first-fit packer that streams fixed-length sequences to disk (never holds the corpus)."""

    def __init__(self, out_dir, split, seq):
        self.seq = seq
        self.ft = open(os.path.join(out_dir, f"{split}_tokens.bin"), "wb")
        self.fl = open(os.path.join(out_dir, f"{split}_labels.bin"), "wb")
        self.fd = open(os.path.join(out_dir, f"{split}_docids.bin"), "wb")
        self.tok_buf, self.lab_buf, self.doc_buf = [], [], []
        self.docid = 0
        self.n_seq = 0
        self.n_loss = 0            # supervised (non-masked) tokens written

    def _flush(self):
        if not self.tok_buf:
            return
        pad = self.seq - len(self.tok_buf)
        if pad:
            self.tok_buf += [PAD] * pad
            self.lab_buf += [IGN] * pad
            self.doc_buf += [self.docid] * pad        # padding = its own isolated doc
        np.asarray(self.tok_buf, dtype=np.uint32).tofile(self.ft)
        np.asarray(self.lab_buf, dtype=np.int32).tofile(self.fl)
        np.asarray(self.doc_buf, dtype=np.uint16).tofile(self.fd)
        self.n_seq += 1
        self.tok_buf, self.lab_buf, self.doc_buf, self.docid = [], [], [], 0

    def add(self, toks, labs):
        if len(toks) > self.seq:                       # shouldn't happen (conv_to_seq truncates)
            toks, labs = toks[:self.seq], labs[:self.seq]
        if len(self.tok_buf) + len(toks) > self.seq:
            self._flush()
        self.tok_buf += toks
        self.lab_buf += labs
        self.doc_buf += [self.docid] * len(toks)
        self.docid += 1
        self.n_loss += sum(1 for x in labs if x != IGN)

    def close(self):
        self._flush()
        for f in (self.ft, self.fl, self.fd):
            f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--val-convs", type=int, default=2000)
    ap.add_argument("--val-uniform", action="store_true",
                    help="hold out val as a UNIFORM RANDOM sample of conversations (seed --val-seed) "
                         "instead of the first --val-convs. tulu-3 is stored source-ordered, so the "
                         "first N are ~1 source (OASST); uniform gives a representative task mix.")
    ap.add_argument("--val-seed", type=int, default=1234)
    ap.add_argument("--max-convs", type=int, default=0, help="0 = all (smoke: e.g. 500)")
    ap.add_argument("--log-every", type=int, default=50000)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from transformers import AutoTokenizer
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    hdr = build_headers(tok)
    print(f"headers: " + " | ".join(f"{r}={hdr[r]}" for r in hdr), flush=True)

    ds = load_dataset("allenai/tulu-3-sft-mixture", split="train",
                      token=os.environ.get("HF_TOKEN"))
    n = len(ds) if args.max_convs == 0 else min(args.max_convs, len(ds))
    if args.val_uniform:
        import random as _r
        val_idx = frozenset(_r.Random(args.val_seed).sample(range(n), args.val_convs))
        print(f"conversations: {n:,} (val = {args.val_convs:,} UNIFORM random, seed {args.val_seed}; "
              f"train = rest). Train stays in dataset order; only the held-out set differs.", flush=True)
    else:
        val_idx = frozenset(range(args.val_convs))
        print(f"conversations: {n:,} (val = first {args.val_convs:,}, train = rest)", flush=True)

    val = PackWriter(args.out_dir, "val", args.seq)
    train = PackWriter(args.out_dir, "train", args.seq)
    for i in range(n):
        ex = ds[i]
        toks, labs = conv_to_seq(ex["messages"], tok, hdr, args.seq)
        if not any(x != IGN for x in labs):            # no assistant tokens -> nothing to learn
            continue
        (val if i in val_idx else train).add(toks, labs)
        if (i + 1) % args.log_every == 0:
            print(f"  {i+1:,}/{n:,}  train_seq={train.n_seq:,} val_seq={val.n_seq:,}", flush=True)
    val.close()
    train.close()

    meta = {"seq_len": args.seq, "tokenizer": TOKENIZER_ID,
            "train_sequences": train.n_seq, "val_sequences": val.n_seq,
            "train_tokens": train.n_seq * args.seq, "val_tokens": val.n_seq * args.seq,
            "train_loss_tokens": train.n_loss, "val_loss_tokens": val.n_loss,
            "conversations_used": n, "val_convs": args.val_convs,
            "val_split": ("uniform" if args.val_uniform else "first_n"), "val_seed": args.val_seed,
            "specials": {"bos": BOS, "eos": EOS, "start_header": SH, "end_header": EH, "eot": EOT,
                         "ignore_index": IGN}}
    json.dump(meta, open(os.path.join(args.out_dir, "meta.json"), "w"), indent=1)
    print(f"\ntrain: {train.n_seq:,} seq ({train.n_seq*args.seq:,} tok, "
          f"{100*train.n_loss/max(1,train.n_seq*args.seq):.1f}% supervised)", flush=True)
    print(f"val:   {val.n_seq:,} seq ({val.n_seq*args.seq:,} tok)", flush=True)
    print(f"wrote {args.out_dir}/{{train,val}}_{{tokens,labels,docids}}.bin + meta.json", flush=True)


if __name__ == "__main__":
    main()
