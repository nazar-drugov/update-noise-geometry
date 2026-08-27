"""Tokenize allenai/tulu-3-sft-mixture into packed 4k SFT sequences for Llama-2-7B.

Llama-2 cannot reuse the Qwen corpus, for three independent reasons:
  * `max_position_embeddings` is **4096**, not 8192, so the 8k packed corpus does not fit;
  * the vocab is a 32k SentencePiece, unrelated to Qwen's 151936 (and to the Llama-3 128k vocab used
    by the existing `tulu_sft_4k` corpora, which are therefore also unusable);
  * there is no chat template, and ChatML's markers are not special tokens -- `<|im_start|>`
    tokenizes to 7 ordinary tokens.

So the format here is **AI2's own tulu format**, which is what open-instruct used to fine-tune tulu on
Llama-family models and needs no vocab surgery (the role markers are ordinary text):

    <s><|system|>\n{content}\n<|user|>\n{content}\n<|assistant|>\n{content}</s>\n

ASSISTANT-ONLY loss: the assistant content and its `</s>` are supervised; role markers, system and
user turns, and padding are masked with -100. Contents are `.strip()`ed, as in open-instruct.

Greedy first-fit packing into fixed --seq sequences; a conversation is never split (if it does not
fit, the sequence is padded and flushed). Per-conversation docids are written so train_sft7b.py's
--pack-mask 1 can reset position ids and block-diagonalise attention.

Run via bsub (unlimited fsize; see fsize-ulimit-bsub in memory).

    python tokenize_tulu_llama2.py --out-dir $MUON_DATA/tulu_sft_4k_llama2 --seq 4096
    python tokenize_tulu_llama2.py --out-dir /tmp/smoke --max-convs 500      # smoke
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

TOKENIZER_ID = os.environ.get("TOKENIZER_ID", "meta-llama/Llama-2-7b-hf")
IGN = -100
ROLES = ("system", "user", "assistant")


def build_markers(tok):
    """Role marker ids for `<|role|>\\n`, tokenized once (they are ordinary text in this vocab)."""
    return {r: tok(f"<|{r}|>\n", add_special_tokens=False)["input_ids"] for r in ROLES}


def conv_to_seq(messages, tok, mk, maxlen, bos, eos, nl):
    """One conversation -> (token ids, label ids). Loss on assistant content + its </s> only."""
    toks, labs = [bos], [IGN]
    for m in messages:
        role = m.get("role", "user")
        role = role if role in mk else "user"
        content = (m.get("content") or "").strip()
        h = mk[role]
        toks += h
        labs += [IGN] * len(h)
        c = tok(content, add_special_tokens=False)["input_ids"]
        if role == "assistant":
            toks += c + [eos] + nl
            labs += c + [eos] + [IGN] * len(nl)   # supervise the response and its terminator
        else:
            toks += c + nl
            labs += [IGN] * (len(c) + len(nl))
    return toks[:maxlen], labs[:maxlen]


class PackWriter:
    """Greedy first-fit packer that streams fixed-length sequences to disk."""

    def __init__(self, out_dir, split, seq, pad):
        self.seq, self.pad = seq, pad
        self.ft = open(os.path.join(out_dir, f"{split}_tokens.bin"), "wb")
        self.fl = open(os.path.join(out_dir, f"{split}_labels.bin"), "wb")
        self.fd = open(os.path.join(out_dir, f"{split}_docids.bin"), "wb")
        self.tok_buf, self.lab_buf, self.doc_buf = [], [], []
        self.docid = 0
        self.n_seq = 0
        self.n_loss = 0

    def _flush(self):
        if not self.tok_buf:
            return
        p = self.seq - len(self.tok_buf)
        if p:
            self.tok_buf += [self.pad] * p
            self.lab_buf += [IGN] * p
            self.doc_buf += [self.docid] * p
        np.asarray(self.tok_buf, dtype=np.uint32).tofile(self.ft)
        np.asarray(self.lab_buf, dtype=np.int32).tofile(self.fl)
        np.asarray(self.doc_buf, dtype=np.uint16).tofile(self.fd)
        self.n_seq += 1
        self.tok_buf, self.lab_buf, self.doc_buf, self.docid = [], [], [], 0

    def add(self, toks, labs):
        if len(toks) > self.seq:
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
    ap.add_argument("--seq", type=int, default=4096)     # Llama-2's max_position_embeddings
    ap.add_argument("--val-convs", type=int, default=2000)
    ap.add_argument("--val-seed", type=int, default=1234)
    ap.add_argument("--sources", default="", help="comma-separated tulu-3 sources; default all")
    ap.add_argument("--max-convs", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50000)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from transformers import AutoTokenizer
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    bos, eos = tok.bos_token_id, tok.eos_token_id
    assert bos is not None and eos is not None, (bos, eos)
    mk = build_markers(tok)
    nl = tok("\n", add_special_tokens=False)["input_ids"]
    print(f"tokenizer={TOKENIZER_ID} vocab={tok.vocab_size} bos={bos} eos={eos}", flush=True)
    for r in ROLES:
        print(f"  marker <|{r}|>\\n -> {mk[r]}", flush=True)

    ds = load_dataset("allenai/tulu-3-sft-mixture", split="train", token=os.environ.get("HF_TOKEN"))
    if args.sources:
        keep = {s.strip() for s in args.sources.split(",") if s.strip()}
        import collections as _c
        rows, counts = [], _c.Counter()
        for i, s in enumerate(ds["source"]):        # one sequential pass; random access is slow
            if s in keep:
                rows.append(i)
                counts[s] += 1
        assert not (keep - set(counts)), f"--sources not present: {sorted(keep - set(counts))}"
        print(f"source filter -> {len(rows):,} of {len(ds):,}", flush=True)
    else:
        rows = list(range(len(ds)))
    if args.max_convs:
        rows = rows[: args.max_convs]
    n = len(rows)

    import random as _r
    val_pos = frozenset(_r.Random(args.val_seed).sample(range(n), min(args.val_convs, n)))
    print(f"conversations: {n:,} (val = {len(val_pos):,} uniform random, seed {args.val_seed})",
          flush=True)

    val = PackWriter(args.out_dir, "val", args.seq, eos)
    train = PackWriter(args.out_dir, "train", args.seq, eos)
    n_trunc = 0
    for pos, i in enumerate(rows):
        toks, labs = conv_to_seq(ds[i]["messages"], tok, mk, args.seq, bos, eos, nl)
        if not any(x != IGN for x in labs):
            continue
        if len(toks) == args.seq:
            n_trunc += 1
        (val if pos in val_pos else train).add(toks, labs)
        if (pos + 1) % args.log_every == 0:
            print(f"  {pos+1:,}/{n:,}  train_seq={train.n_seq:,}", flush=True)
    val.close()
    train.close()

    meta = {"seq_len": args.seq, "tokenizer": TOKENIZER_ID, "template": "tulu (<|role|> markers)",
            "train_sequences": train.n_seq, "val_sequences": val.n_seq,
            "train_tokens": train.n_seq * args.seq, "val_tokens": val.n_seq * args.seq,
            "train_loss_tokens": train.n_loss, "val_loss_tokens": val.n_loss,
            "conversations_used": n, "val_convs": len(val_pos),
            "sources": args.sources or "all", "conversations_truncated": n_trunc,
            "val_split": "uniform", "val_seed": args.val_seed,
            "specials": {"bos": bos, "eos": eos, "pad": eos, "ignore_index": IGN}}
    json.dump(meta, open(os.path.join(args.out_dir, "meta.json"), "w"), indent=1)
    print(f"\ntrain: {train.n_seq:,} seq ({train.n_seq*args.seq:,} tok, "
          f"{100*train.n_loss/max(1,train.n_seq*args.seq):.1f}% supervised)", flush=True)
    print(f"truncated (>= {args.seq} tok): {n_trunc:,}", flush=True)


if __name__ == "__main__":
    main()
