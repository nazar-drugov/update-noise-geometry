"""Tokenize allenai/tulu-3-sft-mixture into packed 8k SFT sequences for the Qwen2.5-7B run
(Moonlight arXiv:2502.16982 sec 3.5.2 / Table 7).

Same packer as sft/tokenize_tulu.py, but Qwen2.5's **ChatML** template and an 8192 sequence length
("The dataset was packed with an 8k sequence length" -- Moonlight sec 3.5.2).

  * ChatML, exactly as Qwen2.5's own chat template renders it:
        <|im_start|>{role}\n{content}<|im_end|>\n
    No BOS (Qwen has none). Specials come from the *base* Qwen2.5-7B vocab:
    <|endoftext|>=151643, <|im_start|>=151644, <|im_end|>=151645.
  * ASSISTANT-ONLY loss mask: loss on each assistant turn's content + its <|im_end|>; the role
    header, the user/system turns and the trailing "\n" separator are masked with -100.
  * Greedy first-fit packing into fixed 8192-token sequences; a conversation is never split (if it
    does not fit, the current sequence is padded and flushed). Per-conversation docids are recorded
    here and consumed by train_sft7b.py's --pack-mask 1, which every reported run uses: position ids
    reset per conversation and attention is document-masked, so conversations do not attend across
    their boundaries. With --pack-mask 0 (the original default) attention runs flat across the whole
    packed sequence. The loss never leaks either way (non-assistant tokens are -100); only attention
    does. See ../sft/PACKING.md.
  * Held-out val split for the SFT loss curve (uniform random conversations by default -- tulu-3 is
    stored source-ordered, so "first N" would be ~1 source).

Outputs per split into --out-dir: {split}_tokens.bin (uint32), {split}_labels.bin (int32),
{split}_docids.bin (uint16), meta.json.  Run via bsub (unlimited fsize + compute-node internet).

    python tokenize_tulu_qwen.py --out-dir $MUON_DATA/tulu_sft_8k_qwen --seq 8192
    python tokenize_tulu_qwen.py --out-dir /tmp/smoke --max-convs 500        # smoke
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

TOKENIZER_ID = os.environ.get("TOKENIZER_ID", "Qwen/Qwen2.5-7B")
EOD, IM_START, IM_END = 151643, 151644, 151645   # <|endoftext|>, <|im_start|>, <|im_end|>
IGN = -100
PAD = EOD  # always masked (label -100) and isolated by docid, so the value is cosmetic


def build_headers(tok):
    """Per-role ChatML header ids: <|im_start|>{role}\n  (constant per role)."""
    return {role: [IM_START] + tok(role + "\n", add_special_tokens=False)["input_ids"]
            for role in ("system", "user", "assistant")}


DEFAULT_SYSTEM = "You are a helpful assistant."   # what Qwen2.5's own template injects


def conv_to_seq(messages, tok, hdr, maxlen, nl, default_system=DEFAULT_SYSTEM):
    """One conversation -> (token ids, label ids). Loss only on assistant content + its <|im_end|>.

    Renders  <|im_start|>{role}\n{content}<|im_end|>\n  per turn, i.e. byte-identical to Qwen2.5's
    chat template -- including the default system turn that template injects when the conversation
    has none (verified against tokenizer.apply_chat_template; see test_template_qwen.py). `nl` is the
    id list for the "\n" turn separator.
    """
    toks, labs = [], []
    if default_system and not (messages and messages[0].get("role") == "system"):
        messages = [{"role": "system", "content": default_system}] + list(messages)
    for m in messages:
        role = m.get("role", "user")
        role = role if role in hdr else "user"
        content = m.get("content") or ""
        h = hdr[role]
        toks += h
        labs += [IGN] * len(h)
        c = tok(content, add_special_tokens=False)["input_ids"]
        toks += c + [IM_END] + nl
        if role == "assistant":
            labs += c + [IM_END] + [IGN] * len(nl)     # supervise the response and its terminator
        else:
            labs += [IGN] * (len(c) + 1 + len(nl))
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
    ap.add_argument("--seq", type=int, default=8192)
    ap.add_argument("--val-convs", type=int, default=2000)
    ap.add_argument("--val-seed", type=int, default=1234)
    ap.add_argument("--val-first-n", action="store_true",
                    help="hold out the FIRST n conversations instead of a uniform random sample "
                         "(tulu-3 is source-ordered, so first-n is ~1 source -- not representative)")
    ap.add_argument("--no-default-system", action="store_true",
                    help="do NOT inject Qwen's default system turn when a conversation has none "
                         "(default: inject, so training text matches apply_chat_template exactly)")
    ap.add_argument("--sources", default="",
                    help="comma-separated tulu-3 `source` values to keep (exact match); default all. "
                         "Builds a single-domain corpus, e.g. the 5 math sources. Unknown names are "
                         "a hard error rather than a silently empty filter.")
    ap.add_argument("--max-convs", type=int, default=0, help="0 = all (smoke: e.g. 500)")
    ap.add_argument("--log-every", type=int, default=50000)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from transformers import AutoTokenizer
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    nl = tok("\n", add_special_tokens=False)["input_ids"]
    hdr = build_headers(tok)
    print("headers: " + " | ".join(f"{r}={hdr[r]}" for r in hdr) + f" | nl={nl}", flush=True)
    # fail loudly if the vocab does not have the ChatML specials where we think it does
    assert tok.convert_ids_to_tokens(IM_START) == "<|im_start|>", tok.convert_ids_to_tokens(IM_START)
    assert tok.convert_ids_to_tokens(IM_END) == "<|im_end|>", tok.convert_ids_to_tokens(IM_END)

    ds = load_dataset("allenai/tulu-3-sft-mixture", split="train", token=os.environ.get("HF_TOKEN"))

    # `rows` is the list of dataset indices to use. Without --sources that is everything; with it,
    # only the named sources. Everything downstream (val sampling, the pack loop) walks `rows`, so a
    # filtered corpus holds out its validation set from the SAME subset it trains on.
    if args.sources:
        keep = {s.strip() for s in args.sources.split(",") if s.strip()}
        # ONE sequential pass. ds[col] is a lazy Column in datasets>=4 whose *random* access costs
        # ~1.4 ms; a per-source recount via src[i] would be 5x334k such accesses (~40 min), far more
        # than the entire packing job. Iterating the column is cheap, so count while filtering.
        import collections as _c
        rows, counts = [], _c.Counter()
        for i, s in enumerate(ds["source"]):
            if s in keep:
                rows.append(i)
                counts[s] += 1
        assert not (keep - set(counts)), \
            f"--sources names not present in the dataset: {sorted(keep - set(counts))}"
        print(f"source filter: {len(keep)} sources -> {len(rows):,} of {len(ds):,} conversations",
              flush=True)
        for s, c in sorted(counts.items()):
            print(f"    {c:>7,}  {s}", flush=True)
    else:
        rows = list(range(len(ds)))
    if args.max_convs:
        rows = rows[: args.max_convs]
    n = len(rows)

    if args.val_first_n:
        val_pos = frozenset(range(args.val_convs))
        print(f"conversations: {n:,} (val = first {args.val_convs:,})", flush=True)
    else:
        import random as _r
        val_pos = frozenset(_r.Random(args.val_seed).sample(range(n), args.val_convs))
        print(f"conversations: {n:,} (val = {args.val_convs:,} uniform random, seed {args.val_seed})",
              flush=True)

    val = PackWriter(args.out_dir, "val", args.seq)
    train = PackWriter(args.out_dir, "train", args.seq)
    default_system = "" if args.no_default_system else DEFAULT_SYSTEM
    n_trunc = 0
    for pos, i in enumerate(rows):
        ex = ds[i]
        toks, labs = conv_to_seq(ex["messages"], tok, hdr, args.seq, nl, default_system)
        if not any(x != IGN for x in labs):            # no assistant tokens -> nothing to learn
            continue
        if len(toks) == args.seq:
            n_trunc += 1                               # hit the cap: conversation was truncated
        (val if pos in val_pos else train).add(toks, labs)
        if (pos + 1) % args.log_every == 0:
            print(f"  {pos+1:,}/{n:,}  train_seq={train.n_seq:,} val_seq={val.n_seq:,}", flush=True)
    val.close()
    train.close()

    meta = {"seq_len": args.seq, "tokenizer": TOKENIZER_ID, "template": "chatml",
            "train_sequences": train.n_seq, "val_sequences": val.n_seq,
            "train_tokens": train.n_seq * args.seq, "val_tokens": val.n_seq * args.seq,
            "train_loss_tokens": train.n_loss, "val_loss_tokens": val.n_loss,
            "conversations_used": n, "val_convs": args.val_convs, "sources": args.sources or "all",
            "conversations_truncated": n_trunc,
            "val_split": ("first_n" if args.val_first_n else "uniform"), "val_seed": args.val_seed,
            "specials": {"eod": EOD, "im_start": IM_START, "im_end": IM_END, "ignore_index": IGN}}
    json.dump(meta, open(os.path.join(args.out_dir, "meta.json"), "w"), indent=1)
    print(f"\ntrain: {train.n_seq:,} seq ({train.n_seq*args.seq:,} tok, "
          f"{100*train.n_loss/max(1,train.n_seq*args.seq):.1f}% supervised)", flush=True)
    print(f"val:   {val.n_seq:,} seq ({val.n_seq*args.seq:,} tok)", flush=True)
    print(f"truncated conversations (>= {args.seq} tok): {n_trunc:,}", flush=True)
    print(f"wrote {args.out_dir}/{{train,val}}_{{tokens,labels,docids}}.bin + meta.json", flush=True)


if __name__ == "__main__":
    main()
