"""Shared machinery for the SFT downstream eval harness (Moonlight Table 6 replication).

FMS-native: generation runs directly on the fine-tuned FMS checkpoint via
`fms.utils.generation.generate` (no HuggingFace export). See EVAL_PLAN.md.

Provides: DDP setup, checkpoint/tokenizer loading, the Llama-3 chat prompt builder (ending in the
empty assistant generation header that SFT data omits but inference requires), greedy generation, a
rank-shard helper, and a JSON result writer. Each benchmark script (eval_gsm8k/mmlu_cot/humaneval/mbpp)
builds prompts + an extractor/grader on top of this.
"""
from __future__ import annotations

import json
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "pretrain"))  # model.py / data.py
from model import build_model                       # noqa: E402
from data import get_tokenizer                       # noqa: E402
from fms.utils.generation import generate            # noqa: E402

# Llama-3 special tokens (must match tokenize_tulu.py exactly)
BOS, EOS, SH, EH, EOT = 128000, 128001, 128006, 128007, 128009
STOP_IDS = (EOT, EOS)                                # a generation ends at whichever comes first


def ddp_setup():
    """Return (rank, world, local, ddp). Mirrors sft/train_sft.py so eval shards like training."""
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group(backend="nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
        torch.cuda.set_device(local)
        return rank, world, local, True
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    return 0, 1, 0, False


def is_main(rank):
    return rank == 0


def load_model(ckpt_path, arch, device):
    """Load an SFT checkpoint's weights into a fresh FMS model. SFT ckpts store only ckpt['model']."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(None, arch=ck.get("arch", arch)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def build_headers(tok):
    """Per-role header ids: <|start_header_id|> role <|end_header_id|>\n\n (identical to tokenize_tulu)."""
    nn = tok("\n\n", add_special_tokens=False)["input_ids"]
    return {role: [SH] + tok(role, add_special_tokens=False)["input_ids"] + [EH] + nn
            for role in ("system", "user", "assistant")}


def format_chat(messages, tok, hdr):
    """messages = [{"role","content"}, ...] -> prompt token ids ready to generate from.

    Emits BOS, then each message's header+content+EOT, then the *empty assistant generation header*
    (SH assistant EH \n\n) with NO content and NO EOT -- the model continues from here. This trailing
    header is the one piece SFT training sequences never contain (they only emit headers for messages
    that exist), so we must add it for inference.
    """
    ids = [BOS]
    for m in messages:
        role = m["role"] if m["role"] in hdr else "user"
        ids += hdr[role]
        ids += tok(m["content"], add_special_tokens=False)["input_ids"] + [EOT]
    ids += hdr["assistant"]                            # generation prompt: header only, model fills in
    return ids


@torch.no_grad()
def generate_text(model, tok, prompt_ids, device, max_new_tokens=512, max_seq_len=4096):
    """Greedy (temperature 0, 1 sample) continuation of prompt_ids; returns the decoded response text
    with special tokens stripped and truncated at the first stop token (EOT/EOS)."""
    pid = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    inp = pid.unsqueeze(0)
    ms = min(max_seq_len, pid.numel() + max_new_tokens)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Do NOT force is_causal_mask: during KV-cached decode a 1-token step would build a 1x1 causal
        # mask that blocks attention to the cache and collapses generation. FMS handles causal masking
        # for cached generation internally. (Documented in replication/eval_gsm8k.py.)
        out = generate(model, inp, max_seq_len=ms, max_new_tokens=max_new_tokens,
                       do_sample=False, use_cache=True, eos_token_id=EOT)
    gen = out[0, pid.numel():].tolist()
    for i, t in enumerate(gen):                        # truncate at first stop token
        if t in STOP_IDS:
            gen = gen[:i]
            break
    return tok.decode(gen, skip_special_tokens=True)


def shard(items, rank, world):
    """Rank-strided shard of a list; returns list of (original_index, item)."""
    return [(i, items[i]) for i in range(rank, len(items), world)]


def reduce_counts(pairs, device, ddp):
    """all-reduce a list of integer counts across ranks; returns the summed python ints."""
    t = torch.tensor(pairs, dtype=torch.long, device=device)
    if ddp:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def write_result(path, obj):
    if path:
        with open(path, "w") as f:
            json.dump(obj, f, indent=2)


def gather_records(records, device, ddp, world):
    """Gather per-example records (list of json-able dicts) from all ranks to rank 0 (for auditing)."""
    if not ddp:
        return records
    buf = [None] * world
    dist.all_gather_object(buf, records)
    out = []
    for r in buf:
        out.extend(r)
    return out
