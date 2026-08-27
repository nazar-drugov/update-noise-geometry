"""GSM8K 5-shot EM (Moonlight Table 6). Single user turn holding the 5 FROZEN exemplars
(gsm8k_fewshot.json) + the test question; greedy; extract the final integer; exact match.

    torchrun --standalone --nproc_per_node=8 eval_gsm8k.py \
        --ckpt <sft_final.pt> --arch llama_1p2b --result out/gsm8k_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import os
import re

from datasets import load_dataset

from eval_common import (ddp_setup, is_main, load_model, get_tokenizer, build_headers,
                         format_chat, generate_text, shard, reduce_counts, write_result)

HERE = os.path.dirname(os.path.abspath(__file__))


def extract_int(text):
    """The number after '####', else the last integer in the text (GSM8K convention)."""
    m = re.search(r"####\s*(-?[0-9][0-9,]*)", text)
    cand = m.group(1) if m else (re.findall(r"-?[0-9][0-9,]*", text) or [None])[-1]
    if cand is None:
        return None
    try:
        return int(cand.replace(",", ""))
    except ValueError:
        return None


def gold_int(answer):
    return extract_int(answer)                         # GSM8K gold answers end in '#### N'


def build_prompt(shots, question, tok, hdr):
    """One user turn: the 5 exemplars as text, then the test question. Ends with assistant gen header."""
    parts = []
    for s in shots:
        parts.append(f"Question: {s['question']}\nAnswer: {s['answer']}")
    parts.append(f"Question: {question}\nAnswer:")
    user = ("Solve the math problem. Show your reasoning and end with '#### <answer>'.\n\n"
            + "\n\n".join(parts))
    return format_chat([{"role": "user", "content": user}], tok, hdr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arch", default="llama_1p2b")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-problems", type=int, default=None)
    ap.add_argument("--fewshot", default=os.path.join(HERE, "gsm8k_fewshot.json"))
    ap.add_argument("--result", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rank, world, local, ddp = ddp_setup()
    device = f"cuda:{local}"
    tok = get_tokenizer()
    hdr = build_headers(tok)
    model = load_model(args.ckpt, args.arch, device)

    shots = json.load(open(args.fewshot))["shots"]
    assert len(shots) == 5, f"expected 5 frozen exemplars, got {len(shots)}"
    test = load_dataset("openai/gsm8k", "main", split="test")
    items = list(range(len(test)))
    if args.max_problems:
        items = items[: args.max_problems]

    n_correct = 0
    mine = shard(items, rank, world)
    for _, i in mine:
        q, a = test[i]["question"], test[i]["answer"]
        prompt = build_prompt(shots, q, tok, hdr)
        gen = generate_text(model, tok, prompt, device, max_new_tokens=args.max_new_tokens)
        if extract_int(gen) is not None and extract_int(gen) == gold_int(a):
            n_correct += 1

    c, tot = reduce_counts([n_correct, len(mine)], device, ddp)
    if is_main(rank):
        acc = 100 * c / max(1, tot)
        print(f"GSM8K 5-shot EM: {c}/{tot} = {acc:.2f}%  [{args.tag or args.ckpt}]", flush=True)
        write_result(args.result, {"benchmark": "gsm8k", "metric": "EM", "shots": 5,
                                    "n_shot_indices": json.load(open(args.fewshot))["indices"],
                                    "correct": c, "total": tot, "accuracy": acc,
                                    "ckpt": args.ckpt, "tag": args.tag})


if __name__ == "__main__":
    main()
