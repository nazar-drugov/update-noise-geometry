"""MMLU 0-shot chain-of-thought EM (Moonlight Table 6). One user turn per question asking for
step-by-step reasoning ending in "The answer is (X)"; greedy; extract the letter; exact match.

This is the generative CoT setup Moonlight names (0-shot CoT), NOT the default 5-shot loglikelihood
MMLU. All 57 subjects, test split (14,042 questions).

    torchrun --standalone --nproc_per_node=8 eval_mmlu_cot.py \
        --ckpt <sft_final.pt> --result out/mmlu_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import os
import re

from datasets import load_dataset

from eval_common import (ddp_setup, is_main, load_model, get_tokenizer, build_headers,
                         format_chat, generate_text, shard, reduce_counts, write_result)

LETTERS = ["A", "B", "C", "D"]


def extract_letter(text):
    """Prefer 'answer is (X)' / 'answer is X'; fall back to the last standalone A-D token."""
    m = re.search(r"answer\s+is\s*:?\s*\(?\s*([ABCD])\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.findall(r"\b([ABCD])\b", text)
    return m[-1].upper() if m else None


def build_prompt(subject, question, choices, tok, hdr):
    subj = subject.replace("_", " ")
    opts = "   ".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices))
    user = (f"The following is a multiple choice question (with four options) about {subj}.\n"
            f"{question.strip()}\n{opts}\n"
            "Think step by step, then end your response with "
            '"The answer is (X)." where X is A, B, C, or D.')
    return format_chat([{"role": "user", "content": user}], tok, hdr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arch", default="llama_1p2b")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-problems", type=int, default=None)
    ap.add_argument("--result", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rank, world, local, ddp = ddp_setup()
    device = f"cuda:{local}"
    tok = get_tokenizer()
    hdr = build_headers(tok)
    model = load_model(args.ckpt, args.arch, device)

    test = load_dataset("cais/mmlu", "all", split="test")
    items = list(range(len(test)))
    if args.max_problems:
        items = items[: args.max_problems]

    n_correct = 0
    mine = shard(items, rank, world)
    for _, i in mine:
        ex = test[i]
        gold = LETTERS[ex["answer"]]                    # answer is 0-3 int
        prompt = build_prompt(ex["subject"], ex["question"], ex["choices"], tok, hdr)
        gen = generate_text(model, tok, prompt, device, max_new_tokens=args.max_new_tokens)
        if extract_letter(gen) == gold:
            n_correct += 1

    c, tot = reduce_counts([n_correct, len(mine)], device, ddp)
    if is_main(rank):
        acc = 100 * c / max(1, tot)
        print(f"MMLU 0-shot CoT EM: {c}/{tot} = {acc:.2f}%  [{args.tag or args.ckpt}]", flush=True)
        write_result(args.result, {"benchmark": "mmlu", "metric": "EM", "shots": 0, "cot": True,
                                    "correct": c, "total": tot, "accuracy": acc,
                                    "ckpt": args.ckpt, "tag": args.tag})


if __name__ == "__main__":
    main()
