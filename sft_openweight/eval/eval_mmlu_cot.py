"""MMLU 0-shot chain-of-thought EM for the Qwen2.5-7B SFT models (Moonlight Table 7).

The generative CoT setting the paper names ("0-shot (CoT)"), not the usual 5-shot loglikelihood MMLU:
one user turn per question asking for step-by-step reasoning ending in "The answer is (X)"; greedy;
extract the letter; exact match. All 57 subjects, test split (14,042 questions). Prompt and extractor
are identical to the 1.2B harness.

    torchrun --standalone --nproc_per_node=8 eval_mmlu_cot.py --model <hf_dir> --result out/mmlu.json
"""
from __future__ import annotations

import argparse
import re

from datasets import load_dataset

from hf_common import (ddp_setup, load_model_and_tokenizer, prompt_ids, run_generation, shard,
                       reduce_counts, finish)

LETTERS = ["A", "B", "C", "D"]


def extract_letter(text):
    """Prefer 'answer is (X)' / 'answer is X'; fall back to the last standalone A-D token."""
    m = re.search(r"answer\s+is\s*:?\s*\(?\s*([ABCD])\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.findall(r"\b([ABCD])\b", text)
    return m[-1].upper() if m else None


def build_messages(subject, question, choices):
    subj = subject.replace("_", " ")
    opts = "   ".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices))
    user = (f"The following is a multiple choice question (with four options) about {subj}.\n"
            f"{question.strip()}\n{opts}\n"
            "Think step by step, then end your response with "
            '"The answer is (X)." where X is A, B, C, or D.')
    return [{"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-problems", type=int, default=None)
    ap.add_argument("--result", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rank, world, local, ddp = ddp_setup()
    device = f"cuda:{local}"
    model, tok = load_model_and_tokenizer(args.model, device)

    test = load_dataset("cais/mmlu", "all", split="test")
    items = list(range(len(test)))
    if args.max_problems:
        # STRIDE, do not truncate: cais/mmlu's test split is ordered by subject, so items[:64] is 64
        # abstract_algebra questions -- the hardest subject -- and scores near chance for any 7B
        # model. That reads as a broken harness. Striding samples all 57 subjects evenly.
        step = max(1, len(items) // args.max_problems)
        items = items[::step][: args.max_problems]

    mine = shard(items, rank, world)
    prompts = [prompt_ids(tok, build_messages(test[i]["subject"], test[i]["question"],
                                              test[i]["choices"])) for _, i in mine]
    gens = run_generation(model, tok, prompts, device, args.max_new_tokens, args.batch_size, rank)

    n_correct = 0
    for (_, i), gen in zip(mine, gens):
        if extract_letter(gen) == LETTERS[test[i]["answer"]]:
            n_correct += 1

    c, tot = reduce_counts([n_correct, len(mine)], device, ddp)
    finish(rank, ddp, f"MMLU 0-shot CoT EM [{args.tag or args.model}]", c, tot, args.result,
           {"benchmark": "mmlu", "metric": "EM", "shots": 0, "cot": True,
            "model": args.model, "tag": args.tag})


if __name__ == "__main__":
    main()
