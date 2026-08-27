"""GSM8K 5-shot EM for the Qwen2.5-7B SFT models (Moonlight Table 7).

Identical protocol to the 1.2B harness (sft_1p2b/eval/eval_gsm8k.py): one user turn holding the
5 FROZEN exemplars (gsm8k_fewshot.json, drawn once from the train split with seed 0 and reused for
every question and both arms) followed by the test question; greedy; extract the final integer;
exact match against the gold "#### N".

    torchrun --standalone --nproc_per_node=8 eval_gsm8k.py --model <hf_dir> --result out/gsm8k.json
"""
from __future__ import annotations

import argparse
import json
import os
import re

from datasets import load_dataset

from hf_common import (ddp_setup, is_main, load_model_and_tokenizer, prompt_ids, run_generation,
                       shard, reduce_counts, gather_records, finish)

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


def build_messages(shots, question):
    """`shots` may be empty -> 0-shot CoT, which is often the STRONGER setting for an
    instruction-tuned model (few-shot exemplars can fight the chat format it was tuned on)."""
    parts = [f"Question: {s['question']}\nAnswer: {s['answer']}" for s in shots]
    parts.append(f"Question: {question}\nAnswer:")
    user = ("Solve the math problem. Show your reasoning and end with '#### <answer>'.\n\n"
            + "\n\n".join(parts))
    return [{"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-problems", type=int, default=None)
    ap.add_argument("--fewshot", default=os.path.join(HERE, "gsm8k_fewshot.json"))
    ap.add_argument("--shots", type=int, default=5, help="0 = zero-shot CoT (diagnostic)")
    ap.add_argument("--save-records", action="store_true",
                    help="keep each generation, so failures can be classified post hoc")
    ap.add_argument("--result", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rank, world, local, ddp = ddp_setup()
    device = f"cuda:{local}"
    model, tok = load_model_and_tokenizer(args.model, device)

    fs = json.load(open(args.fewshot))
    shots = fs["shots"][: args.shots]
    assert len(shots) == args.shots, f"wanted {args.shots} exemplars, have {len(fs['shots'])}"
    test = load_dataset("openai/gsm8k", "main", split="test")
    items = list(range(len(test)))
    if args.max_problems:
        items = items[: args.max_problems]

    mine = shard(items, rank, world)
    prompts = [prompt_ids(tok, build_messages(shots, test[i]["question"])) for _, i in mine]
    gens = run_generation(model, tok, prompts, device, args.max_new_tokens, args.batch_size, rank)

    n_correct, recs = 0, []
    for (_, i), gen in zip(mine, gens):
        got = extract_int(gen)
        gold = extract_int(test[i]["answer"])
        ok = got is not None and got == gold
        n_correct += int(ok)
        if args.save_records:
            recs.append({"i": i, "ok": ok, "got": got, "gold": gold,
                         "has_hash": "####" in gen, "n_chars": len(gen), "gen": gen[-400:]})

    c, tot = reduce_counts([n_correct, len(mine)], device, ddp)
    allrecs = sorted(gather_records(recs, ddp, world), key=lambda r: r["i"]) if args.save_records else None
    finish(rank, ddp, f"GSM8K {args.shots}-shot EM [{args.tag or args.model}]", c, tot, args.result,
           {"benchmark": "gsm8k", "metric": "EM", "shots": args.shots,
            "n_shot_indices": fs["indices"][: args.shots],
            "model": args.model, "tag": args.tag}, records=allrecs)


if __name__ == "__main__":
    main()
