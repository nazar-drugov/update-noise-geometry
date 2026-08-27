"""Draw the 5 GSM8K few-shot exemplars ONCE (seed 0) from the GSM8K train split and freeze them.

Writes gsm8k_fewshot.json next to this file: a list of {"question","answer"} where `answer` is GSM8K's
own worked chain-of-thought ending in "#### <number>". These exact 5 are then reused for every test
question and all four models (see EVAL_PLAN.md sec 1a). Run once on a compute node (needs internet);
the resulting JSON is the checked-in artifact. Re-running with the same seed reproduces it bitwise.

    python make_gsm8k_fewshot.py            # writes ./gsm8k_fewshot.json (skips if present)
    python make_gsm8k_fewshot.py --force
"""
import argparse
import json
import os
import re

import numpy as np
from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "gsm8k_fewshot.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-shots", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if os.path.exists(OUT) and not args.force:
        print(f"{OUT} exists; use --force to redraw"); return

    train = load_dataset("openai/gsm8k", "main", split="train")
    rng = np.random.default_rng(args.seed)
    idx = sorted(rng.choice(len(train), size=args.n_shots, replace=False).tolist())
    shots = []
    for i in idx:
        q = train[i]["question"].strip()
        a = train[i]["answer"].strip()
        assert re.search(r"####\s*-?[0-9,]+", a), f"exemplar {i} has no #### answer"
        shots.append({"question": q, "answer": a})
    with open(OUT, "w") as f:
        json.dump({"seed": args.seed, "n_shots": args.n_shots, "source": "openai/gsm8k:main:train",
                   "indices": idx, "shots": shots}, f, indent=2)
    print(f"wrote {OUT}: {len(shots)} exemplars from train indices {idx}")


if __name__ == "__main__":
    main()
