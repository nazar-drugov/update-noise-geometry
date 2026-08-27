"""HumanEval Pass@1, 0-shot, for the Qwen2.5-7B SFT models (Moonlight Table 7).

One user turn presenting the function stub; greedy; extract the fenced code; run the official test +
check(entry_point) in a subprocess sandbox; Pass@1. Prompt, extractor and grader are identical to the
1.2B harness (code_exec.py is the same file).

    torchrun --standalone --nproc_per_node=8 eval_humaneval.py --model <hf_dir> \
        --result out/humaneval.json
"""
from __future__ import annotations

import argparse

from datasets import load_dataset

from code_exec import extract_code, run_program
from hf_common import (ddp_setup, load_model_and_tokenizer, prompt_ids, run_generation, shard,
                       reduce_counts, gather_records, finish)


def build_messages(stub):
    user = ("Complete the following Python function. Return the complete function, including the "
            "signature, inside a ```python code block.\n\n```python\n" + stub.rstrip() + "\n```")
    return [{"role": "user", "content": user}]


def make_program(completion, test_src, entry_point):
    return f"{completion}\n\n{test_src}\n\ncheck({entry_point})\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-problems", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--result", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rank, world, local, ddp = ddp_setup()
    device = f"cuda:{local}"
    model, tok = load_model_and_tokenizer(args.model, device)

    test = load_dataset("openai/openai_humaneval", split="test")
    items = list(range(len(test)))
    if args.max_problems:
        items = items[: args.max_problems]

    mine = shard(items, rank, world)
    prompts = [prompt_ids(tok, build_messages(test[i]["prompt"])) for _, i in mine]
    gens = run_generation(model, tok, prompts, device, args.max_new_tokens, args.batch_size, rank)

    n_pass, recs = 0, []
    for (_, i), gen in zip(mine, gens):
        ex = test[i]
        code = extract_code(gen, ex["entry_point"])
        passed, detail = run_program(make_program(code, ex["test"], ex["entry_point"]),
                                     timeout=args.timeout)
        n_pass += int(passed)
        recs.append({"task_id": ex["task_id"], "passed": passed, "detail": detail})

    c, tot = reduce_counts([n_pass, len(mine)], device, ddp)
    allrecs = sorted(gather_records(recs, ddp, world), key=lambda r: r["task_id"])
    finish(rank, ddp, f"HumanEval Pass@1 [{args.tag or args.model}]", c, tot, args.result,
           {"benchmark": "humaneval", "metric": "pass@1", "shots": 0,
            "model": args.model, "tag": args.tag}, records=allrecs)


if __name__ == "__main__":
    main()
