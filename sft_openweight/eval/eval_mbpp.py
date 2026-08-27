"""MBPP Pass@1, 0-shot, for the Qwen2.5-7B SFT models (Moonlight Table 7).

One user turn = the NL spec + the visible test_list asserts (so the required function name/signature
is unambiguous); greedy; extract the fenced code; run test_setup_code + all asserts in a subprocess
sandbox; Pass@1. Identical prompt/grader to the 1.2B harness.

    torchrun --standalone --nproc_per_node=8 eval_mbpp.py --model <hf_dir> --result out/mbpp.json
"""
from __future__ import annotations

import argparse

from datasets import load_dataset

from code_exec import extract_code, run_program
from hf_common import (ddp_setup, load_model_and_tokenizer, prompt_ids, run_generation, shard,
                       reduce_counts, gather_records, finish)


def build_messages(text, tests):
    user = (f"{text.strip()}\nYour code should pass these tests:\n" + "\n".join(tests)
            + "\nReturn the function inside a ```python code block.")
    return [{"role": "user", "content": user}]


def make_program(completion, setup, tests):
    return f"{completion}\n\n{setup or ''}\n\n" + "\n".join(tests) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default="sanitized", choices=["sanitized", "full"])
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

    test = load_dataset("google-research-datasets/mbpp", args.config, split="test")
    text_key = "prompt" if args.config == "sanitized" else "text"
    items = list(range(len(test)))
    if args.max_problems:
        items = items[: args.max_problems]

    mine = shard(items, rank, world)
    prompts = [prompt_ids(tok, build_messages(test[i][text_key], test[i]["test_list"]))
               for _, i in mine]
    gens = run_generation(model, tok, prompts, device, args.max_new_tokens, args.batch_size, rank)

    n_pass, recs = 0, []
    for (_, i), gen in zip(mine, gens):
        ex = test[i]
        code = extract_code(gen)
        passed, detail = run_program(make_program(code, ex.get("test_setup_code", ""),
                                                  ex["test_list"]), timeout=args.timeout)
        n_pass += int(passed)
        recs.append({"task_id": ex.get("task_id", i), "passed": passed, "detail": detail})

    c, tot = reduce_counts([n_pass, len(mine)], device, ddp)
    allrecs = sorted(gather_records(recs, ddp, world), key=lambda r: str(r["task_id"]))
    finish(rank, ddp, f"MBPP Pass@1 ({args.config}) [{args.tag or args.model}]", c, tot, args.result,
           {"benchmark": "mbpp", "metric": "pass@1", "shots": 0, "config": args.config,
            "model": args.model, "tag": args.tag}, records=allrecs)


if __name__ == "__main__":
    main()
