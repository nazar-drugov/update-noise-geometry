"""HumanEval Pass@1, 0-shot (Moonlight Table 6). One user turn presenting the function stub; greedy;
extract the completion; run the official test + check(entry_point) in a sandbox; Pass@1.

    torchrun --standalone --nproc_per_node=8 eval_humaneval.py \
        --ckpt <sft_final.pt> --result out/humaneval_<tag>.json
"""
from __future__ import annotations

import argparse
import json

from datasets import load_dataset

from eval_common import (ddp_setup, is_main, load_model, get_tokenizer, build_headers,
                         format_chat, generate_text, shard, reduce_counts, write_result, gather_records)
from code_exec import run_program, extract_code


def build_prompt(stub, tok, hdr):
    user = ("Complete the following Python function. Return the complete function, including the "
            "signature, inside a ```python code block.\n\n```python\n" + stub.rstrip() + "\n```")
    return format_chat([{"role": "user", "content": user}], tok, hdr)


def make_program(completion, test_src, entry_point):
    # completion should be a full function def; append the official test harness + call to check().
    return f"{completion}\n\n{test_src}\n\ncheck({entry_point})\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arch", default="llama_1p2b")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-problems", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--result", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rank, world, local, ddp = ddp_setup()
    device = f"cuda:{local}"
    tok = get_tokenizer()
    hdr = build_headers(tok)
    model = load_model(args.ckpt, args.arch, device)

    test = load_dataset("openai/openai_humaneval", split="test")
    items = list(range(len(test)))
    if args.max_problems:
        items = items[: args.max_problems]

    n_pass = 0
    recs = []
    for _, i in shard(items, rank, world):
        ex = test[i]
        prompt = build_prompt(ex["prompt"], tok, hdr)
        gen = generate_text(model, tok, prompt, device, max_new_tokens=args.max_new_tokens)
        code = extract_code(gen, ex["entry_point"])
        program = make_program(code, ex["test"], ex["entry_point"])
        passed, detail = run_program(program, timeout=args.timeout)
        n_pass += int(passed)
        recs.append({"task_id": ex["task_id"], "passed": passed, "detail": detail})

    c, tot = reduce_counts([n_pass, len(shard(items, rank, world))], device, ddp)
    allrecs = gather_records(recs, device, ddp, world)
    if is_main(rank):
        acc = 100 * c / max(1, tot)
        print(f"HumanEval Pass@1: {c}/{tot} = {acc:.2f}%  [{args.tag or args.ckpt}]", flush=True)
        write_result(args.result, {"benchmark": "humaneval", "metric": "pass@1", "shots": 0,
                                    "passed": c, "total": tot, "accuracy": acc,
                                    "ckpt": args.ckpt, "tag": args.tag,
                                    "records": sorted(allrecs, key=lambda r: r["task_id"])})


if __name__ == "__main__":
    main()
