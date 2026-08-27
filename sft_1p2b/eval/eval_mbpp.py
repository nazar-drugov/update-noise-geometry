"""MBPP Pass@1, 0-shot (Moonlight Table 6). One user turn = the NL spec + the visible test_list asserts
(so the required function name/signature is unambiguous); greedy; extract the function; run
test_setup_code + all asserts in a sandbox; Pass@1.

    torchrun --standalone --nproc_per_node=8 eval_mbpp.py \
        --ckpt <sft_final.pt> --config sanitized --result out/mbpp_<tag>.json
"""
from __future__ import annotations

import argparse

from datasets import load_dataset

from eval_common import (ddp_setup, is_main, load_model, get_tokenizer, build_headers,
                         format_chat, generate_text, shard, reduce_counts, write_result, gather_records)
from code_exec import run_program, extract_code


def build_prompt(text, tests, tok, hdr):
    user = (f"{text.strip()}\nYour code should pass these tests:\n" + "\n".join(tests)
            + "\nReturn the function inside a ```python code block.")
    return format_chat([{"role": "user", "content": user}], tok, hdr)


def make_program(completion, setup, tests):
    setup = setup or ""
    return f"{completion}\n\n{setup}\n\n" + "\n".join(tests) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arch", default="llama_1p2b")
    ap.add_argument("--config", default="sanitized", choices=["sanitized", "full"])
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

    # sanitized: fields code/test_list/test_setup_code/prompt(=text). full: text/code/test_list/test_setup_code
    test = load_dataset("google-research-datasets/mbpp", args.config, split="test")
    text_key = "prompt" if args.config == "sanitized" else "text"
    items = list(range(len(test)))
    if args.max_problems:
        items = items[: args.max_problems]

    n_pass = 0
    recs = []
    for _, i in shard(items, rank, world):
        ex = test[i]
        tests = ex["test_list"]
        prompt = build_prompt(ex[text_key], tests, tok, hdr)
        gen = generate_text(model, tok, prompt, device, max_new_tokens=args.max_new_tokens)
        code = extract_code(gen)
        program = make_program(code, ex.get("test_setup_code", ""), tests)
        passed, detail = run_program(program, timeout=args.timeout)
        n_pass += int(passed)
        recs.append({"task_id": ex.get("task_id", i), "passed": passed, "detail": detail})

    c, tot = reduce_counts([n_pass, len(shard(items, rank, world))], device, ddp)
    allrecs = gather_records(recs, device, ddp, world)
    if is_main(rank):
        acc = 100 * c / max(1, tot)
        print(f"MBPP Pass@1 ({args.config}): {c}/{tot} = {acc:.2f}%  [{args.tag or args.ckpt}]", flush=True)
        write_result(args.result, {"benchmark": "mbpp", "metric": "pass@1", "shots": 0,
                                    "config": args.config, "passed": c, "total": tot, "accuracy": acc,
                                    "ckpt": args.ckpt, "tag": args.tag,
                                    "records": sorted(allrecs, key=lambda r: str(r["task_id"]))})


if __name__ == "__main__":
    main()
