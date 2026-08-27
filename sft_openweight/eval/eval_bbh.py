"""BigBenchHard, 3-shot CoT, EM (Tulu 3, arXiv:2411.15124 Table 23).

Per task: one user turn holding the FROZEN canonical 3-shot CoT prompt (bbh_cot_prompts.json, from
Suzgun et al.) followed by the test question; greedy; the model reasons step-by-step and ends with
"So the answer is X."; we extract X and exact-match it against the gold target. The task metric is the
**macro average** of per-task accuracy over the 27 subtasks (Tulu 3: "macro average across the
subsections"). Examples come from `lukaemon/bbh` (27 configs, ~6.5k total).

Deviation from Tulu 3: they format the 3 shots as *multiturn* ICL; our SFT models are single-turn (as
with our GSM8K/MMLU CoT evals), so the 3 shots are concatenated in one user turn. Shot count, CoT, EM,
greedy, and macro-averaging match.

PORTED from sft_1p2b/eval/eval_bbh.py (the 1.2B harness) to the HuggingFace backend used for the
7B/8B models. ONLY the model + generation backend changed -- the frozen CoT prompts, the answer
extraction, the normalization, the 27-task list and the macro-average are byte-identical, so these
numbers are directly comparable to the 1.2B ones.

    torchrun --standalone --nproc_per_node=8 eval_bbh.py \
        --model <hf_dir> --result out/bbh_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import os
import re

from datasets import load_dataset

from hf_common import (ddp_setup, is_main, load_model_and_tokenizer, prompt_ids, run_generation,
                       shard, reduce_counts, write_result)

HERE = os.path.dirname(os.path.abspath(__file__))


def normalize(s):
    """Lowercase, strip whitespace + a trailing period, and drop one layer of wrapping parens so the
    MC convention '(A)' matches a bare 'A'. Non-MC targets (words/numbers) are unaffected."""
    s = s.strip().lower()
    s = s.rstrip(".").strip()
    if len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        s = s[1:-1].strip()
    return s


def extract_answer(text):
    """Take the text after the last 'answer is' (the canonical CoT ends 'So the answer is X.'); keep
    the first line; fall back to the whole generation if the phrase is absent."""
    parts = re.split(r"answer\s+is", text, flags=re.IGNORECASE)
    ans = parts[-1] if len(parts) > 1 else text
    return ans.strip().split("\n")[0]


def build_messages(cot_prompt, question):
    """Single user turn: canonical 3-shot CoT prefix, then the test question in the same Q/A format."""
    user = f"{cot_prompt}\n\nQ: {question}\nA: Let's think step by step."
    return [{"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-problems", type=int, default=None, help="cap examples PER TASK (smoke)")
    ap.add_argument("--tasks", default=None, help="comma-separated subset of the 27 tasks (smoke)")
    ap.add_argument("--prompts", default=os.path.join(HERE, "bbh_cot_prompts.json"))
    ap.add_argument("--result", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rank, world, local, ddp = ddp_setup()
    device = f"cuda:{local}"
    model, tok = load_model_and_tokenizer(args.model, device)

    meta = json.load(open(args.prompts))
    prompts = meta["prompts"]
    tasks = args.tasks.split(",") if args.tasks else meta["tasks"]

    per_task = {}                                        # task -> accuracy (%)
    tot_correct = tot_n = 0
    for task in tasks:
        cot = prompts[task]
        ds = load_dataset("lukaemon/bbh", task, split="test")
        items = list(range(len(ds)))
        if args.max_problems:
            items = items[: args.max_problems]
        mine = shard(items, rank, world)
        prompts_ids = [prompt_ids(tok, build_messages(cot, ds[i]["input"])) for _, i in mine]
        gens = run_generation(model, tok, prompts_ids, device, args.max_new_tokens,
                              args.batch_size, rank, log_every=1000)
        n_correct = sum(1 for (_, i), gen in zip(mine, gens)
                        if normalize(extract_answer(gen)) == normalize(ds[i]["target"]))
        c, tot = reduce_counts([n_correct, len(mine)], device, ddp)
        per_task[task] = 100 * c / max(1, tot)
        tot_correct += c
        tot_n += tot
        if is_main(rank):
            print(f"  [bbh] {task}: {c}/{tot} = {per_task[task]:.1f}%", flush=True)

    macro = sum(per_task.values()) / max(1, len(per_task))
    micro = 100 * tot_correct / max(1, tot_n)
    if is_main(rank):
        print(f"BBH 3-shot CoT EM: macro={macro:.2f}%  micro={micro:.2f}%  "
              f"({len(per_task)} tasks, N={tot_n})  [{args.tag or args.model}]", flush=True)
        write_result(args.result, {"benchmark": "bbh", "metric": "EM (3-shot CoT, macro-avg)",
                                    "shots": 3, "cot": True, "accuracy": macro,
                                    "micro_accuracy": micro, "n_tasks": len(per_task),
                                    "total": tot_n, "per_task": per_task,
                                    "model": args.model, "tag": args.tag})


if __name__ == "__main__":
    main()
