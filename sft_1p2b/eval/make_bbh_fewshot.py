"""Freeze the canonical BIG-Bench-Hard 3-shot CoT prompts ONCE (Suzgun et al. 2022).

Tulu 3 (arXiv:2411.15124, Table 23) evaluates BBH with **3-shot chain-of-thought, EM**, "following the
setup described in the original paper". The original paper ships one fixed CoT prompt per task under
`cot-prompts/<task>.txt` in github.com/suzgun/BIG-Bench-Hard -- each file is a task instruction plus
exactly 3 worked exemplars ending in "So the answer is X.". We download those 27 files once and cache
them to bbh_cot_prompts.json (the checked-in artifact reused for every test example and every model),
mirroring make_gsm8k_fewshot.py. Run on a compute node (needs internet); idempotent.

    python make_bbh_fewshot.py            # writes ./bbh_cot_prompts.json (skips if present)
    python make_bbh_fewshot.py --force
"""
import argparse
import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bbh_cot_prompts.json")
# Mirac Suzgun's github handle is `suzgunmirac` (NOT `suzgun`); the canonical BBH repo lives there.
# Try each ref in order until one returns 200.
RAW_TEMPLATES = [
    "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/cot-prompts/{task}.txt",
    "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/master/cot-prompts/{task}.txt",
]


def fetch(task):
    last = None
    for tmpl in RAW_TEMPLATES:
        try:
            with urllib.request.urlopen(tmpl.format(task=task), timeout=60) as r:
                return r.read().decode("utf-8"), tmpl
        except Exception as e:            # 404 on a wrong branch, transient errors, etc.
            last = e
    raise RuntimeError(f"could not fetch cot-prompt for {task}: {last}")

# the 27 BBH tasks (== lukaemon/bbh configs == suzgun cot-prompts filenames)
TASKS = [
    "boolean_expressions", "causal_judgement", "date_understanding", "disambiguation_qa",
    "dyck_languages", "formal_fallacies", "geometric_shapes", "hyperbaton",
    "logical_deduction_five_objects", "logical_deduction_seven_objects",
    "logical_deduction_three_objects", "movie_recommendation", "multistep_arithmetic_two",
    "navigate", "object_counting", "penguins_in_a_table", "reasoning_about_colored_objects",
    "ruin_names", "salient_translation_error_detection", "snarks", "sports_understanding",
    "temporal_sequences", "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects", "tracking_shuffled_objects_three_objects",
    "web_of_lies", "word_sorting",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if os.path.exists(OUT) and not args.force:
        print(f"{OUT} exists; use --force to redownload"); return

    prompts = {}
    used = None
    for t in TASKS:
        txt, used = fetch(t)
        # sanity: the canonical file must carry exactly 3 CoT exemplars ("So the answer is")
        n = txt.count("So the answer is")
        assert n == 3, f"{t}: expected 3 CoT exemplars, found {n} 'So the answer is'"
        prompts[t] = txt
        print(f"  {t}: {len(txt)} chars, {n} exemplars")
    print(f"  (fetched from {used})")

    with open(OUT, "w") as f:
        json.dump({"source": "suzgun/BIG-Bench-Hard:cot-prompts", "n_shots": 3, "tasks": TASKS,
                   "prompts": prompts}, f, indent=2)
    print(f"wrote {OUT}: {len(prompts)}/27 task prompts")


if __name__ == "__main__":
    main()
