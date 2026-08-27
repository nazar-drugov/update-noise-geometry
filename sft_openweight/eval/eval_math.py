"""MATH, 4-shot CoT, Flex EM (Tulu 3, arXiv:2411.15124 Table 23).

Prompt: the canonical 4-shot Minerva CoT exemplars (Lewkowycz et al. 2022), then the test problem, in
one user turn; greedy; the model reasons and ends "Final Answer: The final answer is $X$.". Scoring is
Tulu 3's **flex** scheme: extract a candidate answer three ways -- (1) Minerva format (last \\boxed{} or
"final answer is $X$"), (2) the last "<ans>" marker, (3) the text between the last two "$" -- and mark
correct if ANY candidate is math-equivalent to the gold \\boxed{} answer (is_equiv normalization from
Hendrycks et al. 2021). Task metric = **macro average over the 7 MATH subjects** (Tulu 3).

Deviation from Tulu 3: they use multiturn ICL for the 4 shots; our SFT models are single-turn, so the
shots are concatenated in one user turn (as with our BBH/GSM8K/MMLU CoT evals). Shots, CoT, flex EM,
greedy, and macro-averaging match. Data: EleutherAI/hendrycks_math (7 configs, 5,000 test problems).

PORTED from sft_1p2b/eval/eval_math.py (the 1.2B harness) to the HuggingFace backend used for
the 7B/8B models. ONLY the model + generation backend changed -- the 4-shot Minerva exemplars, the
flex-EM candidate extraction, is_equiv, the 7 subjects and the macro-average are byte-identical, so
these numbers are directly comparable to the 1.2B ones.

    torchrun --standalone --nproc_per_node=8 eval_math.py \
        --model <hf_dir> --result out/math_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import os
import re

from datasets import load_dataset

from hf_common import (ddp_setup, is_main, load_model_and_tokenizer, prompt_ids, run_generation,
                       shard, reduce_counts, write_result)

SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
            "number_theory", "prealgebra", "precalculus"]

# Canonical 4-shot Minerva CoT prompt (Lewkowycz et al. 2022); the standard MATH few-shot.
MINERVA_4SHOT = r"""Problem:
Find the domain of the expression  $\frac{\sqrt{x-2}}{\sqrt{5-x}}$.

Solution:
The expressions inside each square root must be non-negative. Therefore, $x-2 \ge 0$, so $x\ge2$, and $5 - x \ge 0$, so $x \le 5$. Also, the denominator cannot be equal to zero, so $5-x>0$, which gives $x<5$. Therefore, the domain of the expression is $\boxed{[2,5)}$.
Final Answer: The final answer is $[2,5)$. I hope it is correct.

Problem:
If $\det \mathbf{A} = 2$ and $\det \mathbf{B} = 12,$ then find $\det (\mathbf{A} \mathbf{B}).$

Solution:
We have that $\det (\mathbf{A} \mathbf{B}) = (\det \mathbf{A})(\det \mathbf{B}) = (2)(12) = \boxed{24}.$
Final Answer: The final answer is $24$. I hope it is correct.

Problem:
Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times must Terrell lift them in order to lift the same total weight?

Solution:
If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2\cdot 12\cdot20=480$ pounds of weight.  If he lifts two 15-pound weights instead for $n$ times, he will lift a total of $2\cdot15\cdot n=30n$ pounds of weight.  Equating this to 480 pounds, we can solve for $n$: \begin{align*} 30n&=480\\ \Rightarrow\qquad n&=480/30=\boxed{16} \end{align*}
Final Answer: The final answer is $16$. I hope it is correct.

Problem:
If the system of equations

\begin{align*}
6x-4y&=a,\\
6y-9x &=b.
\end{align*}has a solution $(x, y)$ where $x$ and $y$ are both nonzero, find $\frac{a}{b},$ assuming $b$ is nonzero.

Solution:
If we multiply the first equation by $-\frac{3}{2}$, we obtain $$6y-9x=-\frac{3}{2}a.$$Since we also know that $6y-9x=b$, we have $$-\frac{3}{2}a=b\Rightarrow\frac{a}{b}=\boxed{-\frac{2}{3}}.$$
Final Answer: The final answer is $-\frac{2}{3}$. I hope it is correct."""


# ------------------------- MATH answer normalization (Hendrycks et al. is_equiv) -------------------------
def _fix_fracs(s):
    substrs = s.split("\\frac")
    new = substrs[0]
    for sub in substrs[1:]:
        new += "\\frac"
        if sub and sub[0] == "{":
            new += sub
        else:
            try:
                a, b, rest = sub[0], sub[1], sub[2:]
            except IndexError:
                return s
            if b == "{":
                new += a + b + rest
            else:
                new += "{" + a + "}{" + b + "}" + rest
    return new


def _fix_a_slash_b(s):
    if len(s.split("/")) != 2:
        return s
    a, b = s.split("/")
    try:
        return f"\\frac{{{int(a)}}}{{{int(b)}}}"
    except ValueError:
        return s


def _remove_right_units(s):
    if "\\text{ " in s:
        return s.split("\\text{ ")[0]
    return s


def _fix_sqrt(s):
    if "\\sqrt" not in s:
        return s
    out = s.split("\\sqrt")
    new = out[0]
    for sub in out[1:]:
        if sub and sub[0] != "{":
            new += "\\sqrt{" + sub[0] + "}" + sub[1:]
        else:
            new += "\\sqrt" + sub
    return new


def strip_string(s):
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = s.replace("\\$", "").replace("\\%", "").replace(r"\%", "").replace("%", "")
    s = _remove_right_units(s)
    s = s.replace(" .", ".").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if len(s.split("=")) == 2 and len(s.split("=")[0]) <= 2:
        s = s.split("=")[1]
    s = _fix_sqrt(s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    s = _fix_a_slash_b(s)
    return s


def is_equiv(a, b):
    if a is None or b is None:
        return False
    try:
        return strip_string(a) == strip_string(b)
    except Exception:
        return a == b


# ------------------------- boxed helpers + flex extraction -------------------------
def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None
    i = idx
    depth = 0
    right = None
    while i < len(string):
        if string[i] == "{":
            depth += 1
        elif string[i] == "}":
            depth -= 1
            if depth == 0:
                right = i
                break
        i += 1
    return string[idx:right + 1] if right is not None else None


def remove_boxed(s):
    if s is None:
        return None
    left = "\\boxed{"
    if s.startswith(left) and s.endswith("}"):
        return s[len(left):-1]
    m = re.match(r"\\boxed\s*{(.*)}$", s)
    return m.group(1) if m else s


def flex_candidates(text):
    """Tulu 3 flex: three extraction attempts; return the list of candidate answer strings found."""
    cands = []
    # (1) Minerva format: last \boxed{}, else "final answer is $X$"
    boxed = last_boxed_only_string(text)
    if boxed is not None:
        cands.append(remove_boxed(boxed))
    m = re.findall(r"final answer is\s*\$?(.+?)\$?\s*\.", text, re.IGNORECASE)
    if m:
        cands.append(m[-1])
    # (2) last "<ans> ..." marker
    m = re.findall(r"<ans>\s*(.+)", text)
    if m:
        cands.append(m[-1].strip())
    # (3) text between the last two "$"
    dollars = re.findall(r"\$(.+?)\$", text)
    if dollars:
        cands.append(dollars[-1])
    return [c.strip() for c in cands if c and c.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-problems", type=int, default=None, help="cap examples PER SUBJECT (smoke)")
    ap.add_argument("--subjects", default=None, help="comma-separated subset of the 7 subjects (smoke)")
    ap.add_argument("--result", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rank, world, local, ddp = ddp_setup()
    device = f"cuda:{local}"
    model, tok = load_model_and_tokenizer(args.model, device)

    subjects = args.subjects.split(",") if args.subjects else SUBJECTS

    per_subj = {}
    tot_correct = tot_n = 0
    for subj in subjects:
        ds = load_dataset("EleutherAI/hendrycks_math", subj, split="test")
        items = list(range(len(ds)))
        if args.max_problems:
            items = items[: args.max_problems]
        mine = shard(items, rank, world)
        prompts_ids = [prompt_ids(tok, [{"role": "user", "content":
                       f"{MINERVA_4SHOT}\n\nProblem:\n{ds[i]['problem']}\n\nSolution:"}])
                       for _, i in mine]
        gens = run_generation(model, tok, prompts_ids, device, args.max_new_tokens,
                              args.batch_size, rank, log_every=1000)
        n_correct = 0
        for (_, i), gen in zip(mine, gens):
            gold = remove_boxed(last_boxed_only_string(ds[i]["solution"]))
            if any(is_equiv(c, gold) for c in flex_candidates(gen)):
                n_correct += 1
        c, tot = reduce_counts([n_correct, len(mine)], device, ddp)
        per_subj[subj] = 100 * c / max(1, tot)
        tot_correct += c
        tot_n += tot
        if is_main(rank):
            print(f"  [math] {subj}: {c}/{tot} = {per_subj[subj]:.1f}%", flush=True)

    macro = sum(per_subj.values()) / max(1, len(per_subj))
    micro = 100 * tot_correct / max(1, tot_n)
    if is_main(rank):
        print(f"MATH 4-shot CoT Flex EM: macro={macro:.2f}%  micro={micro:.2f}%  "
              f"({len(per_subj)} subjects, N={tot_n})  [{args.tag or args.model}]", flush=True)
        write_result(args.result, {"benchmark": "math", "metric": "Flex EM (4-shot CoT, macro-avg)",
                                    "shots": 4, "cot": True, "accuracy": macro,
                                    "micro_accuracy": micro, "n_subjects": len(per_subj),
                                    "total": tot_n, "per_subject": per_subj,
                                    "model": args.model, "tag": args.tag})


if __name__ == "__main__":
    main()
