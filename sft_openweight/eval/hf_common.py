"""Shared machinery for the Qwen2.5-7B SFT eval harness (Moonlight Table 7).

Same benchmarks, prompts, extractors and grading as the 1.2B harness in sft_1p2b/eval (so the
two sets of numbers are directly comparable); the differences are all mechanical:

  * the model is a HuggingFace Qwen2ForCausalLM (bf16, FlashAttention-2), not an FMS checkpoint;
  * prompts are built with Qwen2.5's own chat template + generation prompt, which is byte-identical
    to what train_sft7b.py fine-tuned on (verified by ../test_template_qwen.py);
  * generation is BATCHED with left padding -- one-prompt-at-a-time would make MMLU's 14,042
    questions on a 7B model take days. Greedy (do_sample=False), so batching cannot change results
    beyond fp non-determinism.

Every benchmark script builds a list of (index, chat messages), hands it to `run_generation`, and
grades the returned strings.
"""
from __future__ import annotations

import json
import os

import torch
import torch.distributed as dist

EOD, IM_START, IM_END = 151643, 151644, 151645     # same ids in Qwen2.5 and Qwen3
DEFAULT_SYSTEM = "You are a helpful assistant."     # what training injects (tokenize_tulu_qwen.py)
STOP_IDS = [IM_END, EOD]                           # ChatML default; per-call value comes from stop_ids()


def chat_format(tok):
    """Which chat rendering this checkpoint was fine-tuned with: "chatml" or "tulu".

    Decided from the vocabulary, not from a flag, so an eval can never be pointed at a checkpoint in
    the wrong format by accident. Qwen2.5/Qwen3 have <|im_start|> as a real token at 151644;
    Llama-2's 32k SentencePiece does not have it at all (it tokenizes to 7 ordinary pieces), and
    tokenize_tulu_llama2.py therefore trains on AI2's tulu markers instead.
    """
    try:
        if tok.convert_tokens_to_ids("<|im_start|>") == IM_START:
            return "chatml"
    except Exception:
        pass
    return "tulu"


def stop_ids(tok):
    """Generation stop tokens for this checkpoint's format."""
    if chat_format(tok) == "chatml":
        return [IM_END, EOD]
    return [tok.eos_token_id]                      # tulu turns end at </s>


def pad_id(tok):
    return EOD if chat_format(tok) == "chatml" else tok.eos_token_id


def ddp_setup():
    """Return (rank, world, local, ddp). Data-parallel only: one full model replica per GPU."""
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group(backend="nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
        torch.cuda.set_device(local)
        return rank, world, local, True
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    return 0, 1, 0, False


def is_main(rank):
    return rank == 0


def load_model_and_tokenizer(path, device, attn="flash_attention_2"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"                          # required for batched generation
    if tok.pad_token_id is None:
        tok.pad_token_id = pad_id(tok)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                 attn_implementation=attn).to(device)
    model.eval()
    model.generation_config.pad_token_id = tok.pad_token_id
    return model, tok


def prompt_ids(tok, messages, default_system=DEFAULT_SYSTEM):
    """Chat prompt ending in this checkpoint's assistant generation header.

    Two formats, chosen by chat_format(tok): ChatML for Qwen (ending `<|im_start|>assistant\\n`) and
    AI2's tulu markers for Llama-2 (ending `<|assistant|>\\n`, no default system turn). Each mirrors
    the tokenizer that built that model's corpus -- tokenize_tulu_qwen.py and
    tokenize_tulu_llama2.py respectively -- and both are asserted equal to the training rendering by
    test_template_qwen.py / test_template_llama2.py.

    Built EXPLICITLY, the same way the tokenizers render training sequences -- NOT via
    tok.apply_chat_template. For Qwen2.5 the two agree byte for byte (test_template_qwen.py), but
    they do not in general: **Qwen3's shipped template injects `<think>\\n\\n</think>\\n\\n` after the
    assistant header and omits the default system turn.** Calling apply_chat_template on a Qwen3
    checkpoint we fine-tuned on plain ChatML would therefore prompt it in a format it never saw --
    a silent train/inference mismatch that reads as "the model is bad" rather than as a harness bug.
    Rendering it ourselves keeps eval locked to whatever training actually used, for any Qwen model.
    """
    nl = tok("\n", add_special_tokens=False)["input_ids"]
    msgs = list(messages)

    if chat_format(tok) == "tulu":
        # Mirrors tokenize_tulu_llama2.conv_to_seq: <s> then per turn `<|role|>\n{stripped}\n`,
        # assistant turns terminated by </s>. NOTE no default system turn -- unlike the Qwen path,
        # that tokenizer injects none, so injecting one here would be a train/eval mismatch.
        ids = [tok.bos_token_id]
        for m in msgs:
            role = m["role"] if m["role"] in ("system", "user", "assistant") else "user"
            ids += tok(f"<|{role}|>\n", add_special_tokens=False)["input_ids"]
            ids += tok((m["content"] or "").strip(), add_special_tokens=False)["input_ids"]
            if role == "assistant":
                ids += [tok.eos_token_id]
            ids += nl
        ids += tok("<|assistant|>\n", add_special_tokens=False)["input_ids"]
        return ids

    ids = []
    if default_system and not (msgs and msgs[0].get("role") == "system"):
        msgs = [{"role": "system", "content": default_system}] + msgs
    for m in msgs:
        role = m["role"] if m["role"] in ("system", "user", "assistant") else "user"
        ids += [IM_START] + tok(role + "\n", add_special_tokens=False)["input_ids"]
        ids += tok(m["content"] or "", add_special_tokens=False)["input_ids"] + [IM_END] + nl
    ids += [IM_START] + tok("assistant\n", add_special_tokens=False)["input_ids"]  # generation prompt
    return ids


def shard(items, rank, world):
    """Rank-strided shard of a list; returns [(original_index, item), ...]."""
    return [(i, items[i]) for i in range(rank, len(items), world)]


@torch.no_grad()
def run_generation(model, tok, prompts, device, max_new_tokens=512, batch_size=32, rank=0,
                   log_every=10, max_prompt_tokens=3072):
    """Greedy-decode a list of token-id prompts. Returns decoded strings in the input order.

    Prompts are bucketed by length so a batch is not dominated by its longest member; generation
    stops early when every sequence in the batch has emitted a stop token."""
    stops = stop_ids(tok)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    n_batches = (len(order) + batch_size - 1) // batch_size
    for b in range(n_batches):
        idx = order[b * batch_size:(b + 1) * batch_size]
        batch = [prompts[i][-max_prompt_tokens:] for i in idx]
        maxlen = max(len(x) for x in batch)
        input_ids = torch.full((len(batch), maxlen), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for j, ids in enumerate(batch):                # LEFT padding
            input_ids[j, maxlen - len(ids):] = torch.tensor(ids, dtype=torch.long)
            attn[j, maxlen - len(ids):] = 1
        input_ids, attn = input_ids.to(device), attn.to(device)
        gen = model.generate(input_ids=input_ids, attention_mask=attn,
                             max_new_tokens=max_new_tokens, do_sample=False,
                             eos_token_id=stops, pad_token_id=tok.pad_token_id, use_cache=True)
        for j, i in enumerate(idx):
            new = gen[j, maxlen:].tolist()
            for k, t in enumerate(new):                # truncate at the first stop token
                if t in stops:
                    new = new[:k]
                    break
            out[i] = tok.decode(new, skip_special_tokens=True)
        if rank == 0 and (b % log_every == 0 or b == n_batches - 1):
            print(f"    gen batch {b+1}/{n_batches}", flush=True)
    return out


def reduce_counts(pairs, device, ddp):
    t = torch.tensor(pairs, dtype=torch.long, device=device)
    if ddp:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def gather_records(records, ddp, world):
    if not ddp:
        return records
    buf = [None] * world
    dist.all_gather_object(buf, records)
    return [r for part in buf for r in part]


def write_result(path, obj):
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(obj, f, indent=2)


def finish(rank, ddp, name, correct, total, result_path, extra=None, records=None):
    """Common tail: print the score and write the result JSON on rank 0."""
    if is_main(rank):
        acc = 100 * correct / max(1, total)
        print(f"{name}: {correct}/{total} = {acc:.2f}%", flush=True)
        obj = {"correct": correct, "total": total, "accuracy": acc}
        obj.update(extra or {})
        if records is not None:
            obj["records"] = records
        write_result(result_path, obj)
    if ddp:
        dist.barrier()
