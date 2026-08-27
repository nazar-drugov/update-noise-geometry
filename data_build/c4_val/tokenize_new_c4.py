"""Stage 1 (robust) of the deduped 24.5B C4-EN rebuild: tokenize FRESH C4-EN into per-shard
raw uint32 files. Duplicates are allowed -- Stage 2 (`dedup_build.py`) removes them globally.

Robustness (this replaces an mp.Pool version that HUNG when workers died mid-run):
  * each shard is an INDEPENDENT subprocess writing its own file -- no pool, so one death
    cannot wedge the others;
  * workers RESUME-APPEND: on (re)start a worker detects its file's written frontier and keeps
    appending (with a varied shuffle seed) -- restarts make forward progress, they don't restart
    from zero;
  * a supervising driver polls each shard's frontier and RELAUNCHES any worker that exited early
    or STALLED (no frontier progress for --stall seconds, e.g. a wedged network read);
  * on completion the driver writes manifest.json (shard path + exact token count) for Stage 2.

Encoding matches c4_tokens_14b exactly: bos ... eos per document.

Run (typically inside bsub, on a node with internet):
    python tokenize_new_c4.py --out-dir <RAW_DIR> --train-tokens 15_000_000_000 \
        --val-tokens 100_000_000 --workers 16 --val-workers 8 --seed 777
    python tokenize_new_c4.py --worker <IDX> <RAW_DIR>   # internal (spawned by the driver)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import numpy as np

TOKENIZER_ID = os.environ.get("TOKENIZER_ID", "NousResearch/Meta-Llama-3-8B")
STEP = 8_000_000  # frontier-scan stride


def get_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZER_ID)


def frontier(path):
    """Tokens written so far = index just past the last nonzero (files are zero-padded)."""
    if not os.path.exists(path):
        return 0
    a = np.memmap(path, dtype=np.uint32, mode="r")
    N = len(a)
    pos = N
    while pos > 0 and int(a[max(0, pos - 1)]) == 0:
        pos -= STEP
        if pos < 0:
            pos = 0
            break
    lo = max(0, pos)
    seg = np.asarray(a[lo:min(N, lo + STEP)])
    nz = np.flatnonzero(seg != 0)
    return lo + int(nz[-1]) + 1 if nz.size else lo


def plan_shards(args, out_dir):
    """Return list of (split, k, world, ntok, path, seed)."""
    p = []
    vw = max(1, args.val_workers)
    vper = args.val_tokens // vw
    for k in range(vw):
        p.append(("validation", k, vw, vper, os.path.join(out_dir, f"val_shard{k}.bin"), args.seed + 1))
    tw = max(1, args.workers)
    tper = args.train_tokens // tw
    for k in range(tw):
        p.append(("train", k, tw, tper, os.path.join(out_dir, f"train_shard{k}.bin"), args.seed))
    return p


# ---------------------------------------------------------------------------- worker mode
def run_worker(idx, out_dir):
    # reconstruct this shard's plan entry deterministically from the manifest of intent
    plan = json.load(open(os.path.join(out_dir, "_plan.json")))
    split, k, world, ntok, path, seed = plan[idx]
    try:
        import datasets as _d
        _d.config.STREAMING_READ_MAX_RETRIES = 100
        _d.config.STREAMING_READ_RETRY_INTERVAL = 10
    except Exception:
        pass
    from datasets import load_dataset
    from datasets.distributed import split_dataset_by_node

    tok = get_tokenizer()
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0

    if not os.path.exists(path) or os.path.getsize(path) != ntok * 4:
        np.memmap(path, dtype=np.uint32, mode="w+", shape=(ntok,)).flush()
    arr = np.memmap(path, dtype=np.uint32, mode="r+")
    n = int(frontier(path))                       # resume from where a prior attempt left off
    start_n, t0, reconnect = n, time.time(), 0
    next_log = n + 200_000_000
    while n < ntok and reconnect < 100000:
        try:
            ds = load_dataset("allenai/c4", "en", split=split, streaming=True)
            ds = ds.shuffle(seed=seed + reconnect * 7919 + n, buffer_size=10000)  # vary each (re)start
            if world > 1:
                ds = split_dataset_by_node(ds, rank=k, world_size=world)
            for ex in ds:
                ids = tok(ex["text"])["input_ids"]
                ids.append(eos)
                take = min(len(ids), ntok - n)
                arr[n:n + take] = np.asarray(ids[:take], dtype=np.uint32)
                n += take
                if n >= next_log:
                    r = (n - start_n) / max(1e-9, time.time() - t0)
                    print(f"[{split} w{k}] {n:,}/{ntok:,} ({r/1e3:.0f}k tok/s)", flush=True)
                    next_log += 200_000_000
                if n >= ntok:
                    break
            break
        except Exception as e:
            reconnect += 1
            arr.flush()
            print(f"[{split} w{k}] err#{reconnect} @{n:,}: {type(e).__name__}: {str(e)[:80]}", flush=True)
            time.sleep(5)
    arr.flush()
    print(f"[{split} w{k}] EXIT {n:,}/{ntok:,}", flush=True)
    sys.exit(0 if n >= ntok else 3)


# ---------------------------------------------------------------------------- driver mode
def run_driver(args):
    out_dir = os.path.abspath(args.out_dir)
    assert "c4_tokens_14b" not in out_dir, "refusing to write into the existing corpus"
    os.makedirs(out_dir, exist_ok=True)
    plan = plan_shards(args, out_dir)
    json.dump(plan, open(os.path.join(out_dir, "_plan.json"), "w"))
    tok = get_tokenizer()
    print(f"tokenizer {tok.__class__.__name__} vocab {tok.vocab_size}; {len(plan)} shards "
          f"(train x{args.workers}, val x{args.val_workers}); stall={args.stall}s", flush=True)

    procs, last_f, last_t = {}, {}, {}

    def launch(i):
        procs[i] = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", str(i), out_dir])
        last_f[i] = frontier(plan[i][4])
        last_t[i] = time.time()

    for i in range(len(plan)):
        if frontier(plan[i][4]) < plan[i][3]:
            launch(i)

    t0 = time.time()
    while True:
        done = 0
        total = target = 0
        for i, (split, k, world, ntok, path, seed) in enumerate(plan):
            f = frontier(path)
            total += min(f, ntok)
            target += ntok
            if f >= ntok:
                done += 1
                continue
            p = procs.get(i)
            if p is None or p.poll() is not None:            # exited but short -> relaunch
                launch(i)
            elif f > last_f[i]:                              # progressing
                last_f[i], last_t[i] = f, time.time()
            elif time.time() - last_t[i] > args.stall:       # stalled -> kill + relaunch
                print(f"[driver] shard {i} ({split} w{k}) STALLED at {f:,} -- restarting", flush=True)
                try:
                    p.kill()
                except Exception:
                    pass
                time.sleep(2)
                launch(i)
        rate = total / max(1e-9, time.time() - t0)
        print(f"[driver] {done}/{len(plan)} shards done | {total:,}/{target:,} tok "
              f"({rate/1e6:.2f}M tok/s, {time.time()-t0:.0f}s)", flush=True)
        if done == len(plan):
            break
        time.sleep(args.poll)

    manifest = {"train": [], "val": []}
    for split, k, world, ntok, path, seed in plan:
        cnt = min(frontier(path), ntok)
        manifest["val" if split == "validation" else "train"].append([path, cnt])
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=0)
    tr = sum(c for _, c in manifest["train"])
    va = sum(c for _, c in manifest["val"])
    print(f"stage1 done: train raw {tr:,} tok, val raw {va:,} tok -> {out_dir}/manifest.json", flush=True)


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        return run_worker(int(sys.argv[2]), sys.argv[3])
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-tokens", type=int, default=15_000_000_000)
    ap.add_argument("--val-tokens", type=int, default=100_000_000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--val-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--stall", type=int, default=600, help="restart a worker after this many idle seconds")
    run_driver(ap.parse_args())


if __name__ == "__main__":
    main()
