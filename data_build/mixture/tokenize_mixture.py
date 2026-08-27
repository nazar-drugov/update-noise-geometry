"""Tokenize the paper's pretraining mixture (arXiv:2509.02046 §3.1) into per-source raw uint32 bins.

Mixture weights come from the authors' own config (marin `experiments/datasets/dclm.py`):
    DCLM_MIXTURE_WEIGHTS = {"dclm_baseline": 3.8, "starcoderdata": 0.25, "proofpile_2": 0.055}
i.e. sampling proportional to each corpus's token count. ProofPile-2 is itself split proportionally
across its three sub-corpora (arxiv 29B / open-web-math 15B / algebraic-stack 11B).

Each source is tokenized to exactly its share of --total-tokens (x --margin). `assemble_mixture.py`
then interleaves the per-source bins at document granularity to produce the final training stream.

Robustness mirrors tokenize_new_c4.py: one independent subprocess per shard (no mp.Pool, which wedges
when a worker dies), resume-append from the shard's written frontier, and a driver that relaunches any
worker that exits early or stalls.

    python tokenize_mixture.py --out-dir <RAW> --total-tokens 24161187840 --sources dclm,proofpile
    python tokenize_mixture.py --worker <IDX> <RAW>    # internal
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
STEP = 8_000_000
PP2 = "hf://datasets/EleutherAI/proof-pile-2"

# key -> (weight fraction of the whole mixture, text field, n_workers, kind, loader spec)
#
# We deliberately do NOT use datasets.load_dataset() for any source. These repos have inconsistent
# column schemas across their shards (DCLM's `metadata`, StarCoder's `max_stars_count`, ProofPile's
# `meta`), and the streaming loader unifies schemas across files -> it blows up mid-run with
# "CastError: Couldn't cast ... struct<...>" only once it reaches a shard that disagrees. Instead we
# read the raw files and project out ONLY the text column, so no Arrow schema is ever built.
#
#   kind="jsonl_zst" -> zstd-decompress .jsonl.zst line by line, take one JSON field
#   kind="parquet"   -> pyarrow, reading a single column
#
# Files are shuffled per worker (seeded) and sharded round-robin, so each worker sees a different,
# representative slice. Sampling is by file, so a language/domain's share follows its byte share.
#
# top-level weights: 3.8 / 0.25 / 0.055, total 4.105
W_DCLM, W_STAR, W_PP2 = 3.8 / 4.105, 0.25 / 4.105, 0.055 / 4.105
DCLM_REPO, STAR_REPO, PP2_REPO = "mlfoundations/dclm-baseline-1.0", "bigcode/starcoderdata", "EleutherAI/proof-pile-2"
SOURCES = {
    "dclm_baseline": (W_DCLM, "text", 16, "jsonl_zst",
                      dict(pattern=f"datasets/{DCLM_REPO}/**/*.jsonl.zst", maxdepth=4)),
    "starcoderdata": (W_STAR, "content", 4, "parquet",
                      dict(pattern=f"datasets/{STAR_REPO}/**/*.parquet", maxdepth=3)),
    # ProofPile-2 split proportionally across its sub-corpora (29B / 15B / 11B of 55B)
    "pp2_arxiv": (W_PP2 * 29 / 55, "text", 2, "jsonl_zst",
                  dict(pattern=f"datasets/{PP2_REPO}/arxiv/train/*.jsonl.zst")),
    "pp2_openwebmath": (W_PP2 * 15 / 55, "text", 2, "jsonl_zst",
                        dict(pattern=f"datasets/{PP2_REPO}/open-web-math/train/*.jsonl.zst")),
    "pp2_algebraicstack": (W_PP2 * 11 / 55, "text", 2, "jsonl_zst",
                           dict(pattern=f"datasets/{PP2_REPO}/algebraic-stack/train/*.jsonl.zst")),
}
GROUPS = {"dclm": ["dclm_baseline"], "starcoder": ["starcoderdata"],
          "proofpile": ["pp2_arxiv", "pp2_openwebmath", "pp2_algebraicstack"]}


def _my_files(spec, k, world, seed):
    import random
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem(token=os.environ.get("HF_TOKEN"))
    kw = {"maxdepth": spec["maxdepth"]} if "maxdepth" in spec else {}
    files = sorted(fs.glob(spec["pattern"], **kw))
    if not files:
        raise RuntimeError(f"no files for {spec['pattern']}")
    random.Random(seed).shuffle(files)
    return fs, (files[k::world] if world > 1 else files)


def iter_texts_jsonl_zst(spec, field, k, world, seed):
    import io
    import json as _json
    import zstandard
    fs, mine = _my_files(spec, k, world, seed)
    dctx = zstandard.ZstdDecompressor()
    for fp in mine:
        with fs.open(fp, "rb") as raw, dctx.stream_reader(raw) as z:
            for line in io.TextIOWrapper(z, encoding="utf-8", errors="ignore"):
                line = line.strip()
                if not line:
                    continue
                try:
                    t = _json.loads(line).get(field)
                except Exception:
                    continue
                if t:
                    yield t


def iter_texts_parquet(spec, field, k, world, seed):
    import pyarrow.parquet as pq
    fs, mine = _my_files(spec, k, world, seed)
    for fp in mine:
        with fs.open(fp, "rb") as f:
            pf = pq.ParquetFile(f)
            if field not in pf.schema_arrow.names:
                continue
            for batch in pf.iter_batches(batch_size=256, columns=[field]):
                for t in batch.column(0).to_pylist():
                    if t:
                        yield t


def iter_texts(kind, spec, field, k, world, seed):
    fn = {"jsonl_zst": iter_texts_jsonl_zst, "parquet": iter_texts_parquet}[kind]
    return fn(spec, field, k, world, seed)


def get_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZER_ID)


def frontier(path):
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


def build_plan(args, out_dir):
    keys = []
    for g in args.sources.split(","):
        keys += GROUPS[g.strip()]
    plan = []
    for key in keys:
        w, field, nw, kind, spec = SOURCES[key]
        ntok_total = int(args.total_tokens * w * args.margin)
        per = ntok_total // nw
        for k in range(nw):
            plan.append([key, k, nw, per, os.path.join(out_dir, f"{key}_shard{k}.bin"),
                         args.seed, field, kind, spec])
    return plan


def run_worker(idx, out_dir):
    plan = json.load(open(os.path.join(out_dir, "_plan.json")))
    key, k, world, ntok, path, seed, field, kind, spec = plan[idx]
    try:
        import datasets as _d
        _d.config.STREAMING_READ_MAX_RETRIES = 100
        _d.config.STREAMING_READ_RETRY_INTERVAL = 10
    except Exception:
        pass

    tok = get_tokenizer()
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0

    if not os.path.exists(path) or os.path.getsize(path) != ntok * 4:
        np.memmap(path, dtype=np.uint32, mode="w+", shape=(ntok,)).flush()
    arr = np.memmap(path, dtype=np.uint32, mode="r+")
    n = int(frontier(path))
    start_n, t0, reconnect, passes = n, time.time(), 0, 0
    next_log = n + 100_000_000
    while n < ntok and reconnect < 100000 and passes < 50:
        try:
            for text in iter_texts(kind, spec, field, k, world, seed + reconnect * 7919 + passes * 104729 + n):
                ids = tok(text)["input_ids"]
                ids.append(eos)
                take = min(len(ids), ntok - n)
                arr[n:n + take] = np.asarray(ids[:take], dtype=np.uint32)
                n += take
                if n >= next_log:
                    r = (n - start_n) / max(1e-9, time.time() - t0)
                    print(f"[{key} w{k}] {n:,}/{ntok:,} ({r/1e3:.0f}k tok/s)", flush=True)
                    next_log += 100_000_000
                if n >= ntok:
                    break
            if n >= ntok:
                break
            # stream ended before the target: re-open with a fresh shuffle rather than exiting short
            # (exiting short makes the driver relaunch us forever). Overlap is removed at assembly.
            passes += 1
            arr.flush()
            print(f"[{key} w{k}] source exhausted at {n:,}/{ntok:,}; re-stream pass {passes}", flush=True)
        except Exception as e:
            reconnect += 1
            arr.flush()
            print(f"[{key} w{k}] err#{reconnect} @{n:,}: {type(e).__name__}: {str(e)[:90]}", flush=True)
            time.sleep(5)
    arr.flush()
    print(f"[{key} w{k}] EXIT {n:,}/{ntok:,}", flush=True)
    sys.exit(0 if n >= ntok else 3)


def run_driver(args):
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    plan = build_plan(args, out_dir)
    json.dump(plan, open(os.path.join(out_dir, "_plan.json"), "w"))
    get_tokenizer()
    tgt = sum(p[3] for p in plan)
    print(f"{len(plan)} shards over {len(set(p[0] for p in plan))} sources; "
          f"target {tgt:,} tok (margin {args.margin}); stall={args.stall}s", flush=True)
    for key in dict.fromkeys(p[0] for p in plan):
        s = sum(p[3] for p in plan if p[0] == key)
        print(f"  {key:22s} {s:>15,} tok  ({100*s/tgt:.2f}% of this build)", flush=True)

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
        done = total = target = 0
        for i, (key, k, world, ntok, path, seed, field, kind, spec) in enumerate(plan):
            f = frontier(path)
            total += min(f, ntok)
            target += ntok
            if f >= ntok:
                done += 1
                continue
            p = procs.get(i)
            if p is None or p.poll() is not None:
                launch(i)
            elif f > last_f[i]:
                last_f[i], last_t[i] = f, time.time()
            elif time.time() - last_t[i] > args.stall:
                print(f"[driver] shard {i} ({key} w{k}) STALLED at {f:,} -- restarting", flush=True)
                try:
                    p.kill()
                except Exception:
                    pass
                time.sleep(2)
                launch(i)
        rate = total / max(1e-9, time.time() - t0)
        print(f"[driver] {done}/{len(plan)} shards | {total:,}/{target:,} tok "
              f"({rate/1e6:.2f}M tok/s, {time.time()-t0:.0f}s)", flush=True)
        if done == len(plan):
            break
        time.sleep(args.poll)

    mpath = os.path.join(out_dir, "manifest.json")
    man = json.load(open(mpath)) if os.path.exists(mpath) else {}
    for key, k, world, ntok, path, seed, field, kind, spec in plan:
        man.setdefault(key, {})[path] = min(frontier(path), ntok)
    json.dump(man, open(mpath, "w"), indent=1)
    for key, d in man.items():
        print(f"done {key}: {sum(d.values()):,} tok", flush=True)
    print(f"stage1 done -> {mpath}", flush=True)


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        return run_worker(int(sys.argv[2]), sys.argv[3])
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--total-tokens", type=int, default=24_161_187_840)
    ap.add_argument("--margin", type=float, default=1.02)
    ap.add_argument("--sources", default="dclm,starcoder,proofpile")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--stall", type=int, default=900)
    run_driver(ap.parse_args())


if __name__ == "__main__":
    main()
