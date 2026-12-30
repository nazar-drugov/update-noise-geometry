# Optimizer mismatch between pretraining and post-training
---

## Read this first: "Muon" means the RMS-matched variant

The paper's **Muon** (Algorithm 2, `0.2·√max(m,n)` update scaling, from Moonlight arXiv:2502.16982)
is called **`muon_rms`** in this code: `--muon-scale rms` in `pretrain/train.py`, `muonrms` as an SFT
optimizer code, `MuonRMS-PT` in the results tables, `muon_rms_2e-3` as a checkpoint directory.

The bare `--optimizer muon` selects a **different** variant — aspect-ratio scaling `√max(1,m/n)`, from
Wen et al. — which is *not* what the paper's 1× tables report. The two differ by ~8× in update
magnitude and are not a global rescale, so they need different learning rates. Getting this wrong is
the single easiest way to fail to reproduce the numbers.

`sft_openweight/muon_moonlight.py` implements only the RMS-matched form, so no such ambiguity exists
on that side.

## Layout

| Directory | Produces |
|---|---|
| `pretrain/` | the 1.2B Llama-3 base models — AdamW, Muon, and the coin-flip mixtures — at 1× and 8× Chinchilla. **Table 4** |
| `sft_1p2b/` | SFT and continued-pretraining of those models, and the six-benchmark eval harness. **Figures 1–4, Tables 1, 5, 6** |
| `sft_openweight/` | AdamW-vs-Muon SFT of Qwen2.5-7B, Qwen3-4B/8B/14B and Llama-2-7B. **Tables 2, 3, 7** |
| `data_build/` | building the pretraining corpora and the C4-EN / held-out validation sets |

## Environments

Two are required, and the split is real rather than incidental: the 1.2B stack is built on `ibm-fms`,
the open-weight stack on HuggingFace + FSDP2 + `flash-attn`.

```bash
pip install -r requirements-1p2b.txt        # pretrain/ and sft_1p2b/
pip install -r requirements-openweight.txt  # sft_openweight/
```

## Pointing the code at your data

No script embeds a data path. Three environment variables configure everything:

```bash
export MUON_DATA=/path/to/data    # required: corpora, checkpoints, run logs, eval outputs
export MUON_BIN=/path/to/env/bin  # optional: dir holding python/torchrun; defaults to the active python
export LSF_GROUP=your_lsf_group   # only for the bsub submit scripts (#BSUB -G)
```

`MUON_DATA` has no default — a script run without it stops immediately with a message naming the
variable, rather than failing later against a path that does not exist. `MUON_BIN` falls back to the
directory of whichever `python` is on `PATH`, which is correct inside an activated conda env; the
scripts check that `python`/`torchrun` is actually there and stop with a clear error if not.

Base model weights default to their HuggingFace hub ids (`Qwen/Qwen2.5-7B`,
`meta-llama/Llama-2-7b-hf`). Override with `--model` or `TOKENIZER_ID` to use a local copy.


## Update noise geometry research

This branch contains the research plan and experiment decisions for the AdamW and Muon update-noise comparison.

- [Research plan](PLAN.md)
- [Decision log](DECISIONS.md)
- [Research notes and project context](agents_context/)
