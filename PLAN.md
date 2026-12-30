# Pretraining and measurement plan for update noise geometry

**Goal.** Train our own AdamW, Muon, and MuonRMS models on MIT Engaging. At matched points in training, measure how each model turns the same minibatch gradients into different proposed updates. Determine when the differences appear, whether they persist across independent batches, and whether they depend on the probe dataset.

**First milestone.** Train the 1.2B model with AdamW for 100 optimizer steps (104,857,600 target tokens), then pause. Run the full measurement suite at steps 10 and 100 on both held-out pretraining data and supervised fine-tuning (SFT) data. These are early warmup measurements. Review them before extending training or starting full-size Muon runs.

This is an independent replication. We can proceed with public code and rebuilt data. Exact sample IDs, original probe scripts, several estimator conventions, and Lucy's checkpoint files are unavailable. Record deviations alongside results. Treat the PDF numbers as comparison targets.

## 1. Scope and order of work

- [x] Pin [xyz-zy/sft-optimizer at 1005dbb](https://github.com/xyz-zy/sft-optimizer/tree/1005dbbad96ff4c88e555dfffee2cffb84f32a9c) as the base of this implementation branch.
- [ ] Verify Engaging access, data access, scratch capacity, GPU allocation and job limits. Build the environment and small real-data samples.
- [ ] Implement Slurm launchers, protected checkpoints and the first frozen probe. Test on a tiny model, then run a full-size pilot.
- [ ] Build and verify the full datasets once. Run the three training recipes with matched initialization and data order. Start with AdamW so native second-moment analysis can begin first.
- [ ] Run the full suite at both pilot checkpoints. For longer runs, follow the measurement schedule in section 4.
- [ ] Reproduce the comparisons listed in section 7, complete the Muon-PT and MuonRMS-PT analyses and answer the held-out top-$k$ question. Publish results locally as tables, figures and a comparison report.

The [research decision log](DECISIONS.md) explains the 100-step run, measurements throughout training, the running average of squared gradients during Muon training and the five batch sizes and two ways of averaging the loss we’ll test at both pilot checkpoints. Other sample sizes and the longer checkpoint schedule are proposals. We’ll revisit the Gaussianity and independence tests and the AdamW and Muon derivations later. Save the optimizer state for that work.

## 2. Matched pretraining runs

Use the repository's `llama_1p2b` model with 32 layers, width 1,536, MLP width 6,144, 24 attention heads and 24 KV heads. The 1.2B label counts non-embedding parameters. The full model has about 1.60B parameters. Use FP32 parameters and BF16 activations.

| Pretrained base | Explicit trainer arguments | Peak matrix LR | Warmup steps | Matrix weight decay |
|---|---|---:|---:|---:|
| AdamW-PT | `--optimizer adam --lr 2e-3` | 0.002 | 2,000 | 0.2 |
| Muon-PT | `--optimizer muon --muon-scale aspect --lr 8e-3` | 0.008 | 0 | 0.1 |
| MuonRMS-PT | `--optimizer muon --muon-scale rms --lr 2e-3` | 0.002 | 0 | 0.1 |

The paper's Muon uses RMS scaling. The PDF labels its original base Muon-PT and requests a MuonRMS-PT rerun. Use the plain Muon run as the working match for that first label and keep its identity provisional. These two training recipes differ in both scale and learning rate. Their comparison measures the combined effect. [Upstream naming](https://github.com/xyz-zy/sft-optimizer#read-this-first-muon-means-the-rms-matched-variant) · [1× launcher](https://github.com/xyz-zy/sft-optimizer/blob/1005dbbad96ff4c88e555dfffee2cffb84f32a9c/pretrain/run_1p2b.sh) · [Paper, Appendix A](https://arxiv.org/html/2610.22650v2#A1)

- **Shared settings.** Train for 23,042 optimizer steps at 256 sequences × 4,096 target tokens per step. This is 24,161,288,192 tokens per run and about 72.48B across all three. Use global gradient-norm clipping at 2.0 and linear decay to zero after warmup.
- **AdamW.** Use betas (0.9, 0.98) and epsilon 1e-10.
- **Both Muon runs.** Use Nesterov momentum 0.98 and five Newton–Schulz iterations with epsilon 1e-5 on the seven transformer matrices per layer. Use AdamW on embeddings, output head and norms with LR 0.0012, betas (0.8, 0.98), epsilon 1e-15 and weight decay 0.1.
- **Save AdamW’s second moment during Muon training.** From step 1 of every Muon and MuonRMS run, keep one FP32 running average of squared gradients per tracked weight. Use the gradient after averaging across GPUs and clipping, before Muon applies momentum. Save and restore the averages and step counts. This adds about 4.83 GB per model copy and full checkpoint, regardless of run length. AdamW already saves these values.

  Add this option to the regular Muon code. The [existing implementation](https://github.com/xyz-zy/sft-optimizer/blob/1005dbbad96ff4c88e555dfffee2cffb84f32a9c/pretrain/optimizers.py#L735-L753) stores two extra buffers, ignores the requested scaling rule and defaults to [2,000 warmup steps](https://github.com/xyz-zy/sft-optimizer/blob/1005dbbad96ff4c88e555dfffee2cffb84f32a9c/pretrain/train.py#L275-L279). For both scaling rules, verify that turning tracking on leaves learning rates, weights and Muon state unchanged. Recalculate the averages from recorded gradients and check that they match, including after a restart.
- **Pairing.** Start with model seed 0 and data seed 0 for each run. Verify initial weight checksums and the first global batch IDs across runs. Keep worker count, microbatch size and data assignment fixed for comparison and resume. Record any differences. One matched seed gives a comparison of these runs. Estimate variability across training seeds only after adding independent repeats.

## 3. Data preparation

Build under a configurable `MUON_DATA` root. Store source revisions, shard lists, tokenizer revision, seeds, token counts, document hashes and output checksums in a manifest. Use one pinned Llama-3 tokenizer and verify special tokens across all builders.

| Dataset | Purpose | Build and verification |
|---|---|---|
| Pretraining mix | The shared training stream | Use `data_build/mixture/` to tokenize DCLM-baseline, StarCoderData and ProofPile-2. Target token shares of 92.57%, 6.09% and 1.34%. Assemble, deduplicate and verify `mix_tokens_24b/tokens_train.bin`. Log actual shares and any end-of-stream wrap. |
| Held-out pretraining mix | In-distribution noise probe | Reserve enough additional documents from the same sources for about 100M tokens. Exclude training document hashes, verify zero overlap, and retain source IDs. Adapt the upstream held-out builder to use our raw shards and exclusions. Its wrapper assumes earlier runs. |
| C4-English validation | Pretraining loss and perplexity | Build a fixed 50M-token validation file at `c4_tokens_24b/tokens_val.bin`. Adapt the validation path for a clean build because the upstream C4 wrapper expects an older 14B corpus. Record the split and deduplication rules. |
| Tulu-3 SFT | Reproduce the PDF's post-training-data probes | Use `sft_1p2b/tokenize_tulu.py` on `allenai/tulu-3-sft-mixture`. Pack to 4,096 tokens, reserve the upstream first 2,000 validation conversations, and sample the probe from the packed training split. Check tokens, labels, document IDs and loss masks by decoding examples. |

Verify access to StarCoderData and all other sources early. Reuse the repository's Python builders from their checked-out paths. Its LSF shell wrappers assume a scratch layout and separate tokenization and assembly steps. A new C4 sample or rebuilt training mix may shift the validation numbers.

For each probe distribution, freeze a deterministic list of sequence IDs, their minibatch grouping and a checksum. Reuse it across checkpoints and training runs. Keep separate lists for the two distributions. The pretraining probe uses all next-token targets. The SFT probe uses assistant-only loss, including end-of-turn tokens, with plain causal packing (`--pack-mask 0`) as the initial convention. Report supervised tokens per batch. Differences between distributions can reflect masking and packing as well as text content.

## 4. Engaging pilot and checkpoint retention

Use Slurm for compute. Configure account, partition, GPU type and count, memory, wall time and storage after checking the actual allocation. Adapt the upstream single-node `torchrun` command to Engaging. The upstream reference is eight H100s with two sequences per GPU per microbatch and 16 accumulation steps. Maintain `GPU count × microbatch × accumulation = 256`. [MIT Engaging](https://orcd-docs.mit.edu/orcd-systems/)

1. **Environment.** Start with Python 3.11 and `requirements-1p2b.txt`. Verify PyTorch/CUDA, IBM FMS, data readers and distributed communication on an allocated node. Capture the working package versions.
2. **Small test.** Exercise all three optimizers on a reduced model. Check the update against the upstream optimizer on copied tensors. Verify all real-data masks and that the probe leaves weights and optimizer state unchanged. Resume from 10 and compare through 20 with an uninterrupted run. Check batch IDs, LR, optimizer counters, loss and weights within recorded numerical tolerances.
3. **Full-size pilot.** Run AdamW only. Keep `--total-steps 23042 --warmup 2000`, save initialization and add step 10 to the protected saves below. Implement a separate stop after all ranks finish the step-100 checkpoint. The 100th update uses LR 0.0001. For a resumable run, use the finalized training file from step 1. If only a small sample is ready, keep that pilot separate and restart on the final file. Run the full suite on both distributions at steps 10 and 100, using the same probe batches at both checkpoints.
4. **Budget.** Measure steady-state tokens/s, peak GPU memory, checkpoint write/read time, validation time and peak probe scratch use. Estimate training GPU-hours as GPU count × target tokens ÷ aggregate tokens/s ÷ 3,600, then add evaluation, checkpoint and probe costs. Verify the budget and wall-time restart strategy before scheduling the full runs.

| Completed steps | Retain | Measurement depth on both datasets |
|---|---|---|
| 0 | Shared initial weights and seed | Weight and raw-gradient baseline. Label any AdamW denominator here as reconstructed. |
| 10 and 100 (AdamW pilot) | Full model and optimizer checkpoints | Full suite with 500-batch samples, plus the batch-size and loss-averaging comparisons |
| 100 (Muon and MuonRMS), 500, 5,761, 17,282 | Full model and optimizer checkpoints | Sequence cosine, SNR, mean direction, variance alignment, overlap of high-variance weights and histograms with fixed sequences and 50-batch sets |
| 2,000, 11,521, 23,042 | Full model and optimizer checkpoints | Full suite with 500-batch samples, including the lightweight comparisons |

Add a step-0 save before the training loop. Use `--ckpt-at 10,100,500,2000,5761,11521,17282,23042` for the AdamW run and `--ckpt-at 100,500,2000,5761,11521,17282,23042` for the Muon and MuonRMS runs. Keep periodic recovery checkpoints every 1,000 steps with rolling retention. Save optimizer groups, parameter-name mapping, scheduler state, data positions, RNG state and resolved config. Verify the restored mapping before reading moments. Use distinct directories per recipe and seed. Resume only from a completed, compatible checkpoint.

## 5. Measurements during training

| Cadence | Measurements |
|---|---|
| Each optimizer step | Tokens seen, training loss, LR per group, logit entropy, pre-clip global gradient norm, clipping factor, throughput and non-finite values. Aggregate training loss over workers. |
| Every 25 steps | Reuse `pretrain/metrics.py` for matrix Frobenius norms and stable ranks of weights, pre-clip gradients and optimizer directions. Record actual parameter displacement over that step and its ratio to the pre-step weight norm, including LR and decay. |
| Every 1,000 steps and at the end | Full C4-English validation loss and perplexity. Align logs and checkpoints by completed step and tokens seen. |
| Each retained checkpoint | Compute displacement from initialization per matrix. Run the probes below in a separate job on the saved state. |

## 6. Frozen-checkpoint protocol

Apply the probes to each pretrained base at the measurement depth in section 4. Keep the **pretraining optimizer** and the **proposed update rule** as distinct result fields. Run the model with gradients enabled and fixed parameters. Clear gradients between observations. Never advance the training optimizer or data stream in a probe.

### Batch sets

- **Single sequences.** Start with 128 distinct sequences per dataset, one gradient per sequence. Save individual cosine values. The PDF omits the original count.
- **Batch sizes at steps 10 and 100.** At each pilot checkpoint, freeze the AdamW model and its saved second moment. For each dataset, randomly select 3,200 distinct sequences. Split them into sets A and B of 1,600 sequences each, with no shared documents between sets. Within each set, form 50 groups of 32 sequences. Save the order and use the first 1, 4, 8, 16 and 32 sequences of each group to form five batches. This gives 50 batches per set at each size. Reuse these groups at both checkpoints. Results across sizes share examples, so compare them as paired measurements.
- **Two ways to average the SFT loss.** At every size, use identical sequences and loss masks for both methods. Count the valid prediction targets $T_i$ in each sequence after shifting the labels. Replace any sequence with zero targets before fixing the groups. Compute $G_i$, the gradient of the mean loss over those targets, once per sequence. For each batch of $B$ sequences, give each sequence equal weight with $G_{\rm seq}=\sum_i G_i/B$, and each supervised token equal weight with $G_{\rm token}=\sum_i T_i G_i/\sum_i T_i$. Accumulate both sums as sequences arrive. Combine sums and counts across GPUs before dividing if the batch spans GPUs.
- **Checks.** Apply AdamW and Muon separately to each averaged gradient. Use the same saved AdamW second moment for both methods. On a small batch with unequal target counts, compare each gradient against backpropagation through the corresponding loss. Verify agreement between methods within numerical tolerance at $B=1$ and for equal target counts. Once verified, report one result for the fixed-length pretraining batches, where all sequences have 4,096 targets.
- **How to compare results.** At each size, report both SFT results side by side for SNR, update cosine, variance histograms and the A/B variance correlations in section 7. Record the weighting method and target counts. Compare sizes within each method. Choose the batch size and weighting for later checkpoints after reviewing the results. Training stays at 256 sequences per step.
- **A and B.** Use two disjoint sets of 500 minibatches for full probes. Use the first 50 of each for lightweight probes and sample-size comparisons. Same-batch comparisons pair identical observations. Disjoint comparisons swap A and B and report both directions.
- **C.** Reserve 500 minibatches for second-moment calibration, separate from A and B. Use the same first 50 calibration batches at every checkpoint for the lightweight trajectory and the PDF's 50-batch control. For that control, order the combined panel as A50, B50, C50 so calibration occupies indices `[100:150)`. At full-suite checkpoints, also calculate the second moment using all 500 batches in C. Record calibration size. Check overlap by source document as well as sequence ID.

### Gradient and update definitions

For every minibatch compute one raw gradient $G$ per matrix before clipping. Use the same gradient for both proposed directions. Track Q, K, V, O, up, gate and down across all 32 layers, giving 224 matrices. Record zero-based indices and exact module names. Start plots at layer index 16 and verify the original numbering if the probe script becomes available.

| Quantity | Working definition |
|---|---|
| Raw gradient | $G$ from the frozen model and the selected loss mask |
| AdamW direction | $A=G/(\sqrt{V}+10^{-10})$, elementwise, holding $V$ fixed across probe batches |
| Native $V$ | Read the saved AdamW matrix state `v` and step. Use bias correction $v/(1-\beta_2^t)$. Record the convention, especially at early steps. |
| $V$ saved during Muon training | For Muon and MuonRMS start at $v_0=0$ and update each weight’s average using $v_t=0.98v_{t-1}+0.02G_t^2$. At each checkpoint use $V=v_t/(1-0.98^t)$ for both datasets. Repeat the measurements with Lucy’s estimate below to see how much the results change. |
| Reconstructed $V$ | Average $G^2$ elementwise over C for that checkpoint and dataset. Use on both Muon bases and as a matched control on AdamW-PT. |
| Muon direction | $M=\mathrm{NS}_5(G)$ using the upstream Newton–Schulz function. Log the scaling convention. Also evaluate aspect and RMS scaling where relative matrix scales matter. |

The primary frozen probe omits momentum, LR, decay and clipping. Verify that every method sees the same gradient and that reordering batches leaves per-batch results unchanged. Compare to the real training step separately.

**Original and normalized updates.** Follow [decision 007](DECISIONS.md#007-measure-update-noise-before-and-after-normalization) at every checkpoint on both datasets. Record each batch’s original update magnitude $r=\|U\|_F/\sqrt{mn}$ for each $m\times n$ matrix. Use the same batches to run each scheduled noise measurement on both $U$ and $U/r$. Normalize before computing means or centering across batches. Report corrected SNR, coordinate variances, histograms, variance correlations, subspace overlap and held-out variance capture separately for each version. Count zero-norm updates and flag undefined results.

## 7. Experiment checklist and comparison targets

Use the [eight-page research notes](agents_context/Update%20Noise%20Geometry.pdf) as the reference. Entries below are planned analyses. The comparison targets are transcribed from the notes. The reported ± values are across-sequence standard deviations. Compare them to the SFT endpoint first. Show the held-out pretraining results separately.

| PDF | Measurement | Output and reference |
|---|---|---|
| p. 1 | Single-sequence AdamW–Muon cosine | Mean, standard deviation, min and max. AdamW-PT **0.394 ± 0.060** (0.209–0.486), Muon-PT **0.391 ± 0.028** (0.285–0.432). Report flattened cosine across tracked matrices and per-matrix cosines separately. |
| p. 1 | Update signal-to-noise ratio (SNR) and across-batch direction agreement | For AdamW and Muon respectively, AdamW-PT **0.0039 / 0.0029**, Muon-PT **0.0077 / 0.0031**. Report signal power, total noise variance and within-rule pairwise cosine. Include raw gradients as a control. |
| pp. 2, 4 | Coordinate variance reproducibility and cross-optimizer agreement | Report raw, null and excess cosine, Pearson and Spearman for A/B within each rule and across rules on same and disjoint batches. Compare N=50 and 500. Pearson references in that order are **0.718, 0.921, 0.119, 0.006** on AdamW-PT and **0.348, 0.907, 0.151, 0.012** on Muon-PT. At N=50, the AdamW-PT Pearson references are **0.334** for AdamW A/B, **0.693** for Muon A/B and **0.004** for AdamW A vs. Muon B. |
| Extension to pp. 2, 4 | Overlap of high-variance weights | Whenever we measure coordinate variance on A and B, plot the overlap against the fraction of weights selected. Show the random baseline and each optimizer’s own repeatability on both datasets, before and after RMS normalization. |
| pp. 3, 5, 7 | Per-coordinate variance histograms | For each of the seven layer-16 matrices plot density of log10 variance, logarithmic density axis, shared bins and median markers. Produce AdamW vs. Muon, then add raw gradients. Save zero-variance counts separately. |
| pp. 3–4 | Flattened covariance subspace alignment | Compare shared and disjoint batches, plus both within-rule A/B controls. Report medians over 224 matrices and individual results. At k=1 the PDF gives **0.5108, 0.00209, 0.0562, 0.00101** in that order. Verify the original overlap definition if available. |
| p. 4 | **Variance captured in another optimizer's top-k subspace (TODO)** | Plot AdamW directions capturing Muon noise and the reverse, with held-out self-capture and a random-subspace baseline. Protocol below. |
| pp. 5–6 | Mean-update direction and second-moment controls | Compare cold means from two 50-batch sets, within and across optimizers. Compare native and C50 reconstruction on AdamW-PT and C50 reconstruction on Muon-PT. Native AdamW-PT same/disjoint cross-rule cosine **0.688 / 0.045**. |
| p. 6 | Raw gradient vs. update variance patterns | Reproduce raw-gradient A/B, raw-gradient vs. AdamW, and raw-gradient vs. Muon by matrix type. Report Pearson and rank correlation, with the original table's exact aggregation marked unresolved. |
| pp. 5–6 | AdaMuon exploratory control | Recreate the three self-reproducibility rows and same/disjoint comparisons with AdamW and Muon. AdaMuon A/B Pearson reference **0.562**. The update definition is missing. Identify it before claiming replication. Keep any independently specified variant clearly labeled. |

**Scope.** Skip the page 2 eigenspectrum plot and isotropy tests. Keep the top-$k$ comparisons to measure how much the optimizers share the same high-variance directions.

**Two checkpoint TODOs.** Complete the listed N=500 analyses for Muon-PT (p. 4), including the missing plots and overlap controls. Repeat the full suite on MuonRMS-PT (p. 1). Do not assign a published target to cells that the notes leave blank.

### Estimators and interpretation

Flatten each matrix only after applying its update rule. Center each method on its own sample mean. Compute per-matrix results first. Keep concatenated-vector statistics separate from medians over matrices. Include dataset, matrix, step, sample set, normalization and second-moment source in every comparison.

- **SNR.** Follow [decision 006](DECISIONS.md#006-use-only-the-corrected-snr-estimate). For $N$ independent batches, compute $\hat V=\sum_b\|u_b-\bar u\|^2/(N-1)$ and corrected signal power $\hat S=\|\bar u\|^2-\hat V/N$. Compute and report only $\widehat{\mathrm{SNR}}=\hat S/\hat V$. Record $N$, $\hat S$ and $\hat V$. Keep negative estimates visible. Mark SNR undefined if $N<2$ or $\hat V=0$. Use $\bar u_A^\top\bar u_B$ as a separate check on signal power.
- **Variance-vector alignment.** For variance vectors $a,m$ matched by coordinate within a matrix of dimension $d$, use a uniform coordinate shuffle as the working null. Its expected cosine is $d\bar a\bar m/(\|a\|\|m\|)$. Excess equals observed minus null. Near-zero correlation alone cannot establish that the noisiest coordinates are disjoint.
- **Overlap of high-variance weights (decision 009).** In a matrix of $d$ weights, let $S_{X,A}(k)$ contain the $k$ weights with the largest update variances for optimizer $X$ on set A. Select $k=\lceil pd\rceil$ for $p$ equal to 0.1%, 1%, 5%, 10% and 20%. Break ties randomly with independent recorded seeds. Flag constant variance lists as unrankable.

  $$O(k)=\frac{|S_{\mathrm{AdamW},A}(k)\cap S_{\mathrm{Muon},B}(k)|}{k}$$

  Swap A and B and repeat. Also compare A against B for each optimizer separately. Report the shared count, overlap fraction and difference from $k/d$, the expected overlap for two independent uniform selections. Repeat on fresh batch sets to check uncertainty before concluding that overlap is below chance. Reserve “disjoint” for lists with no shared weights.
- **Subspace overlap.** With orthonormal leading bases $Q_{A,k},Q_{M,k}$ for AdamW and Muon, use $\|Q_{A,k}^{\top}Q_{M,k}\|_F^2/k$ as the working measure. A centered 500-batch matrix has rank at most 499. Report numerical rank and unresolved eigenvalue ties.
- **Held-out variance capture.** Fit $Q_{A,k}$ to centered AdamW updates on set A. Take Muon updates on set B and subtract their own B mean to obtain $e_b$. Compute

$$
F_{\mathrm{AdamW}\to\mathrm{Muon}}(k)
=\frac{\sum_b\|Q_{A,k}^{\top} e_b\|^2}
       {\sum_b\|e_b\|^2}.
$$

Repeat with the rules reversed, each rule on itself, and A/B swapped. Report shared-batch values alongside held-out values. Compare with $k/d$, the expected fraction for a uniformly random k-dimensional subspace. Save the full available curve and tabulate $k=1,2,5,10,20,50,100,200,499$ up to the available rank. Report absolute fractions and enrichment over random.

### Storage and numerical checks

One FP32 collection of 500 gradients across 224 matrices is about **2.42 TB**. Estimate scratch and I/O before scaling. Stream means, coordinate variances and cosine summaries. For subspace overlap and variance capture, use bounded, temporary matrix shards. For example, two 500-batch sets of one layer's seven raw gradient matrices take about 151 GB at FP32. Regenerate proposed directions from these gradients and the fixed state. Accumulate sample Gram matrices $XX^\top$ and cross-products $XY^\top$ in coordinate chunks, where rows are centered batch vectors. Recover projection energies and overlaps from these small matrices. If scratch limits require multiple passes, replay the fixed batch lists with different matrix groups. Benchmark the cost in the pilot.

Check against explicit covariance and eigendecomposition on small arrays. Include aligned and orthogonal noise, equal diagonal variances with strong correlation, zero variance and rank deficiency. Verify that eigenvalues sum to total variance, projection fractions are monotonic within numerical tolerance, and a paired observation gives identical raw gradients for both update rules. Cache sufficient statistics and remove temporary shards only after verifying the output.

## 8. Implementation deliverables and completion criteria

| Work item | Done when |
|---|---|
| Engaging launchers and manifests | Slurm jobs prepare data, train, resume and probe with recorded code, environment, seeds, data and resource settings. A restart cannot mix runs or double-count batches. |
| Checkpoint and gradient inspection | One frozen entry point loads the correct optimizer state by parameter, uses the shared model and loaders, and produces repeatable paired observations. A short resumed run agrees with the uninterrupted pilot. |
| Measurement and plotting code | A small reference example and streamed implementation agree. Each table and figure regenerates from saved outputs with sample counts, units and conventions. |
| Three runs and matched probes | Verify all retained checkpoints, both distributions, the 224 matrix names and both sample sets. Report training progress, probe costs and missing or invalid observations. |
| Research report | Plot metrics separately by dataset against training step and record the corresponding token counts. Compare final SFT results with the PDF row by row. Give paired batch uncertainty where estimable, repeat selected analyses on fresh lists, and distinguish batch variability from seed variability. Explain discrepancies and list unresolved comparisons. |

**Open method details.** Preserve independent defaults in versioned run configs. The original sequence selection, batch size, clipping, centering, calibration, matrix aggregation, null and overlap conventions, and AdaMuon definition need confirmation for exact numerical matching. If the original scripts become available, check them against these choices and rerun affected measurements with a new config ID.
