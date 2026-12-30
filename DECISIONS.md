# Research decisions

These are the changes we’re making to the experiments in Lucy’s [Update Noise Geometry](agents_context/Update%20Noise%20Geometry.pdf). The [plan](PLAN.md) lists when to save the model and how many batches to use.

## 001. Check whether Lucy’s findings appear in the first 100 steps

Lucy measured the models at the end of pretraining (pp. 1–2). We’ll train the 1.2B model with AdamW and pause after 100 steps. We’ll keep the original 2,000-step warmup and 23,042-step learning-rate schedule.

We’ll save checkpoints at steps 10 and 100 and run the [full measurement suite](PLAN.md#7-experiment-checklist-and-comparison-targets) on both, using held-out pretraining data and supervised fine-tuning (SFT) data. We’ll compare the two early checkpoints to see which of Lucy’s findings already appear during warmup.

## 002. Repeat the measurements throughout longer runs

Lucy reports results on SFT data at the end of pretraining (pp. 1–4). We want to see **when the differences appear, whether they last, and whether they depend on the data**.

For each longer run, we’ll save the model at the same steps. We currently plan to measure at steps 100, 500, 2,000, 5,761, 11,521, 17,282 and 23,042, using the measurement depth specified in the [checkpoint schedule](PLAN.md#4-engaging-pilot-and-checkpoint-retention). We’ll plot each result against training step.

We’ll make separate plots for SFT data and for examples from the pretraining sources that the model never trained on. We’ll reuse the same batches at every step so a change in the examples can’t explain a change in the results. The final SFT measurements give us the closest comparison with Lucy’s.

## 003. Keep a running average of squared gradients while Muon trains

AdamW keeps a running average of squared gradients for each weight. This is its **second moment**. Muon doesn’t need it, so Lucy estimated it afterward using a separate set of batches when she tested AdamW updates on a Muon-trained model (pp. 1, 5–6).

For every Muon and MuonRMS run, short or long, we’ll keep this average from the first step. For each weight, start at $v_0=0$. At step $t$, use the gradient $g_t$ after averaging across GPUs and clipping, before Muon changes it.

$$
v_t = 0.98v_{t-1} + 0.02g_t^2
$$

Muon still determines how the weights change. We’ll save the averages and step count with each checkpoint. The first 100-step AdamW run already saves these values.

At each Muon checkpoint, we’ll calculate AdamW updates twice on the same batches.

1. Use the average saved during training, divided by $1-0.98^t$ to account for starting at zero.
2. Repeat Lucy’s method by estimating the average from separate batches.

We’ll compare the results to see how much the choice of average affects which weights appear noisy. The saved average describes the gradients Muon actually saw. A separate AdamW run would have seen different gradients.

## 004. Test five batch sizes at steps 10 and 100

Lucy reports how many batches she measured, but the PDF doesn’t say how many sequences were in each batch. We want to see whether that choice changes our conclusions.

We’ll keep training at **256 sequences per step**. At each pilot checkpoint, we’ll hold the weights fixed and test **1, 4, 8, 16 and 32 sequences per batch** on each dataset separately.

For each size, we’ll use two separate sets of 50 batches. We’ll average the gradients in each batch, then calculate both proposed updates from that same average. We’ll keep AdamW’s saved second moment fixed across all five sizes.

We’ll check how batch size affects the signal-to-noise ratio, which weights fluctuate most, and how closely AdamW and Muon agree. We’ll review these results before choosing a batch size for later checkpoints.

## 005. Test two ways of averaging the loss at steps 10 and 100

Only assistant tokens count toward the SFT loss. Two equally long sequences can contain very different numbers of assistant tokens. Lucy’s PDF doesn’t specify how she weighted those sequences when measuring update noise.

At both pilot checkpoints, we’ll use the same SFT batches twice for each of the five batch sizes in decision 004.

| How we average the loss | Example with 100 assistant tokens in one sequence and 1,000 in the other |
|---|---|
| Give each sequence equal weight | Each sequence contributes 50% of the loss weight. |
| Give each assistant token equal weight | The first sequence gets 9.1% of the weight and the second gets 90.9%. |

We’ll check whether the choice changes the signal-to-noise ratio, the agreement between AdamW and Muon update directions, or which weights fluctuate most. We’ll choose how to average the loss for longer runs after comparing the results.

Both methods must agree when a batch contains one sequence or when every sequence has the same number of targets. The latter holds for our pretraining data, where every sequence has 4,096 targets.

## 006. Use only the corrected SNR estimate

Lucy defines the signal-to-noise ratio (SNR) on page 1. The PDF doesn’t say how she estimated it from a limited number of batches.

We’ll compute and report only the corrected SNR. Let $N$ be the number of independent batches, $u_b$ the update from batch $b$, and $\bar u$ the average update. First estimate the total noise variance.

$$
\hat V=\frac{1}{N-1}\sum_{b=1}^{N}\|u_b-\bar u\|^2
$$

The average update still contains some noise. We’ll subtract its estimated contribution, $\hat V/N$, from the squared length of the average update before dividing by the noise variance.

$$
\widehat{\mathrm{SNR}}=\frac{\|\bar u\|^2-\hat V/N}{\hat V}
$$

For example, with 50 batches the correction reduces the ratio by 0.02, regardless of how many sequences each batch contains. When the signal is weak, sampling noise can make the estimate negative. We’ll report those values as measured.

## 007. Measure update noise before and after normalization

At each checkpoint, we’ll measure noise on the same batches twice. We’ll use the original updates, then divide each batch’s update matrix by its own root mean square (RMS), as Lucy did for the histograms on page 3. This keeps each matrix’s update direction and removes variation in its size.

**Why size matters.** With a fixed second moment $V$, doubling the gradient $G$ doubles AdamW’s update $G/(\sqrt V+\epsilon)$. Muon’s update barely changes because its Newton–Schulz calculation first normalizes $G$. Comparing both versions shows which differences survive when we remove this effect.

**How to read the histograms.** For a matrix with $d$ entries, the normalized update $\tilde u$ has squared length $d$. Subtracting the squared length of its mean gives the total noise variance. Dividing by $d$ gives the average variance per coordinate.

$$
\frac{1}{d}\sum_{i=1}^{d}\operatorname{Var}(\tilde u_i)
=1-\frac{\|\mathbb E[\tilde u]\|^2}{d}
=\frac{1}{1+\operatorname{SNR}(\tilde u)}.
$$

At low SNR, normalization forces the average variance close to 1. Individual variances can still differ widely. We’ll compare how tightly they cluster around 1 and how far the tails extend for each optimizer.

## 008. Skip tests of whether noise is equally strong in every direction

We’ll skip the isotropy analysis on page 2, including the plot of covariance eigenvalues. We’ll focus on whether AdamW and Muon put noise in the same weights and directions. We’ll keep the comparisons of their top directions and measure how much variance those directions capture on fresh batches.

## 009. Check whether the same weights fluctuate most for AdamW and Muon

Lucy found almost zero correlation between the two lists of update variances on separate batches (pp. 2, 4). That leaves open whether the optimizers share fewer high-variance weights than we’d expect by chance.

Within each matrix, we’ll select the top 0.1%, 1%, 5%, 10% and 20% of weights by update variance. At each cutoff, we’ll measure what fraction of AdamW’s selected weights also appear in Muon’s list, using separate batches for each optimizer.

For example, two random lists that each contain 1% of the weights would share 1% of either list on average. We’ll also check whether each optimizer picks the same weights on fresh batches. If its own list changes substantially, a small overlap between optimizers is hard to interpret.
