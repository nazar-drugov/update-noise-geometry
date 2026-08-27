"""Linear warmup -> linear decay-to-zero LR schedule (paper: linear schedule, eta_min=0).

Applied to every param group across all optimizers; each group's LR is scaled relative to
its ``base_lr``. AdamW uses 2000 warmup steps, Muon uses 0 (paper Tables 160 / 172); for
short proof runs the warmup is passed in scaled to the total step count.
"""
from __future__ import annotations


class LinearWarmupLinearDecay:
    def __init__(self, optims, warmup_steps: int, total_steps: int):
        self.optims = optims
        self.warmup = max(0, int(warmup_steps))
        self.total = int(total_steps)
        self.step_num = 0
        self.set_lr(0)  # apply factor for step 0

    def factor(self, step: int) -> float:
        if self.warmup > 0 and step < self.warmup:
            return (step + 1) / self.warmup
        # linear decay from 1.0 at end-of-warmup down to 0.0 at total_steps
        denom = max(1, self.total - self.warmup)
        frac = (step - self.warmup) / denom
        return max(0.0, 1.0 - frac)

    def set_lr(self, step: int):
        f = self.factor(step)
        for opt in self.optims:
            for group in opt.param_groups:
                group["lr"] = group["base_lr"] * f

    def step(self):
        self.step_num += 1
        self.set_lr(self.step_num)

    def current_lrs(self) -> dict[str, float]:
        """name -> current lr, for logging (lr/matrix, lr/scalar)."""
        lrs = {}
        for opt in self.optims:
            for group in opt.param_groups:
                lrs[group.get("name", "group")] = group["lr"]
        return lrs
