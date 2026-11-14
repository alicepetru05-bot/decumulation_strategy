"""Wealth-based withdrawals ("divide what is left by the years left") with Bengen's fixed allocation.

Approach
--------
Allocation: fixed, as in Bengen: 50% US equity and 50% US Treasury 5Y, rebalanced every year.

Withdrawal: every year, spend the remaining wealth evenly over the remaining years:

    n(t)    = T - t                                  years left, including this one
    rate(t) = (1 - EPS) * W(t) / n(t)

Two safeguards:
  - the buffer (1 - EPS): in the last year n = 1, so W/n = W; the simulator counts
    "wealth - rate <= 0" as ruin and charges the rebalancing cost first, so we keep a small buffer;
  - clip to [3%, 12%] of the initial capital (the simulator clips to this range as well).

So:  rate(t) = clip( (1 - EPS) * W(t) / n(t), 0.03, 0.12 )

No parameters are learned: fit only stores the config. No other files were changed.
"""
import torch

from utils import DTYPE

EPS = 0.01  # buffer: never withdraw more than 99% of current wealth

# Bengen allocation, in the order of obs.asset_names:
# US equity, EM equity, US REIT, US Treasury 5Y, US Treasury 30Y, US TIPS 10Y, Cash
WEIGHTS = torch.tensor([0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0], dtype=DTYPE)


class Strategy:
    def fit(self, train, cfg):
        self.cfg = cfg  # nothing to learn yet

    def act(self, obs):
        years_left = obs.n_years - obs.year  # n(t) = T - t, at least 1
        rate = (1 - EPS) * obs.wealth / years_left  # spread (1-EPS) of what is left evenly over the years left
        rate = torch.clamp(rate, self.cfg.wd_min, self.cfg.wd_max)  # clip to [3%, 12%]
        return WEIGHTS, rate
