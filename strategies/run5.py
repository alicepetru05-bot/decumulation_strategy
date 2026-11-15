"""Our strategy.

Weights: every asset gets a weight proportional to its expected real return divided by its
volatility ("return per unit of risk"). The expected return starts from the long-run
average and is updated every year with the returns seen so far in that scenario (see
strategies/simple_weights.py). Because trading costs 0.5%, we keep the portfolio we already
hold unless it is more than REBALANCE_THRESHOLD away from that target.

Withdrawal: every year we spread the wealth we have evenly over the years that are left,
keeping a small cushion EPS:
    rate = clip((1 - EPS) * wealth / years_left, 3%, 12%),   years_left = T - t
So we withdraw more when the wealth has grown and less when it has shrunk.
"""

import torch

from strategies.simple_weights import SimpleWeights

PRIOR_YEARS = 10.0  # the long-run averages count as this many years of observed returns
REBALANCE_THRESHOLD = 0.10  # only trade if we would trade more than this (0.10 = move 5% of the portfolio)
EPS = 0.05  # cushion: the fraction of the wealth that we do not plan to spend
WD_MIN, WD_MAX = 0.03, 0.12  # the bounds on the withdrawal rate (as in Config)


def withdrawal_rate(obs):
    """Spread (1 - EPS) of the current wealth evenly over the years that are left."""
    years_left = obs.n_years - obs.year  # n(t) = T - t
    return torch.clamp((1.0 - EPS) * obs.wealth / years_left, WD_MIN, WD_MAX)


class Strategy:
    def fit(self, train, cfg):
        self.allocator = SimpleWeights(prior_years=PRIOR_YEARS, rebalance_threshold=REBALANCE_THRESHOLD)
        self.allocator.fit(train)

        mean, vol = self.allocator.long_run_mean, self.allocator.volatility
        start = (mean.clamp(min=0.0) / vol) / (mean.clamp(min=0.0) / vol).sum()
        print("  long-run averages and starting weights:")
        for i, name in enumerate(train.asset_names):
            print(f"    {name:<18s} real return {mean[i].item():7.2%}, volatility {vol[i].item():7.2%}, "
                  f"weight {start[i].item():7.2%}")

    def act(self, obs):
        return self.allocator.weights(obs), withdrawal_rate(obs)
