"""Simple portfolio weights from the returns seen so far.

The rule in words
-----------------
1. For every asset, estimate what it earns per year (after inflation). We start from its
   long-run average on the train scenarios and update it every year with the returns seen
   so far in the scenario. The long-run average counts as ``prior_years`` years of data.
2. Give every asset a score: expected return divided by volatility ("how much it earns per
   unit of risk"). Assets with a negative expected return get score 0.
3. The weights are the scores, rescaled so that they sum to 1.
4. Trading costs 0.5%, so we keep the portfolio we already hold unless we would have to
   trade more than ``rebalance_threshold`` (0.10 = move 5% of the portfolio).

In formulas, in year t:

    expected_i = (prior_years * long_run_mean_i + sum of asset i's past real returns) / (prior_years + t)
    score_i    = max(expected_i, 0) / volatility_i
    weight_i   = score_i / sum of all scores
"""

import torch


def real_returns(returns, inflation):
    """Nominal asset returns (..., A) and inflation (...) -> returns corrected for inflation."""
    return (1.0 + returns) / (1.0 + inflation).unsqueeze(-1) - 1.0


class SimpleWeights:
    def __init__(self, prior_years=10.0, rebalance_threshold=0.10):
        self.prior_years = prior_years  # how many years of data the long-run averages are worth
        self.rebalance_threshold = rebalance_threshold  # trade only if we would trade more than this (0 = always)

    def fit(self, train):
        """Long-run average real return and volatility of every asset, over all train years and scenarios."""
        r = real_returns(train.returns, train.inflation).reshape(-1, train.n_assets)  # (T*N, A)
        self.long_run_mean = r.mean(dim=0)
        self.volatility = r.std(dim=0)

    def target_weights(self, obs):
        """The portfolio we would like to hold this year (N, A), ignoring trading costs."""
        n, t = obs.wealth.shape[0], obs.year
        past = real_returns(obs.return_history, obs.inflation_history).sum(dim=0)  # (N, A); zeros in year 0
        expected = (self.prior_years * self.long_run_mean + past) / (self.prior_years + t)

        scores = expected.clamp(min=0.0) / self.volatility
        total = scores.sum(dim=1, keepdim=True)
        cash_only = torch.zeros_like(scores)
        cash_only[:, obs.asset_names.index("Cash")] = 1.0  # if nothing is expected to earn money, hold cash
        return torch.where(total > 0, scores / total.clamp(min=1e-12), cash_only).expand(n, -1)

    def weights(self, obs):
        """Portfolio weights (N, A) for this year: the target, or what we already hold if that is close enough."""
        target = self.target_weights(obs)
        if obs.holdings is None:  # first year: the first investment is free
            return target
        to_trade = (target - obs.holdings).abs().sum(dim=1, keepdim=True)  # what the simulator charges 0.5% on
        return torch.where(to_trade > self.rebalance_threshold, target, obs.holdings)