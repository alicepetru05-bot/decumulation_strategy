"""Strategy 3: alpha-driven allocation + "divide what is left by the years left" withdrawals.
 
Allocation
----------
Two fixed portfolios:
    RISKY = 80% stocks, 20% bonds
    SAFE  = 20% stocks, 80% bonds
with stocks = US equity, and bonds = half US Treasury 5Y, half US TIPS 10Y (no cash: after
inflation, cash loses value in the low-rate validation scenarios).
 
The mix depends only on alpha, the weight the score J = alpha * norm_wd - (1 - alpha) * ruin_prob
puts on withdrawals versus ruin:
    weights = alpha * RISKY + (1 - alpha) * SAFE
    => stock share = 0.2 + 0.6 * alpha
The more you care about withdrawals (high alpha), the more risk you take; the more you care
about never running out (low alpha), the safer the portfolio. Same weights every year.
 
Withdrawal (unchanged from strategies/run.py)
---------------------------------------------
    n = T - t (years left);   rate = min( max( min(W/n, 0.99 W), 0.03 ), 0.12 )
 
Nothing is fitted: alpha is taken from cfg.alpha (0.25 by default) unless given explicitly.
"""
 
import torch
 
from utils import DTYPE
 
EPS = 0.01
 
# order: US equity, EM equity, US REIT, US Treasury 5Y, US Treasury 30Y, US TIPS 10Y, Cash
RISKY = torch.tensor([0.8, 0, 0, 0.1, 0, 0.1, 0], dtype=DTYPE)  # 80% stocks, 20% bonds
SAFE = torch.tensor([0.2, 0, 0, 0.4, 0, 0.4, 0], dtype=DTYPE)   # 20% stocks, 80% bonds
 
 
class Strategy:
    def __init__(self, alpha=None):
        self.alpha = alpha  # None -> use cfg.alpha
 
    def fit(self, train, cfg):
        self.cfg = cfg
        if self.alpha is None:
            self.alpha = cfg.alpha
        self.weights = self.alpha * RISKY + (1 - self.alpha) * SAFE
 
    def act(self, obs):
        n = obs.n_years - obs.year  # years left
        rate = torch.minimum(obs.wealth / n, (1 - EPS) * obs.wealth)
        rate = torch.maximum(rate, torch.tensor(self.cfg.wd_min, dtype=DTYPE))  # 3% floor
        rate = torch.minimum(rate, torch.tensor(self.cfg.wd_max, dtype=DTYPE))  # 12% cap
        return self.weights, rate
 