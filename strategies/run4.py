"""Strategy 4: data-driven low/high-risk baskets (resampled efficient frontier) mixed by alpha,
plus the "divide what is left by the years left" withdrawal rule.

Allocation (learned once in fit, from the train scenarios only; the same every year)
-----------------------------------------------------------------------------------
Two portfolios over all 7 assets, defined by a risk level rather than by asset names:
    LOW  = the long-only portfolio with the highest expected real return and yearly volatility <= 5%
    HIGH = the same with volatility <= 15%
Final weights:   weights = alpha * HIGH + (1 - alpha) * LOW,   alpha = cfg.alpha (0.25 by default).

Against overfitting, two layers of regularisation:
  1. Shrinkage: expected returns are pulled towards their cross-asset average,
         mu_lambda = (1 - lambda) * mu + lambda * mean(mu)
     (lambda = 0: raw means; lambda = 1: ignore means, i.e. pure risk control).
  2. Resampling (Michaud): the baskets are computed on B bootstrap resamples of the train
     scenarios (whole scenarios, so the dependence between years of the same scenario is kept)
     and averaged, so that assets which win only by luck are averaged away.

lambda is chosen by 5-fold cross-validation on the train scenarios: baskets are built on 4 folds and
the full strategy is scored (J at cfg.alpha) on Monte Carlo paths made of random 5-year blocks of
the held-out fold. The blocks give many more bad sequences than the 20 held-out scenarios alone.

Withdrawal (unchanged)
----------------------
    n = T - t (years left);   rate = min( max( min(W/n, 0.99 W), 0.03 ), 0.12 )
"""

import torch

from utils import DTYPE, Scenarios, evaluate

EPS = 0.01
VOL_LOW, VOL_HIGH = 0.05, 0.15
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
N_RESAMPLES_CV, N_RESAMPLES_FINAL = 100, 300
N_FOLDS, N_MC_PATHS, BLOCK = 5, 1000, 5
SEED = 0


# ── helpers ──────────────────────────────────────────────────────────────────

def real_returns(returns, inflation):
    return (1 + returns) / (1 + inflation[..., None]) - 1  # (T, N, A)


def max_return_with_vol_cap(mu, cov, vol_cap, steps=600, lr=0.05):
    """Batched: for every b, maximise mu_b'w s.t. sqrt(w'cov_b w) <= vol_cap, w >= 0, sum(w) = 1.
    w = softmax(z) handles the last two constraints; the volatility cap is a penalty that grows
    during the optimisation. mu: (B, A), cov: (B, A, A) -> weights (B, A)."""
    z = torch.zeros(mu.shape, dtype=DTYPE, requires_grad=True)
    opt = torch.optim.Adam([z], lr=lr)
    for step in range(steps):
        penalty = 10.0 * 1000.0 ** (step / steps)  # 10 -> 10,000
        w = torch.softmax(z, dim=1)
        var = torch.einsum("ba,bac,bc->b", w, cov, w)
        excess = torch.relu(var - vol_cap ** 2)
        loss = (-(mu * w).sum(1) + penalty * excess).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return torch.softmax(z, dim=1).detach()


def resampled_baskets(real, lam, n_resamples, seed):
    """Michaud-style baskets from real returns (T, N, A): average over bootstrap resamples of scenarios."""
    T, N, A = real.shape
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, N, (n_resamples, N), generator=g)
    sample = real[:, idx].permute(1, 0, 2, 3).reshape(n_resamples, T * N, A)  # (B, T*N, A)
    mu = sample.mean(1)  # (B, A)
    mu = (1 - lam) * mu + lam * mu.mean(1, keepdim=True)  # shrink towards the average
    centred = sample - sample.mean(1, keepdim=True)
    cov = centred.transpose(1, 2) @ centred / (T * N - 1)  # (B, A, A)
    low = max_return_with_vol_cap(mu, cov, VOL_LOW).mean(0)
    high = max_return_with_vol_cap(mu, cov, VOL_HIGH).mean(0)
    return low / low.sum(), high / high.sum()


def block_paths(sc, n_paths, block, seed):
    """Monte Carlo scenarios: 30-year paths stitched from random 5-year blocks of the given scenarios.
    Returns and inflation of the same years stay together."""
    g = torch.Generator().manual_seed(seed)
    T, N, A = sc.returns.shape
    n_blocks = T // block
    starts = torch.randint(0, T - block + 1, (n_paths, n_blocks), generator=g)
    scen = torch.randint(0, N, (n_paths, n_blocks), generator=g)
    years = (starts[..., None] + torch.arange(block)).reshape(n_paths, -1).T  # (T, paths)
    scen = scen.repeat_interleave(block, dim=1).T
    market = torch.zeros(T, n_paths, 1, dtype=DTYPE)  # extra market data is not used
    return Scenarios(sc.returns[years, scen], sc.inflation[years, scen], market, sc.asset_names, ["none"])


# ── strategy ─────────────────────────────────────────────────────────────────

class Strategy:
    def __init__(self, alpha=None, lam=None, verbose=True):
        self.alpha, self.lam, self.verbose = alpha, lam, verbose

    def set_baskets(self, low, high):
        self.low, self.high = low, high
        self.weights = self.alpha * high + (1 - self.alpha) * low

    def fit(self, train, cfg):
        self.cfg = cfg
        if self.alpha is None:
            self.alpha = cfg.alpha
        real = real_returns(train.returns, train.inflation)

        if self.lam is None:  # choose lambda by cross-validation
            N = train.n_scenarios
            perm = torch.randperm(N, generator=torch.Generator().manual_seed(SEED))
            folds = perm.chunk(N_FOLDS)
            scores = {lam: [] for lam in LAMBDAS}
            for k, held_out in enumerate(folds):
                fit_idx = torch.cat([f for j, f in enumerate(folds) if j != k])
                mc = block_paths(train.subset(held_out), N_MC_PATHS, BLOCK, seed=SEED + k)
                for lam in LAMBDAS:
                    self.set_baskets(*resampled_baskets(real[:, fit_idx], lam, N_RESAMPLES_CV, SEED + k))
                    scores[lam].append(evaluate(self, mc, cfg)["J"])
            mean_scores = {lam: sum(v) / len(v) for lam, v in scores.items()}
            self.lam = max(mean_scores, key=mean_scores.get)
            if self.verbose:
                print("  cross-validated J (Monte Carlo, held-out folds):",
                      ", ".join(f"lambda {l}: {s:.4f}" for l, s in mean_scores.items()))

        self.set_baskets(*resampled_baskets(real, self.lam, N_RESAMPLES_FINAL, SEED))
        if self.verbose:
            print(f"  lambda = {self.lam}, alpha = {self.alpha}")
            for name, l, h, w in zip(train.asset_names, self.low.tolist(), self.high.tolist(), self.weights.tolist()):
                print(f"    {name:16s} low {l:6.1%}   high {h:6.1%}   final {w:6.1%}")

    def act(self, obs):
        n = obs.n_years - obs.year  # years left
        rate = torch.minimum(obs.wealth / n, (1 - EPS) * obs.wealth)
        rate = torch.maximum(rate, torch.tensor(self.cfg.wd_min, dtype=DTYPE))  # 3% floor
        rate = torch.minimum(rate, torch.tensor(self.cfg.wd_max, dtype=DTYPE))  # 12% cap
        return self.weights, rate