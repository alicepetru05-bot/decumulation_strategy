"""Compare run.py against Bengen 4% and Bengen optimised (train and validation, several alphas).

J(alpha) = alpha * norm_wd - (1 - alpha) * ruin_prob is linear in alpha, so we evaluate every
strategy once and recompute J for each alpha. Bengen optimised is fitted at alpha = 0.25 (default)
and, for a fair frontier, also refitted for each alpha ("opt@a").
"""
import dataclasses
import io
import contextlib

from strategies.bengen import Strategy as Bengen
from strategies.bengen_optimised import Strategy as BengenOpt
from strategies.run import Strategy as Mine
from utils import Config, evaluate, load_scenarios

ALPHAS = [0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.9, 1.0]
cfg = Config()
train = load_scenarios("data/train.parquet")
val = load_scenarios("data/validation.parquet")


def fitted(S, c=cfg):
    s = S()
    with contextlib.redirect_stdout(io.StringIO()):
        s.fit(train, c)
    return s


rows = {"bengen 4%": fitted(Bengen), "bengen opt (a=.25)": fitted(BengenOpt), "run": fitted(Mine)}
res = {n: {"train": evaluate(s, train, cfg), "val": evaluate(s, val, cfg)} for n, s in rows.items()}

print(f"{'strategy':<20}{'set':<7}{'J(.25)':>8}{'ruin':>8}{'norm_wd':>9}")
for n, r in res.items():
    for k in ("train", "val"):
        m = r[k]
        print(f"{n:<20}{k:<7}{m['J']:>8.3f}{m['ruin_prob']:>8.3f}{m['norm_wd']:>9.3f}")

# J per alpha on validation
J = lambda m, a: a * m["norm_wd"] - (1 - a) * m["ruin_prob"]
opt_a = {}
for a in ALPHAS:
    c = dataclasses.replace(cfg, alpha=a)
    opt_a[a] = evaluate(fitted(BengenOpt, c), val, cfg)
print("\nValidation J per alpha")
print(f"{'strategy':<20}" + "".join(f"{a:>7}" for a in ALPHAS))
for n, r in res.items():
    print(f"{n:<20}" + "".join(f"{J(r['val'], a):>7.3f}" for a in ALPHAS))
print(f"{'bengen opt (refit)':<20}" + "".join(f"{J(opt_a[a], a):>7.3f}" for a in ALPHAS))
