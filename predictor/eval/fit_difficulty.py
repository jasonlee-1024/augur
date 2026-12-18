#!/usr/bin/env python3
"""Fit weights for the four useful difficulty questions and test out of fold.

Uses only the answers already saved by difficulty_jev.py (no Jev calls).
Features: scope, reasoning, multi_function, domain. Target: the human label,
with `>4 hours` merged into `1-4 hours` (only 3 tasks), so three levels 0-2.

Model: ridge regression on standardized features, predicting the level.
Evaluation: out-of-fold predictions under two splits, then Spearman with the
label and AUROC for `<15 min` vs `1 hour+`, with bootstrap 95% CIs.

    uv run python predictor/eval/fit_difficulty.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import difficulty_jev as d  # noqa: E402

FEATURES = ["scope", "reasoning", "multi_function", "domain"]


def features(ans: dict) -> list[float]:
    return [ans[k]["score"] if ans[k]["type"] == "score" else ans[k]["noul"]
            for k in FEATURES]


def metrics(pred: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    rho = spearmanr(pred, y)[0]
    sel = y != 1
    auc = roc_auc_score((y[sel] == 2).astype(int), pred[sel])
    return rho, auc


def pairwise(pred: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Pairs where Jev ranks A above B (Jev ties are skipped).

    lenient: share with human(A) >= human(B), i.e. human ties count as agreement.
    strict:  among pairs whose human labels differ, share with human(A) > human(B).
    chance:  lenient value a random ranking would get, (1 + P(human tie)) / 2.
    """
    dp = np.sign(pred[:, None] - pred[None, :])
    dy = np.sign(y[:, None] - y[None, :])
    above = dp > 0
    lenient = (dy[above] >= 0).mean()
    differ = above & (dy != 0)
    strict = (dy[differ] > 0).mean()
    off = ~np.eye(len(y), dtype=bool)
    chance = (1 + (dy[off] == 0).mean()) / 2
    return lenient, strict, chance


def boot_ci(pred, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        out.append(metrics(pred[i], y[i]))
    lo, hi = np.percentile(out, [2.5, 97.5], axis=0)
    return lo, hi


def oof(X, y, splits) -> np.ndarray:
    pred = np.zeros(len(y))
    for tr, te in splits:
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--answers", type=Path,
                    default=d.OUT_DIR / "answers_d8cbbc3f.jsonl")
    args = ap.parse_args()

    ans = {}
    for line in args.answers.read_text().splitlines():
        r = json.loads(line)
        ans[r["instance_id"]] = r["answers"]
    tasks = [t for t in d.load_tasks(args.n, args.seed) if t["instance_id"] in ans]

    X = np.array([features(ans[t["instance_id"]]) for t in tasks])
    y = np.array([min(d.HUMAN_LEVELS.index(t["difficulty"]), 2) for t in tasks])
    repos = np.array([t["repo"] for t in tasks])
    y4 = np.array([d.HUMAN_LEVELS.index(t["difficulty"]) for t in tasks])
    print(f"n={len(y)}  labels: <15m={int((y == 0).sum())}  "
          f"15m-1h={int((y == 1).sum())}  1h+={int((y == 2).sum())}  "
          f"repos={len(set(repos))}\n")

    rows = {
        "original 11-question score (hand weights)":
            np.array([d.difficulty(ans[t["instance_id"]]) for t in tasks]),
        "4 features, equal weights (z-scored sum)":
            ((X - X.mean(0)) / X.std(0)).sum(1),
        "scope alone": X[:, 0],
        "prompt length (baseline)":
            np.array([d.code_features(t["problem_statement"])["approx_tokens"]
                      for t in tasks], float),
        "4 features, fitted, 5-fold stratified (OOF)":
            oof(X, y, StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)),
        "4 features, fitted, leave-repos-out 5-fold (OOF)":
            oof(X, y, GroupKFold(5).split(X, y, repos)),
    }
    print(f"{'predictor':50}{'Spearman':>9}  {'95% CI':>15}{'AUROC':>8}  {'95% CI':>15}")
    for name, pred in rows.items():
        rho, auc = metrics(pred, y)
        lo, hi = boot_ci(pred, y)
        print(f"{name:50}{rho:9.3f}  [{lo[0]:.3f},{hi[0]:.3f}]{auc:8.3f}  "
              f"[{lo[1]:.3f},{hi[1]:.3f}]")

    _, _, chance = pairwise(rows["scope alone"], y4)
    print(f"\npairwise agreement on the 4 human levels "
          f"(random ranking: lenient {chance:.3f}, strict 0.500)")
    print(f"{'predictor':50}{'lenient':>9}{'strict':>9}")
    for name, pred in rows.items():
        len_, strict, _ = pairwise(pred, y4)
        print(f"{name:50}{len_:9.3f}{strict:9.3f}")

    # Weights fitted on all tasks, in original units, for reading.
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))).fit(X, y)
    sc, rg = m.named_steps["standardscaler"], m.named_steps["ridgecv"]
    raw = rg.coef_ / sc.scale_
    print(f"\nweights fitted on all {len(y)} tasks (alpha={rg.alpha_:.3g}):")
    for k, zc, w in zip(FEATURES, rg.coef_, raw):
        unit = "per score level" if k != "multi_function" else "per unit P(true)"
        print(f"  {k:15} standardized {zc:+.3f}   raw {w:+.3f} {unit}")
    print(f"  intercept {rg.intercept_ - (raw * sc.mean_).sum():+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
