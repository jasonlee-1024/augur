#!/usr/bin/env python3
"""Pick the keep/evict threshold from the answers already paid for.

The three-class runs recorded a full probability vector per call, so the
binary decision can be re-derived offline at any operating point: nothing is
re-asked and no new answer is needed.

What changes here is only how the vector becomes a decision. The tables in
tool_experiment.md read it as `argmax over the three classes, then map through
the 1s boundary`, which is an arbitrary operating point -- (0.40, 0.35, 0.25)
evicts under argmax although the call is 60% likely to be slow, and
(0.23, 0.42, 0.35) evicts on 23% short. Here the slow mass

    s = p(medium) + p(long)

is compared against an explicit threshold t, and evicting only when s >= t
moves the method along its own ROC curve. Raising t trades long recall for a
lower false-evict rate, which is the trade the cost model asks for.

Two things are reported for every scorer:

* the full sweep, so the frontier is visible rather than a single point;
* an honest operating point per false-evict budget, where the threshold is
  fitted on four fifths of the sessions and scored on the fifth it never saw.
  A threshold read straight off the sweep is chosen on the calls it is then
  reported on, which flatters it; this is the number that survives;
* the cost ratio at which each honest point starts beating today's argmax,
  so the choice turns on one question -- how much more a wasted prefill costs
  than a held KV block -- rather than on the table.

The sweep moves along one curve and does not bend it: AUC is 0.78 for every
scorer here, and for min, max and mean over any subset of them, so the
agreement rules buy nothing. The frontier is where Jev's ranking sits, and
lowering false evicts is paid for in long recall.

    uv run python predictor/eval/threshold_sweep.py trace/raw/<tag>/tool_calls.csv \
        --min-latency-ms 300 --history-min-ms 300

"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import m2_head_median as m2
from common import SHORT_MAX_MS, add_common_args, prepare

# Every gated cache written so far, with the key suffix that identifies the run.
# Each entry is (name, cache file, key suffix, how to read a slow score).
#
# The two runs in jev_m7_w50.jsonl predate the balanced window: their requests
# show a window filtered by tool name *and* first command, so they are M5's
# history asked as a Score, not m6_jev_score.py's tool-name-only window. They
# also carry the Choice digest, because the digest was not yet keyed on the
# primitive when they ran; the `#score` suffix is what identifies them.
SCORERS = [
    ("M4 tool history",        "jev_m4_w50.jsonl", "#50#04328738#h300",       "tail"),
    ("M5 + command history",   "jev_m5_w50.jsonl", "#50#04328738#h300",       "tail"),
    ("M5 as a Score",          "jev_m7_w50.jsonl", "#50#04328738#h300#score", "tail"),
    ("M5 as a Score, 9 bins",  "jev_m7_w50.jsonl", "#50#0c7e40f2#h300#score", "fine"),
    ("M7 balanced window",     "jev_m7_b17.jsonl", "#51#04328738#h300#bal17", "tail"),
]


def binary(label_or_ms) -> str:
    if isinstance(label_or_ms, str):
        return "short" if label_or_ms == "short" else "long"
    return "short" if label_or_ms < SHORT_MAX_MS else "long"


def load_scores(cache: Path, suffix: str, kind: str) -> dict[tuple[str, int], float]:
    """P(this call is slow) per call, read off the cached probability vector.

    `tail` sums the medium and long classes -- the two that sit past the 1s
    boundary. `fine` sums the six of nine bins past it; the fine edges were
    chosen so that bin 3 starts exactly at 1000ms, so the sum is the same
    quantity measured more finely.
    """
    if not cache.exists():
        return {}
    out: dict[tuple[str, int], float] = {}
    for line in cache.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r["key"].endswith(suffix):
            continue
        if kind == "fine":
            fine = r.get("probabilities_fine")
            if not fine:
                continue
            out[(r["instance_id"], r["call_idx"])] = sum(fine[3:])
        else:
            out[(r["instance_id"], r["call_idx"])] = sum(r["probabilities"][1:])
    return out


def rates(scores: list[float], actual: list[str], t: float) -> dict:
    """Evict iff score >= t. Returns the rates the cost model is written in."""
    n = len(scores)
    tp = fp = tn = fn = 0
    for s, a in zip(scores, actual):
        evict = s >= t
        if a == "long":
            tp += evict
            fn += not evict
        else:
            fp += evict
            tn += not evict
    n_short, n_long = tn + fp, tp + fn
    return {
        "t": t,
        "acc": (tp + tn) / n,
        "short_recall": tn / n_short if n_short else 0.0,
        "long_recall": tp / n_long if n_long else 0.0,
        "fe": fp / n_short if n_short else 0.0,   # actual short, evicted
        "fk": fn / n_long if n_long else 0.0,     # actual long, kept
        "evict_rate": (tp + fp) / n,
    }


def auc(scores: list[float], actual: list[str]) -> float:
    """Rank-based AUC: the chance a random long call outscores a random short one."""
    pairs = sorted(zip(scores, actual))
    ranks: dict[int, float] = {}
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    n_long = sum(1 for _, a in pairs if a == "long")
    n_short = len(pairs) - n_long
    if not n_long or not n_short:
        return 0.0
    rank_sum = sum(ranks[k] for k, (_, a) in enumerate(pairs) if a == "long")
    return (rank_sum - n_long * (n_long + 1) / 2) / (n_long * n_short)


def sweep(name: str, scores: list[float], actual: list[str],
          thresholds: list[float], argmax_point: dict | None = None) -> dict:
    print(f"\n=== {name}   AUC = {auc(scores, actual):.3f}")
    print("| threshold | accuracy | short | long | false-evict | false-keep | evicted |")
    print("|---|---|---|---|---|---|---|")
    if argmax_point:
        p = argmax_point
        print(f"| argmax (today) | {p['acc']:.1%} | {p['short_recall']:.1%} | "
              f"{p['long_recall']:.1%} | {p['fe']:.1%} | {p['fk']:.1%} | {p['evict_rate']:.1%} |")
    rows = [rates(scores, actual, t) for t in thresholds]
    for r in rows:
        print(f"| s >= {r['t']:.2f} | {r['acc']:.1%} | {r['short_recall']:.1%} | "
              f"{r['long_recall']:.1%} | {r['fe']:.1%} | {r['fk']:.1%} | {r['evict_rate']:.1%} |")

    return {"auc": auc(scores, actual), "rows": rows}


# --- honest operating points -------------------------------------------------

def cv_point(scores: list[float], actual: list[str], sessions: list[str],
             folds: list[set[str]], budget: float) -> dict:
    """Fit a threshold where it is not scored, then score it where it was not fit.

    For each fold the threshold is the lowest one meeting the false-evict
    budget on the other four fifths of the sessions -- lowest, because every
    step above it is long recall given away for nothing. The held-out fifths
    are then pooled, so every call is decided by a threshold chosen without it.
    Splitting by session matters for the same reason the train/test split does:
    calls inside one session repeat.
    """
    grid = [i / 200 for i in range(1, 201)]
    pooled: list[tuple[bool, str]] = []
    chosen = []
    for fold in folds:
        fit = [(s, a) for s, a, g in zip(scores, actual, sessions) if g not in fold]
        held = [(s, a) for s, a, g in zip(scores, actual, sessions) if g in fold]
        ok = [t for t in grid
              if rates([s for s, _ in fit], [a for _, a in fit], t)["fe"] <= budget]
        t = min(ok) if ok else 1.01
        chosen.append(t)
        pooled += [(s >= t, a) for s, a in held]
    tp = sum(1 for e, a in pooled if a == "long" and e)
    fn = sum(1 for e, a in pooled if a == "long" and not e)
    fp = sum(1 for e, a in pooled if a == "short" and e)
    tn = sum(1 for e, a in pooled if a == "short" and not e)
    n_short, n_long = tn + fp, tp + fn
    return {
        "budget": budget,
        "t": statistics.fmean(chosen),
        "acc": (tp + tn) / len(pooled),
        "short_recall": tn / n_short if n_short else 0.0,
        "long_recall": tp / n_long if n_long else 0.0,
        "fe": fp / n_short if n_short else 0.0,
        "fk": fn / n_long if n_long else 0.0,
        "evict_rate": (tp + fp) / len(pooled),
    }


def breakeven(point: dict, base: dict, w_short: float, w_long: float) -> float | None:
    """The cost ratio at which `point` starts costing less than `base`.

    Cost per gated call is `r * w_short * FE + w_long * FK`, where r is how
    many false keeps one false evict is worth. Both terms are linear in r, so
    the two lines cross once; below the crossing the old point is cheaper and
    above it the new one is. None means it never wins, or wins everywhere.
    """
    d_fe = w_short * (base["fe"] - point["fe"])
    d_fk = w_long * (point["fk"] - base["fk"])
    if d_fe <= 0:
        return None
    return d_fk / d_fe


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, min_latency_default=300.0)
    ap.add_argument("--budgets", type=float, nargs="+",
                    default=[0.30, 0.20, 0.15, 0.10],
                    help="false-evict rates to hold the threshold to")
    ap.add_argument("--folds", type=int, default=5,
                    help="session folds for fitting the threshold out of sample")
    ap.add_argument("--fold-seed", type=int, default=7)
    ap.add_argument("--ensemble", action="store_true",
                    help="also score the mean slow-probability of every scorer present")
    args = ap.parse_args()

    train, test, _ = prepare(args)
    actual = [binary(c["label"]) for c in test]
    n_short = sum(1 for a in actual if a == "short")
    print(f"\nn = {len(test)}, short {n_short} / long {len(test) - n_short}, "
          f"majority floor {max(n_short, len(test) - n_short) / len(test):.1%}")
    print("false-evict = actual short but evicted;  false-keep = actual long but kept")

    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    keys = [(c["instance_id"], c["call_idx"]) for c in test]

    # M2 is a median, not a distribution, so it has one operating point only.
    if args.history_min_ms > 0:
        train_f = [c for c in train if c["latency_ms"] > args.history_min_ms]
    else:
        train_f = list(train)
    by_tool = defaultdict(list)
    for c in train_f:
        by_tool[c["op"]].append(c["latency_ms"])
    tool_med = {t: statistics.median(v) for t, v in by_tool.items()}
    fallback = statistics.median([c["latency_ms"] for c in train_f])
    head_med, _, _ = m2.fit(train_f, 5)
    m2_pred = [binary(head_med.get(m2.group_key(c), tool_med.get(c["op"], fallback)))
               for c in test]
    m2_point = rates([1.0 if p == "long" else 0.0 for p in m2_pred], actual, 0.5)
    print("\n=== M2 + first command (single point, no probability to threshold)")
    print(f"    acc {m2_point['acc']:.1%}  short {m2_point['short_recall']:.1%}  "
          f"long {m2_point['long_recall']:.1%}  FE {m2_point['fe']:.1%}  "
          f"FK {m2_point['fk']:.1%}")

    collected: dict[str, dict[tuple[str, int], float]] = {}
    argmax_points: dict[str, dict] = {}
    for name, cache_name, suffix, kind in SCORERS:
        cache = args.table.parent / cache_name
        scores_by_key = load_scores(cache, suffix, kind)
        missing = [k for k in keys if k not in scores_by_key]
        if missing:
            print(f"\n=== {name}: {len(missing)}/{len(keys)} calls have no cached answer "
                  f"-- skipped")
            continue
        collected[name] = scores_by_key
        scores = [scores_by_key[k] for k in keys]
        # The argmax decision the current tables report, for reference. It is
        # read back off the cache rather than recomputed from the vector so a
        # tie is broken exactly as it was on the day.
        argmax_pred = {}
        for line in cache.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["key"].endswith(suffix):
                    argmax_pred[(r["instance_id"], r["call_idx"])] = binary(r["predicted"])
        ap_point = rates([1.0 if argmax_pred[k] == "long" else 0.0 for k in keys],
                         actual, 0.5)
        sweep(name, scores, actual, thresholds, ap_point)
        argmax_points[name] = ap_point

    if args.ensemble and len(collected) > 1:
        names = sorted(collected)
        collected["Ensemble (mean)"] = {
            k: statistics.fmean([collected[n][k] for n in names]) for k in keys}
        sweep(f"Ensemble, mean of {len(names)}",
              [collected["Ensemble (mean)"][k] for k in keys], actual, thresholds)

    # --- the honest table ----------------------------------------------------
    groups = sorted({k[0] for k in keys})
    random.Random(args.fold_seed).shuffle(groups)
    folds = [set(groups[i::args.folds]) for i in range(args.folds)]
    sessions = [k[0] for k in keys]
    w_short = n_short / len(actual)
    w_long = 1 - w_short

    print("\n\n=== honest operating points: threshold fitted on "
          f"{args.folds - 1}/{args.folds} of the sessions, scored on the fold it never saw")
    print("`beats argmax above` is the cost ratio -- false evicts per false keep -- "
          "at which\nthe row starts costing less than that scorer's argmax decision. "
          "`--` means never.\n")
    print("| scorer | FE budget | t | accuracy | short | long | false-evict "
          "| false-keep | evicted | beats argmax above |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, scores_by_key in collected.items():
        scores = [scores_by_key[k] for k in keys]
        base = argmax_points.get(name)
        if base:
            print(f"| {name} | argmax today | -- | {base['acc']:.1%} "
                  f"| {base['short_recall']:.1%} | {base['long_recall']:.1%} "
                  f"| {base['fe']:.1%} | {base['fk']:.1%} | {base['evict_rate']:.1%} | -- |")
        for budget in args.budgets:
            pt = cv_point(scores, actual, sessions, folds, budget)
            r = breakeven(pt, base, w_short, w_long) if base else None
            cell = f"r > {r:.2f}" if r is not None else "--"
            print(f"| {name} | <= {budget:.0%} | {pt['t']:.2f} | {pt['acc']:.1%} "
                  f"| {pt['short_recall']:.1%} | {pt['long_recall']:.1%} "
                  f"| {pt['fe']:.1%} | {pt['fk']:.1%} | {pt['evict_rate']:.1%} | {cell} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
