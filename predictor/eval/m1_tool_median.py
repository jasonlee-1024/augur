#!/usr/bin/env python3
"""M1 -- predict the latency class from the median of calls with the same tool name.

The cheapest thing that is not a constant. It fits one number per tool name on
the training sessions and reads a class off it, so it knows nothing about what
a command does -- only which of the five tools issued it. That makes it the
floor M2 has to clear to justify looking at the command at all.

    uv run python predictor/eval/m1_tool_median.py trace/raw/<tag>/tool_calls.csv
"""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from collections.abc import Sequence

from common import Call, add_common_args, classify, prepare, report, save_results


def fit(train: Sequence[Call]) -> tuple[dict[str, float], float]:
    """Median latency per tool name, plus a fallback for tools not in training."""
    by_tool: dict[str, list[float]] = defaultdict(list)
    for c in train:
        by_tool[c["op"]].append(c["latency_ms"])
    table = {tool: statistics.median(v) for tool, v in by_tool.items()}
    return table, statistics.median([c["latency_ms"] for c in train])


def predict(call: Call, table: dict[str, float], fallback: float) -> str:
    return classify(table.get(call["op"], fallback))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    args = ap.parse_args()

    train, test, _ = prepare(args)
    if args.history_min_ms > 0:
        kept = [c for c in train if c["latency_ms"] > args.history_min_ms]
        print(f"  reference set: {len(kept)}/{len(train)} training calls above "
              f"{args.history_min_ms:.0f}ms")
        train = kept
    table, fallback = fit(train)

    print("\n  fitted medians:")
    for tool, median in sorted(table.items(), key=lambda kv: -kv[1]):
        n = sum(1 for c in train if c["op"] == tool)
        print(f"    {tool:<14} n={n:<5} median={median:>8.0f}ms -> {classify(median)}")

    records = [(predict(c, table, fallback), c["label"]) for c in test]
    summary = report("M1 tool-name median", records)
    if args.out:
        save_results(args.out, summary, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
