#!/usr/bin/env python3
"""M2 -- predict from the median of calls sharing the tool name and first command.

Same lookup as M1 with one extra term in the key: the first program in the
command, which only exists for exec_command. Everything else about the method
is unchanged, so the difference between M1 and M2 is the value of knowing which
program is about to run.

exec_command has only 26 distinct first commands in 300 sessions, and twelve of
them appear fewer than five times, so a group fitted on one or two measurements
is noise. `--min-group` drops those back to M1's prediction rather than
trusting them.

    uv run python predictor/eval/m2_head_median.py trace/raw/<tag>/tool_calls.csv
"""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from collections.abc import Sequence

from common import Call, add_common_args, classify, prepare, report, save_results

DEFAULT_MIN_GROUP = 5


def group_key(call: Call) -> tuple[str, str]:
    """Tool name, plus the first command where there is one."""
    if call["op"] != "exec_command":
        return (call["op"], "")
    return (call["op"], call["cmd_head"])


def fit(train: Sequence[Call], min_group: int) -> tuple[dict, dict, float]:
    by_key: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_tool: dict[str, list[float]] = defaultdict(list)
    for c in train:
        by_key[group_key(c)].append(c["latency_ms"])
        by_tool[c["op"]].append(c["latency_ms"])
    table = {k: statistics.median(v) for k, v in by_key.items() if len(v) >= min_group}
    tool_table = {t: statistics.median(v) for t, v in by_tool.items()}
    return table, tool_table, statistics.median([c["latency_ms"] for c in train])


def predict(call: Call, table: dict, tool_table: dict, fallback: float) -> str:
    key = group_key(call)
    if key in table:
        return classify(table[key])
    # Unseen or too-rare first command: fall back to M1's prediction.
    return classify(tool_table.get(call["op"], fallback))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--min-group", type=int, default=DEFAULT_MIN_GROUP,
                    help="training calls a group needs before it is trusted (default 5)")
    args = ap.parse_args()

    train, test, _ = prepare(args)
    if args.history_min_ms > 0:
        kept = [c for c in train if c["latency_ms"] > args.history_min_ms]
        print(f"  reference set: {len(kept)}/{len(train)} training calls above "
              f"{args.history_min_ms:.0f}ms")
        train = kept
    table, tool_table, fallback = fit(train, args.min_group)

    print(f"\n  fitted medians (groups with >= {args.min_group} training calls):")
    for key, median in sorted(table.items(), key=lambda kv: -kv[1]):
        n = sum(1 for c in train if group_key(c) == key)
        name = f"{key[0]}:{key[1]}" if key[1] else key[0]
        print(f"    {name:<24} n={n:<5} median={median:>8.0f}ms -> {classify(median)}")
    fell_back = sum(1 for c in test if group_key(c) not in table)
    print(f"  test calls falling back to the tool-name median: {fell_back}/{len(test)} "
          f"({100 * fell_back / len(test):.1f}%)")

    records = [(predict(c, table, tool_table, fallback), c["label"]) for c in test]
    summary = report("M2 tool-name + first-command median", records)
    if args.out:
        save_results(args.out, summary, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
