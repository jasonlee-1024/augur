#!/usr/bin/env python3
"""Baseline: ask Jev one direct difficulty question per Terminal-Bench 2 task.

Compared with the 9-question method in difficulty_jev_tb.py on the same tasks.
One request per task: state {instruction}, one Score question with four levels
of expert time. The difficulty score is the expected level, converted to a
0-100 percentile. Target: expert_time_estimate_min (88 tasks have it).

Outputs (results/difficulty/terminal_bench/direct/): answers_, requests_,
errors_ (JSONL, keyed by question digest) and first_request_<digest>.json.

    uv run python predictor/eval/difficulty_jev_tb_direct.py --limit 5
    uv run python predictor/eval/difficulty_jev_tb_direct.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import difficulty_jev as d  # noqa: E402
import difficulty_jev_direct as dd  # noqa: E402  (percentile, strict_pairwise)
import difficulty_jev_tb as tb  # noqa: E402

OUT_DIR = tb.OUT_DIR / "direct"
NINE_Q_ANSWERS = tb.OUT_DIR / "answers_42ab11b1.jsonl"

# --- The one question (wording lives here only) --------------------------------

DIRECT = {
    "difficulty": {
        "type": "score",
        "instructions": "How difficult is it for an expert to complete `instruction`?",
        "criteria": [
            "A routine task, such as a few commands or a short script; "
            "under 30 minutes.",
            "Needs some investigation or a moderate program; 30 minutes to 2 hours.",
            "A substantial program, a multi-stage setup, or specialized knowledge; "
            "2 to 8 hours.",
            "Research-level or very large work, such as implementing a published "
            "method or building a complex system; more than 8 hours.",
        ],
    }
}

# Expert-time bins (minutes, upper bound inclusive), same as score_by_expert_bin.log.
BIN_UPPER = [20, 30, 60, 120, 240, 480, 960, float("inf")]


def report(tasks: list[dict], direct_ans: dict) -> None:
    rows = [t for t in tasks if t["task"] in direct_ans and t["expert_min"]]
    expert = np.array([t["expert_min"] for t in rows], float)
    direct = np.array([direct_ans[t["task"]]["difficulty"]["score"] for t in rows])
    preds = {
        "Instruction length": np.array(
            [tb.code_features(t["instruction"])["approx_tokens"] for t in rows], float),
        "Jev direct (1 question)": direct,
    }
    if NINE_Q_ANSWERS.exists():
        nine = {}
        for line in NINE_Q_ANSWERS.read_text().splitlines():
            r = json.loads(line)
            nine[r["task"]] = r["answers"]
        if all(t["task"] in nine for t in rows):
            X = np.array([[tb.value(nine[t["task"]], k) for k in tb.SCORED] for t in rows])
            preds["Jev 9 questions"] = tb.zsum(X)

    print(f"\nn={len(rows)} tasks with expert time")
    print(f"\n{'predictor':28}{'strict pairwise':>16}{'Spearman':>10}")
    print(f"{'Random':28}{0.5:16.3f}")
    for name, p in preds.items():
        s, npairs = dd.strict_pairwise(p, expert)
        print(f"{name:28}{s:16.3f}{spearmanr(p, expert)[0]:10.3f}")
    print(f"({npairs} pairs with different expert time; predictor ties count half)")

    bins = np.searchsorted(BIN_UPPER, expert)
    names = {"Instruction length": "length", "Jev direct (1 question)": "direct",
             "Jev 9 questions": "9-question"}
    pct = {names[k]: dd.percentile(v) for k, v in preds.items()}
    print("\naverage difficulty score (0-100 percentile) by expert-time bin")
    print(f"{'bin':>3}{'expert min':>12}{'n':>4}" + "".join(
        f"{n + ' avg':>16}{'p50':>7}" for n in pct))
    for b in range(len(BIN_UPPER)):
        sel = bins == b
        if not sel.any():
            continue
        lo, hi = int(expert[sel].min()), int(expert[sel].max())
        line = f"{b + 1:3}{f'{lo}-{hi}':>12}{int(sel.sum()):4}"
        for c in pct.values():
            line += f"{c[sel].mean():16.1f}{np.median(c[sel]):7.1f}"
        print(line)

    lv = direct + 1
    print(f"\ndirect answer, expected level (1-4): min {lv.min():.2f}  "
          f"p25 {np.percentile(lv, 25):.2f}  p50 {np.median(lv):.2f}  "
          f"p75 {np.percentile(lv, 75):.2f}  max {lv.max():.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="jev-1.14.0")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first K tasks (0 = all)")
    args = ap.parse_args()

    tasks = [json.loads(l) for l in tb.DATA.read_text().splitlines() if l.strip()]
    if args.limit:
        tasks = tasks[:args.limit]

    dig = d.digest(DIRECT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ans_path = OUT_DIR / f"answers_{dig}.jsonl"
    req_path = OUT_DIR / f"requests_{dig}.jsonl"
    err_path = OUT_DIR / f"errors_{dig}.jsonl"
    first_path = OUT_DIR / f"first_request_{dig}.json"

    answers: dict[str, dict] = {}
    if ans_path.exists():
        for line in ans_path.read_text().splitlines():
            r = json.loads(line)
            if r["model"] == args.model:
                answers[r["task"]] = r["answers"]
    todo = [t for t in tasks if t["task"] not in answers]
    print(f"question {dig}, model {args.model}: {len(tasks)} tasks, "
          f"{len(tasks) - len(todo)} cached, {len(todo)} to request")

    if todo:
        if not os.environ.get("TYPESAFE_API_KEY"):
            raise SystemExit("TYPESAFE_API_KEY is not set")
        from typesafe_sdk import TypeSafeClient
        questions = d.sdk_questions(DIRECT)
        lock = threading.Lock()
        first_written = first_path.exists()
        with (TypeSafeClient(model=args.model) as client, ans_path.open("a") as af,
              req_path.open("a") as rf, err_path.open("a") as ef):
            def run(t: dict) -> None:
                nonlocal first_written
                state = {"instruction": t["instruction"]}
                req = {"task": t["task"], "model": args.model, "state": state,
                       "questions": DIRECT}
                with lock:
                    rf.write(json.dumps(req, ensure_ascii=False) + "\n")
                    rf.flush()
                    if not first_written:
                        first_path.write_text(json.dumps(req, indent=2, ensure_ascii=False))
                        print("=== first full request ===")
                        print(json.dumps(req, indent=2, ensure_ascii=False))
                        print("=== end first request ===")
                        first_written = True
                try:
                    raw = d.ask(client, state, questions)
                except RuntimeError as e:
                    with lock:
                        ef.write(json.dumps({"task": t["task"], "error": str(e)}) + "\n")
                        ef.flush()
                    print(f"  ERROR {t['task']}: {e}", file=sys.stderr)
                    return
                with lock:
                    af.write(json.dumps({"task": t["task"], "model": args.model,
                                         "questions_digest": dig, "answers": raw}) + "\n")
                    af.flush()
                    answers[t["task"]] = raw

            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                list(pool.map(run, todo))
        print(f"requests -> {req_path}\nfirst request -> {first_path}")

    print(f"\n{'task':36}{'expert min':>11}{'E[level]':>10}  probabilities")
    for t in tasks:
        if t["task"] in answers:
            a = answers[t["task"]]["difficulty"]
            probs = " ".join(f"{p:.2f}" for p in a.get("probabilities", {}).values())
            print(f"{t['task']:36}{str(t['expert_min']):>11}{a['score'] + 1:10.2f}  {probs}")

    if len(answers) >= 2:
        report(tasks, answers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
