#!/usr/bin/env python3
"""Baseline: ask Jev one direct difficulty question per SWE-bench Verified task.

Compared with the 4-question method in difficulty_jev.py (scope, reasoning,
multi_function, domain), on the same task sample (random 300, seed 0).

One request per task: state {repo, issue}, one Score question whose four levels
follow the rubric SWE-bench Verified annotators used for the four labels. The
difficulty score is the expected level, converted to a 0-100 percentile over the
tasks answered.

Outputs (results/difficulty/direct/):
  answers_<digest>.jsonl     one line per task: raw answer (all probabilities)
  requests_<digest>.jsonl    every request exactly as sent
  errors_<digest>.jsonl      failed calls (never recorded as answers)
  first_request_<digest>.json  the first request, full and readable

    uv run python predictor/eval/difficulty_jev_direct.py --limit 5
    uv run python predictor/eval/difficulty_jev_direct.py          # all 300
    uv run python predictor/eval/difficulty_jev_direct.py --rest   # other 200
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
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import difficulty_jev as d  # noqa: E402

OUT_DIR = d.OUT_DIR / "direct"
FOUR_Q_ANSWERS = d.OUT_DIR / "answers_d8cbbc3f.jsonl"
FOUR_Q = ["scope", "reasoning", "multi_function", "domain"]

# --- The one question (wording lives here only) --------------------------------

DIRECT = {
    "difficulty": {
        "type": "score",
        # Wording follows OpenAI's SWE-bench Verified difficulty annotation
        # ("Introducing SWE-bench Verified", 2024): the time for an experienced
        # engineer, given a few hours with the codebase, to write the patch.
        "instructions": "How long would it take an experienced software engineer who "
                        "has had a few hours to familiarize themselves with `repo` to "
                        "write a patch solving `issue`?",
        "criteria": [
            "Less than 15 minutes, e.g., a trivial change adding some assertions "
            "to a function.",
            "15 minutes to 1 hour, e.g., a small change that requires a bit of "
            "thought.",
            "1 to 4 hours, e.g., substantially rewriting a function or editing "
            "multiple files.",
            "More than 4 hours, e.g., a very esoteric issue that clearly requires a "
            "substantial amount of research to fix, changing more than 100 lines "
            "of code.",
        ],
    }
}


# Ablations: the same four levels with only the time, or only the example.
_ENGINEER = ("an experienced software engineer who has had a few hours to "
             "familiarize themselves with `repo`")
VARIANTS = {
    "full": DIRECT,
    "time": {"difficulty": {
        "type": "score",
        "instructions": f"How long would it take {_ENGINEER} to write a patch "
                        "solving `issue`?",
        "criteria": ["Less than 15 minutes.", "15 minutes to 1 hour.",
                     "1 to 4 hours.", "More than 4 hours."],
    }},
    "example": {"difficulty": {
        "type": "score",
        "instructions": f"How difficult is it for {_ENGINEER} to write a patch "
                        "solving `issue`?",
        "criteria": [
            "A trivial change adding some assertions to a function.",
            "A small change that requires a bit of thought.",
            "Substantially rewriting a function or editing multiple files.",
            "A very esoteric issue that clearly requires a substantial amount of "
            "research to fix, changing more than 100 lines of code.",
        ],
    }},
}


# --- Metrics ---------------------------------------------------------------------

def percentile(x: np.ndarray) -> np.ndarray:
    """0-100: share of the other tasks this one is ranked above (ties averaged)."""
    if len(x) < 2:
        return np.full(len(x), 50.0)
    return (rankdata(x) - 1) / (len(x) - 1) * 100


def strict_pairwise(pred: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Among pairs with different human labels, share ordered the same way.

    A pair the predictor ties counts as half, so a constant predictor gets 0.5.
    """
    dp = np.sign(pred[:, None] - pred[None, :])
    dy = np.sign(y[:, None] - y[None, :])
    differ = dy > 0
    n = int(differ.sum())
    if n == 0:
        return float("nan"), 0
    return float(((dp[differ] > 0) + 0.5 * (dp[differ] == 0)).mean()), n


def four_q_score(tasks: list[dict]) -> np.ndarray | None:
    if not FOUR_Q_ANSWERS.exists():
        return None
    ans = {}
    for line in FOUR_Q_ANSWERS.read_text().splitlines():
        r = json.loads(line)
        ans[r["instance_id"]] = r["answers"]
    if any(t["instance_id"] not in ans for t in tasks):
        return None
    X = np.array([[a[k]["score"] if a[k]["type"] == "score" else a[k]["noul"]
                   for k in FOUR_Q] for a in (ans[t["instance_id"]] for t in tasks)])
    sd = X.std(0)
    sd[sd == 0] = 1
    return ((X - X.mean(0)) / sd).sum(1)


def report(tasks: list[dict], direct: np.ndarray) -> None:
    y = np.array([d.HUMAN_LEVELS.index(t["difficulty"]) for t in tasks])
    preds = {
        "Random": None,
        "Instruction length": np.array(
            [d.code_features(t["problem_statement"])["approx_tokens"] for t in tasks], float),
        "Jev direct (1 question)": direct,
        "Jev 4 questions": four_q_score(tasks),
    }
    print(f"\nn={len(y)}  labels: " + "  ".join(
        f"{lvl}={int((y == i).sum())}" for i, lvl in enumerate(d.HUMAN_LEVELS)))

    print(f"\n{'predictor':28}{'strict pairwise':>16}{'Spearman':>10}")
    for name, p in preds.items():
        if name == "Random":
            print(f"{name:28}{0.5:16.3f}{'':>10}")
            continue
        if p is None:
            continue
        s, npairs = strict_pairwise(p, y)
        rho = spearmanr(p, y)[0] if len(set(p)) > 1 else float("nan")
        print(f"{name:28}{s:16.3f}{rho:10.3f}")
    print(f"({npairs} pairs with different human labels)")

    print("\naverage difficulty score (0-100 percentile) by human label")
    names = ["length", "direct"]
    cols = [percentile(preds["Instruction length"]), percentile(direct)]
    if preds["Jev 4 questions"] is not None:
        names.append("4-question")
        cols.append(percentile(preds["Jev 4 questions"]))
    print(f"{'human label':18}{'tasks':>6}" + "".join(
        f"{n + ' avg':>16}{'p50':>7}" for n in names))
    for i, lvl in enumerate(d.HUMAN_LEVELS):
        sel = y == i
        if not sel.any():
            continue
        line = f"{lvl:18}{int(sel.sum()):6}"
        for c in cols:
            line += f"{c[sel].mean():16.1f}{np.median(c[sel]):7.1f}"
        print(line)

    print("\ndirect answer: distribution of the expected level (1-4)")
    lv = direct + 1
    print(f"  expected level: min {lv.min():.2f}  p25 {np.percentile(lv, 25):.2f}  "
          f"p50 {np.median(lv):.2f}  p75 {np.percentile(lv, 75):.2f}  max {lv.max():.2f}")


# --- Main ------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", choices=list(VARIANTS), default="full",
                    help="full (time + example), time only, or example only")
    ap.add_argument("--rest", action="store_true",
                    help="use the tasks NOT in the sample (held-out set)")
    ap.add_argument("--limit", type=int, default=0,
                    help="only use the first K tasks of the sample (0 = all)")
    ap.add_argument("--model", default="jev-1.14.0")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    question = VARIANTS[args.variant]
    dig = d.digest(question)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    answers_path = OUT_DIR / f"answers_{dig}.jsonl"
    requests_path = OUT_DIR / f"requests_{dig}.jsonl"
    errors_path = OUT_DIR / f"errors_{dig}.jsonl"
    first_path = OUT_DIR / f"first_request_{dig}.json"

    tasks = d.load_tasks(args.n, args.seed, args.rest)
    if args.limit:
        tasks = tasks[:args.limit]

    done: dict[str, dict] = {}
    if answers_path.exists():
        for line in answers_path.read_text().splitlines():
            rec = json.loads(line)
            if rec["model"] == args.model:
                done[rec["instance_id"]] = rec
    todo = [t for t in tasks if t["instance_id"] not in done]
    print(f"variant {args.variant}, question {dig}, model {args.model}: {len(tasks)} tasks, "
          f"{len(tasks) - len(todo)} cached, {len(todo)} to request")

    if todo:
        if not os.environ.get("TYPESAFE_API_KEY"):
            raise SystemExit("TYPESAFE_API_KEY is not set")
        from typesafe_sdk import TypeSafeClient
        questions = d.sdk_questions(question)
        lock = threading.Lock()
        first_written = first_path.exists()

        with (TypeSafeClient(model=args.model) as client,
              answers_path.open("a") as ans_f, requests_path.open("a") as req_f,
              errors_path.open("a") as err_f):

            def run(task: dict) -> None:
                nonlocal first_written
                state = {"repo": task["repo"], "issue": task["problem_statement"]}
                request = {"instance_id": task["instance_id"], "model": args.model,
                           "state": state, "questions": question}
                with lock:
                    req_f.write(json.dumps(request, ensure_ascii=False) + "\n")
                    req_f.flush()
                    if not first_written:
                        first_path.write_text(json.dumps(request, indent=2,
                                                         ensure_ascii=False))
                        print("=== first full request ===")
                        print(json.dumps(request, indent=2, ensure_ascii=False))
                        print("=== end first request ===")
                        first_written = True
                try:
                    raw = d.ask(client, state, questions)
                except RuntimeError as e:
                    with lock:
                        err_f.write(json.dumps({"instance_id": task["instance_id"],
                                                "error": str(e)}) + "\n")
                        err_f.flush()
                    print(f"  ERROR {task['instance_id']}: {e}", file=sys.stderr)
                    return
                rec = {"instance_id": task["instance_id"], "model": args.model,
                       "questions_digest": dig, "answers": raw}
                with lock:
                    ans_f.write(json.dumps(rec) + "\n")
                    ans_f.flush()
                    done[task["instance_id"]] = rec

            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                list(pool.map(run, todo))
        print(f"requests -> {requests_path}\nfirst request -> {first_path}")

    answered = [t for t in tasks if t["instance_id"] in done]
    print(f"\n{'instance_id':40}{'human':>18}{'E[level]':>10}  probabilities")
    for t in answered:
        a = done[t["instance_id"]]["answers"]["difficulty"]
        probs = " ".join(f"{p:.2f}" for p in a.get("probabilities", {}).values())
        print(f"{t['instance_id']:40}{t['difficulty']:>18}{a['score'] + 1:10.2f}  {probs}")

    direct = np.array([done[t["instance_id"]]["answers"]["difficulty"]["score"]
                       for t in answered])
    if len(answered) >= 2:
        report(answered, direct)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
