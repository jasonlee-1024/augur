#!/usr/bin/env python3
"""Predict Terminal-Bench 2 task difficulty from the instruction with Jev.

Implements augur/difficulty_prediction_terminal_bench.md. One request per task
carries `instruction` and all questions; the difficulty score is the
equal-weight sum of the z-scored scored answers (all phrased so higher = harder).
Targets: expert_time_estimate_min (primary), junior time, difficulty label.

    # once: extract tasks from a clone of laude-institute/terminal-bench-2
    uv run python predictor/eval/difficulty_jev_tb.py --tb-repo /path/to/terminal-bench-2
    # afterwards
    uv run python predictor/eval/difficulty_jev_tb.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import difficulty_jev as d  # noqa: E402  (ask, sdk_questions, digest, OUT_DIR)

DATA = d.HERE / "data" / "terminal_bench2.jsonl"
OUT_DIR = d.OUT_DIR / "terminal_bench"
LABELS = ["easy", "medium", "hard"]

# --- Questions (all wording lives here) ---------------------------------------

TASK_KIND = {
    "configure_or_operate": "Install, configure, or run existing software or services.",
    "write_program": "Write a new program or script from scratch.",
    "modify_existing_code": "Fix, extend, or port code that already exists in the environment.",
    "recover_or_analyze_data": "Extract, recover, or analyze data, files, or binaries.",
    "train_or_optimize": "Train a model or tune something until it meets a target.",
    "solve_problem": "Solve a puzzle, a math problem, or a game.",
}

SCORES = {
    "deliverable_size": (
        "How much has to be built or changed to complete `instruction`?",
        ["A few commands or a one-line change.",
         "A short script or a handful of configuration edits.",
         "A complete program or changes across several files.",
         "A substantial system with several interacting components."],
    ),
    "stages": (
        "How many dependent stages does `instruction` require, where each needs "
        "the previous one to work?",
        ["One stage.",
         "Two or three stages, e.g., install a tool, then run it.",
         "Several stages, e.g., build a dependency, configure it, run a pipeline, "
         "then check the output.",
         "A long pipeline where a failure late on means revisiting earlier stages."],
    ),
    "domain": (
        "How specialized is the knowledge `instruction` requires?",
        ["General shell and scripting knowledge is enough.",
         "Knowing a standard tool well, e.g., git, Docker, nginx, or SQL.",
         "Knowledge of a specialized area, e.g., cryptography, compilers, networking "
         "protocols, or statistics.",
         "Expert or research-level knowledge, e.g., implementing a published "
         "algorithm or reverse-engineering a binary."],
    ),
    "reasoning": (
        "How much reasoning does the core of `instruction` take?",
        ["Follow the steps the instruction gives.",
         "Simple logic, one or two steps.",
         "Work out a non-obvious approach before implementing it.",
         "Design an algorithm, derive math, or reason about many interacting cases."],
    ),
}

NOULS = {
    "hidden_facts": (
        "Does completing `instruction` require discovering facts about the "
        "environment that it does not state?",
        "Facts must be discovered, e.g., an unknown file format, hidden "
        "configuration, or how a given binary behaves.",
        "Everything needed is stated in `instruction` or is standard knowledge.",
    ),
    "quantitative_target": (
        "Does `instruction` set a quantitative target the result must reach?",
        "A number must be reached, e.g., an accuracy, a speed, a size limit, or a "
        "score threshold.",
        "Success is a correct output or a working setup.",
    ),
    "build_from_source": (
        "Does `instruction` require compiling or building software from source?",
        "Building a project, a library, or a toolchain is part of the task.",
        "Prebuilt packages or interpreted code are enough.",
    ),
    "external_method": (
        "Does `instruction` require implementing a method from a paper, a "
        "standard, or a technical specification?",
        "The method is defined in an external source the solution must follow.",
        "The method is common or is fully described in `instruction`.",
    ),
    "long_running": (
        "Does `instruction` involve a computation that takes a long time to run, "
        "such as training or a large build?",
        "A run takes long enough that a failed attempt costs significant time.",
        "Each attempt runs quickly.",
    ),
}

SCORED = list(SCORES) + list(NOULS)


def wire_questions() -> dict:
    q = {"task_kind": {"type": "choice",
                       "instructions": "What does `instruction` mainly ask for?",
                       "criteria": TASK_KIND}}
    for name, (text, levels) in SCORES.items():
        q[name] = {"type": "score", "instructions": text, "criteria": levels}
    for name, (text, true, false) in NOULS.items():
        q[name] = {"type": "noul", "instructions": text,
                   "criteria": {"true": true, "false": false}}
    return q


def value(ans: dict, k: str) -> float:
    a = ans[k]
    return a["score"] + 1 if a["type"] == "score" else a["noul"]


# --- Data ------------------------------------------------------------------------

def extract(repo: Path) -> None:
    rows = []
    for toml in sorted(repo.glob("*/task.toml")):
        meta = tomllib.loads(toml.read_text()).get("metadata", {})
        rows.append({
            "task": toml.parent.name,
            "instruction": (toml.parent / "instruction.md").read_text(),
            "difficulty": meta.get("difficulty"),
            "category": meta.get("category"),
            "expert_min": meta.get("expert_time_estimate_min"),
            "junior_min": meta.get("junior_time_estimate_min"),
        })
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"extracted {len(rows)} tasks -> {DATA}")


def code_features(text: str) -> dict:
    return {"approx_tokens": round(len(text) / 4),
            "code_blocks": text.count("```") // 2,
            "paths": len(re.findall(r"(?<![\w.])/(?:[\w.-]+/)*[\w.-]+", text))}


# --- Evaluation ------------------------------------------------------------------

def pairwise(pred, y):
    """Pairs where pred ranks A above B (pred ties skipped); see fit_difficulty.py."""
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    dp = np.sign(pred[:, None] - pred[None, :])
    dy = np.sign(y[:, None] - y[None, :])
    above = dp > 0
    differ = above & (dy != 0)
    off = ~np.eye(len(y), dtype=bool)
    return ((dy[above] >= 0).mean(), (dy[differ] > 0).mean(),
            (1 + (dy[off] == 0).mean()) / 2)


def zsum(M: np.ndarray) -> np.ndarray:
    sd = M.std(0)
    sd[sd == 0] = 1
    return ((M - M.mean(0)) / sd).sum(1)


def loo_ridge(X, y):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pred = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
        m.fit(X[tr], y[tr])
        pred[i] = m.predict(X[i:i + 1])[0]
    return pred


def report(tasks: list[dict], answers: dict) -> None:
    from scipy.stats import spearmanr
    rows = [t for t in tasks if t["task"] in answers and t["expert_min"]]
    A = [answers[t["task"]] for t in rows]
    X = np.array([[value(a, k) for k in SCORED] for a in A])
    expert = np.log([t["expert_min"] for t in rows])
    junior = np.log([t["junior_min"] for t in rows])
    label = np.array([LABELS.index(t["difficulty"]) for t in rows])
    length = np.array([code_features(t["instruction"])["approx_tokens"] for t in rows], float)

    print(f"\nn={len(rows)} tasks with expert time")
    print(f"\nper question, Spearman with expert time:")
    for j, k in enumerate(SCORED):
        print(f"  {k:20} {spearmanr(X[:, j], expert)[0]:+.3f}")

    preds = {
        "all 9 questions, equal weights (z-sum)": zsum(X),
        "4 Score questions, equal weights": zsum(X[:, :4]),
        "all 9, fitted (leave-one-out)": loo_ridge(X, expert),
        "instruction length (baseline)": length,
    }
    _, _, chance = pairwise(length, expert)
    print(f"\n{'predictor':40}{'rho exp':>8}{'rho jun':>8}{'rho lbl':>8}"
          f"{'lenient':>9}{'strict':>8}")
    print(f"{'random ranking':40}{0:8.3f}{0:8.3f}{0:8.3f}{chance:9.3f}{0.5:8.3f}")
    for name, p in preds.items():
        le, st, _ = pairwise(p, expert)
        print(f"{name:40}{spearmanr(p, expert)[0]:8.3f}{spearmanr(p, junior)[0]:8.3f}"
              f"{spearmanr(p, label)[0]:8.3f}{le:9.3f}{st:8.3f}")
    print("\n(rho exp / rho jun: Spearman with expert / junior time; rho lbl: with "
          "easy<medium<hard; lenient/strict: pairwise agreement with expert time)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tb-repo", type=Path, help="clone of terminal-bench-2 to extract")
    ap.add_argument("--model", default="jev-1.14.0")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.tb_repo:
        extract(args.tb_repo)
    if not DATA.exists():
        raise SystemExit("no task data; pass --tb-repo once")
    tasks = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    if args.limit:
        tasks = tasks[:args.limit]

    wire = wire_questions()
    dig = d.digest(wire)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ans_path = OUT_DIR / f"answers_{dig}.jsonl"
    req_path = OUT_DIR / f"requests_{dig}.jsonl"
    err_path = OUT_DIR / f"errors_{dig}.jsonl"
    first_path = OUT_DIR / f"first_request_{dig}.json"

    answers = {}
    if ans_path.exists():
        for line in ans_path.read_text().splitlines():
            r = json.loads(line)
            if r["model"] == args.model:
                answers[r["task"]] = r["answers"]
    todo = [t for t in tasks if t["task"] not in answers]
    print(f"questions {dig}, model {args.model}: {len(tasks)} tasks, "
          f"{len(tasks) - len(todo)} cached, {len(todo)} to request")

    if todo:
        if not os.environ.get("TYPESAFE_API_KEY"):
            raise SystemExit("TYPESAFE_API_KEY is not set")
        from typesafe_sdk import TypeSafeClient
        questions = d.sdk_questions(wire)
        lock = threading.Lock()
        first_written = first_path.exists()
        with (TypeSafeClient(model=args.model) as client, ans_path.open("a") as af,
              req_path.open("a") as rf, err_path.open("a") as ef):
            def run(t: dict) -> None:
                nonlocal first_written
                state = {"instruction": t["instruction"]}
                req = {"task": t["task"], "model": args.model, "state": state,
                       "questions": wire}
                with lock:
                    rf.write(json.dumps(req, ensure_ascii=False) + "\n")
                    rf.flush()
                    if not first_written:
                        first_path.write_text(json.dumps(req, indent=2, ensure_ascii=False))
                        first_written = True
                try:
                    raw = d.ask(client, state, questions)
                except RuntimeError as e:
                    with lock:
                        ef.write(json.dumps({"task": t["task"], "error": str(e)}) + "\n")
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

    report(tasks, answers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
