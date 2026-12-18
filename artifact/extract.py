"""Extract the machine-readable results behind the paper's figures from the raw traces.

Run (needs the raw traces in trace/raw, about 23 GB, not in git):
    uv run python artifact/extract.py

Writes artifact/results/ (small, checked in):
  priority/<policy>/<run>/{sessions.jsonl,run_config.json}
      every priority run: per-task arrival, end, exit status (FCFS = baseline/, v1, v2, v3)
  routing_configs/<suite>/<run>/run_config.json   configuration of every routing run
  passrate.jsonl   per-task pass rate of each model over 10 runs (300 tasks)
  passrate_times.json   per-task mean task time of each model over the same 10 runs
  routing.json
      per concurrency point: throughput (tasks/h), success rate, goodput, mean task time (s)
      - "9b", "27b": single-model load tests on ONE H200 (load_test_single/*-load-20261203-v2);
        steady window = [first LLM call + ramp + 300 s, first LLM call + duration];
        throughput = tasks ending in the window (any exit but DeadlineReached) per hour;
        mean time = N x window / those tasks (Little's law); success = the model's pass rate
        over 10 runs of 300 tasks (passrate/round1), since the load tests were not scored.
      - "da": difficulty-aware routing, 27B + 9B on TWO H200s (load_test_system/route/round*);
        every task scored; the last N tasks to start are dropped (they overlap the drain);
        mean time = mean task time of the rest; throughput = N x 3600 / mean time.
"""

import json
import shutil
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "trace/raw"
OUT = Path(__file__).with_name("results")
WARMUP_S = 300
SKIP = {"9b": {44}}  # concurrency points left out of the paper's figures


def jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def priority() -> int:
    n = 0
    for cfg in sorted((RAW / "load_test_system/priority").glob("*/*/run_config.json")):
        run = cfg.parent
        dst = OUT / "priority" / run.parent.name / run.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("sessions.jsonl", "run_config.json"):
            shutil.copy2(run / f, dst / f)
        n += 1
    return n


def pass_rate(tag: str) -> float:
    rows = jsonl(RAW / "passrate/round1/passrate-pass-20261205.jsonl")
    return sum(r[tag]["resolved"] for r in rows) / sum(r[tag]["runs"] for r in rows)


def single(tag: str) -> list[dict]:
    succ, out = pass_rate(tag), []
    for d in RAW.glob(f"load_test_single/swe-{tag}-c*-l2-load-20261203-v2"):
        cfg = json.loads((d / "run_config.json").read_text())
        n = cfg["workers"]
        if n in SKIP.get(tag, ()):
            continue
        s = jsonl(d / "sessions.jsonl")
        first = min(x["llm_start"] for x in jsonl(d / "steps.jsonl"))
        t0, t1 = first + cfg["ramp_s"] + WARMUP_S, first + cfg["duration_s"]
        done = [x for x in s if x["exit_status"] != "DeadlineReached" and t0 <= x["end"] < t1]
        thr = len(done) * 3600 / (t1 - t0)
        out.append({"N": n, "gpus": 1, "thr": thr, "suc": succ, "good": thr * succ,
                    "mean": n * (t1 - t0) / len(done), "run": d.name})
    return sorted(out, key=lambda r: r["N"])


def da() -> list[dict]:
    out = []
    for d in sorted(RAW.glob("load_test_system/route/round*/swe-da-c*")):
        if "smoke" in d.name:
            continue
        cfg = json.loads((d / "run_config.json").read_text())
        n = cfg["workers"]
        ev = json.loads((d / "eval.json").read_text())
        s = sorted((x for x in jsonl(d / "sessions.jsonl") if x.get("model")),
                   key=lambda x: x["start"])[:-n]
        suc = sum(ev[x["instance_id"]]["resolved"] for x in s) / len(s)
        mean = st.mean(x["elapsed_s"] for x in s)
        thr = n * 3600 / mean
        out.append({"N": n, "gpus": 2, "round": d.parent.name, "thr": thr, "suc": suc,
                    "good": thr * suc, "mean": mean, "tasks": len(s), "run": d.name})
    return sorted(out, key=lambda r: (r["N"], r["round"]))


def configs() -> int:
    """Run configs of the routing runs (manifest) and the per-task pass rates (success)."""
    n = 0
    for cfg in list(RAW.glob("load_test_single/*/run_config.json")) + \
            list(RAW.glob("load_test_system/route/round*/swe-da-c*/run_config.json")):
        dst = OUT / "routing_configs" / cfg.parent.parent.name / cfg.parent.name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cfg, dst / "run_config.json")
        n += 1
    shutil.copy2(RAW / "passrate/round1/passrate-pass-20261205.jsonl", OUT / "passrate.jsonl")
    # mean task time per task and model over the 10 pass-rate runs (oracle goodput, Table V)
    times: dict = {}
    for d in RAW.glob("passrate/round1/swe-*-r*-pass-20261205"):
        tag = d.name.split("-")[1]
        for x in jsonl(d / "sessions.jsonl"):
            times.setdefault(tag, {}).setdefault(x["instance_id"], []).append(x["elapsed_s"])
    (OUT / "passrate_times.json").write_text(json.dumps(
        {t: {i: st.mean(v) for i, v in sorted(m.items())} for t, m in times.items()}, indent=0))
    return n


if __name__ == "__main__":
    print(f"priority runs: {priority()}")
    print(f"routing configs: {configs()}")
    res = {"9b": single("9b"), "27b": single("27b"), "da": da()}
    (OUT / "routing.json").write_text(json.dumps(res, indent=1))
    for k, rows in res.items():
        for r in rows:
            print(f"{k:3s} c{r['N']:<3d} {r.get('round', ''):7s} thr {r['thr']:6.1f}  "
                  f"suc {r['suc']:.1%}  good {r['good']:6.1f}  mean {r['mean']:5.0f}")
    print(f"wrote {OUT}")
