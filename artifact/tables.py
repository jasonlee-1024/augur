"""Tables IV and V of the paper from the 10-run pass rates.

    uv run python artifact/tables.py

Table IV: the 300 tasks sorted by their 9B pass rate and cut into four levels of 75 (L1 easiest);
ties broken in seed-0 shuffled order. Pass rate of each model per level.
Table V: goodput per GPU-hour of all 27B, all 9B and the best (oracle) routing that sends L2 and
L3 to 27B and L1 and L4 to 9B, with each model at its calibrated capacity (27B: 24, 9B: 40
concurrent tasks per GPU) and each task taking its mean task time from passrate_times.json.
A task on model m uses time_m / capacity_m GPU-seconds, so
throughput = tasks / GPU-hours and goodput = solved tasks / GPU-hours.
"""

import json
import random
from pathlib import Path

R = Path(__file__).with_name("results")
CAP = {"27b": 24, "9b": 40}
rows = [json.loads(l) for l in (R / "passrate.jsonl").read_text().splitlines() if l.strip()]
times = json.loads((R / "passrate_times.json").read_text())

shuffled = rows[:]
random.Random(0).shuffle(shuffled)  # ties broken in seed-0 shuffled order
order = sorted(shuffled, key=lambda r: -r["9b"]["pass_rate"])
levels = [order[i * 75:(i + 1) * 75] for i in range(4)]
print("Table IV: pass rate by level of the 9B pass rate")
for k, lv in enumerate(levels + [rows]):
    p9 = sum(r["9b"]["pass_rate"] for r in lv) / len(lv)
    p27 = sum(r["27b"]["pass_rate"] for r in lv) / len(lv)
    name = f"L{k + 1}" if k < 4 else "All"
    print(f"  {name:4s} 9B {p9:6.1%}  27B {p27:6.1%}  27B-9B {100 * (p27 - p9):+5.1f} pt")


def plan(assign: dict) -> tuple[float, float, float]:
    gpu_s = solved = 0.0
    for r in rows:
        m = assign[r["instance_id"]]
        gpu_s += times[m][r["instance_id"]] / CAP[m]
        solved += r[m]["pass_rate"]
    h = gpu_s / 3600
    return len(rows) / h, solved / h, solved / len(rows)


lvl = {r["instance_id"]: k for k, lv in enumerate(levels) for r in lv}
print("Table V: goodput per GPU-hour")
for name, assign in [("All 27B", {r["instance_id"]: "27b" for r in rows}),
                     ("All 9B", {r["instance_id"]: "9b" for r in rows}),
                     ("Best, by 9B pass rate", {i: "27b" if k in (1, 2) else "9b"
                                                for i, k in lvl.items()})]:
    thr, good, suc = plan(assign)
    print(f"  {name:22s} throughput {thr:6.1f}  goodput {good:6.1f}  success {suc:.1%}")
