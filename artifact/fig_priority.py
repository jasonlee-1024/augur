"""Mean and p90 task time over the arrival rate, FCFS baseline vs priority v3, side by side.

Run:  uv run python artifact/figures.py   (or this file directly)
      -> artifact/figures/fig_priority_mean_p90.png

Data: artifact/results/priority/ (copied from trace/raw/load_test_system/priority/)
      {baseline,v3}/{base,rem}_<rate>_r<n>
(27B on 1 H200, Poisson arrivals with seed 0, 200 tasks; see that folder's README.md).
v3: remaining time, a = 800 s. Per run: mean and p90 of session time (end - arrival) over
sessions arriving between 15 min after the first arrival and 15 min before the last one.
Per rate: the mean over its repeats (r1, r2). FCFS at 147/h uses the 2026-12-10 reruns
(base_147_deprecated_* excluded as outliers).
"""

import json
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).with_name("results") / "priority"
OUT = Path(__file__).with_name("figures") / "fig_priority_mean_p90.png"
RATES = [134, 147, 160, 180, 200]
WINDOW_S = 900
POLICIES = [  # (key, folder, prefix, legend label, color)
    ("base", "baseline", "base", "FCFS (no priority)", "#9AA5B1"),
    ("v3", "v3", "rem", "Predicted remaining time", "#3266B8"),
]
INK, MUTED, GRID, SURFACE = "#1B2533", "#5B6B80", "#E3E8EF", "#FFFFFF"


def run_times(run_dir: Path) -> list[float]:
    sessions = [json.loads(l) for l in open(run_dir / "sessions.jsonl") if l.strip()]
    arrivals = [s["arrival"] for s in sessions]
    lo, hi = min(arrivals) + WINDOW_S, max(arrivals) - WINDOW_S
    return [s["end"] - s["arrival"] for s in sessions if lo <= s["arrival"] <= hi]


def rate_stat(folder: str, prefix: str, rate: int, stat) -> float:
    runs = sorted((ROOT / folder).glob(f"{prefix}_{rate}_r*"))  # skips *_deprecated_*
    return st.mean(stat(run_times(r)) for r in runs)


STATS = [("Mean task time", st.mean), ("p90 task time", lambda t: float(np.percentile(t, 90)))]
data = {name: {key: [rate_stat(folder, prefix, r, fn) for r in RATES]
               for key, folder, prefix, _, _ in POLICIES} for name, fn in STATS}


def pct(change: float) -> str:
    return f"{change:+.0%}".replace("-", "−")


for name, _ in STATS:
    print(name)
    for r, b, v in zip(RATES, data[name]["base"], data[name]["v3"]):
        print(f"  {r}/h  FCFS {b:6.0f} s  v3 {v:6.0f} s  {pct(v / b - 1)}")

plt.rcParams.update({"font.family": "Arial", "font.size": 10.5})
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), dpi=432)
fig.patch.set_facecolor(SURFACE)
for ax, (name, _) in zip(axes, STATS):
    ax.set_facecolor(SURFACE)
    d = data[name]
    ymax = max(max(v) for v in d.values())
    step = 500 if ymax < 3000 else 1000
    for key, _, _, label, color in POLICIES:
        ax.plot(RATES, d[key], color=color, linewidth=2.2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label, zorder=3)
    for r, b, v in zip(RATES, d["base"], d["v3"]):
        ax.annotate(f"{b:.0f}", (r, b), xytext=(0, 8), textcoords="offset points", ha="center",
                    va="bottom", fontsize=9, color=MUTED)
        ax.annotate(f"{v:.0f}\n{pct(v / b - 1)}", (r, v), xytext=(0, -7),
                    textcoords="offset points", ha="center", va="top", fontsize=9, color=INK,
                    fontweight="bold", linespacing=1.0)
    ax.set_title(name, color=INK, fontsize=12, fontweight="bold", loc="left", pad=8)
    ax.set_xticks(RATES, [f"{r}/h" for r in RATES], color=INK)
    ax.set_xlim(RATES[0] - 8, RATES[-1] + 8)
    ax.set_xlabel("Arrival rate (tasks per hour)", color=INK)
    ax.set_ylim(0, ymax * 1.3)
    ax.set_yticks(np.arange(0, ymax * 1.3, step))
    ax.tick_params(axis="y", colors=MUTED, length=0)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
for ax in axes:
    ax.set_ylabel("Task time (s)", color=INK)
axes[0].legend(frameon=False, loc="upper left", fontsize=10, labelcolor=INK)
fig.text(0.01, 0.01, "Mean of 2 runs per point. FCFS at 147/h: 2 reruns "
         "(first 2 runs excluded as outliers).", fontsize=8, color=MUTED, ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=2.0)
fig.savefig(OUT, facecolor=SURFACE)
print(f"wrote {OUT}")
