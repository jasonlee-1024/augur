"""Poster figure: how well Clef predictions track the ground truth (Spearman rho).

Run:  uv run python artifact/figures.py   -> artifact/figures/fig_predictability.png

Data (300 SWE-bench Verified tasks, 10 runs per model):
- difficulty vs success rate: Clef issue-only difficulty vs (1 - pass rate),
  docs/predict/difficulty_prediction_analysis.md section 1.
- task length vs task time: the same difficulty score vs mean session time, same table.
- remaining time vs remaining time: Difficulty x (1 - Q2) vs actual remaining time, pooled
  over all mid-session checkpoints (27B: steps 20/40/60, n=831,
  modal/logs/clef-progress-steps-20261207-150946; 9B: steps 20-100, n=1309,
  modal/logs/clef-progress-9b-r1-steps-20261208-144934).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).with_name("figures") / "fig_predictability.png"

GROUPS = [  # what is predicted (each bar: prediction vs its actual value)
    "Success rate",
    "Task length",
    "Remaining time",
]
SERIES = {  # model -> rho per group; colors validated (dataviz validate_palette.js, light)
    "9B": ([0.388, 0.581, 0.670], "#E0913A"),
    "27B": ([0.340, 0.590, 0.746], "#3266B8"),
}
INK, MUTED, GRID, SURFACE = "#1B2533", "#5B6B80", "#E3E8EF", "#FFFFFF"

# Sized for a ~460px-wide poster slot: 5.0 in wide -> ~92 px/in, so 10.5 pt ~ 13 px there.
plt.rcParams.update({"font.family": "Arial", "font.size": 10.5})
fig, ax = plt.subplots(figsize=(5.0, 3.4), dpi=432)
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)

x = np.arange(len(GROUPS))
width = 0.36
for i, (model, (vals, color)) in enumerate(SERIES.items()):
    pos = x + (i - 0.5) * width
    bars = ax.bar(pos, vals, width, color=color, edgecolor=SURFACE, linewidth=2,
                  label=model, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center",
                va="bottom", fontsize=10.5, color=INK, fontweight="bold")

ax.set_xticks(x, GROUPS, color=INK, fontsize=10.5)
ax.set_xlabel("Prediction target", color=MUTED, fontsize=10, labelpad=6)
ax.set_ylim(0, 1.0)  # headroom above 0.8 for the legend
ax.set_yticks(np.arange(0, 0.91, 0.2))
ax.set_ylabel("Spearman ρ", color=INK, fontsize=10.5)
ax.tick_params(axis="y", colors=MUTED, length=0)
ax.tick_params(axis="x", length=0, pad=6)
ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(MUTED)

ax.set_title("Predicting how long beats predicting whether", color=INK, fontsize=12.5,
             fontweight="bold", loc="left", pad=10)
ax.legend(frameon=False, loc="upper left", fontsize=10.5, labelcolor=INK, ncols=2)

fig.tight_layout()
fig.savefig(OUT, facecolor=SURFACE)
print(f"wrote {OUT}")
