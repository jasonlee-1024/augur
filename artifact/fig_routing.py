"""Routing figures (throughput/goodput, mean task time, best goodput) from artifact/results/routing.json.

Run:  uv run python artifact/figures.py   -> artifact/figures/fig_sweep_*.png
See artifact/extract.py for how each number is computed from the raw traces.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).with_name("figures")

WARMUP_S = 300
INK, MUTED, GRID, SURFACE = "#1B2533", "#5B6B80", "#E3E8EF", "#FFFFFF"
C27, C9, CDA = "#3266B8", "#E0913A", "#1BAF7A"  # as in poster/fig_routing.py
SKIP = {"9b": {44}}  # single-GPU concurrency points left out of the figures
REPLICAS = 2  # baselines shown as two one-H200 replicas


def jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def load(key: str) -> dict:
    """Per-point results from artifact/results/routing.json (made by artifact/extract.py)."""
    rows = json.loads((HERE.parent / "results" / "routing.json").read_text())[key]
    out = {k: [r[k] for r in rows] for k in ("N", "thr", "suc", "good", "mean")}
    if key == "da":
        out["round"] = [r["round"] for r in rows]
    return out


def single(tag: str) -> dict:
    return load(tag)


def da() -> dict:
    return load("da")


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(axis="y", colors=MUTED, length=0, labelsize=9)
    ax.tick_params(axis="x", length=0, pad=4, labelsize=9, colors=INK)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)


def means(d: dict, key: str, xs: list[int]) -> list[float]:
    return [float(np.mean([v for n, v in zip(d["N"], d[key]) if n == x])) for x in xs]


def line(ax, d, key, xs, color, rounds, label, fill=True):
    if rounds:  # each run a light dot, the mean over rounds a line
        ax.scatter(d["N"], d[key], s=16, color=color, alpha=0.35, edgecolors="none", zorder=2)
    ys = means(d, key, xs)
    ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6,
            markerfacecolor=color if fill else SURFACE, markeredgecolor=color if not fill
            else SURFACE, markeredgewidth=1.5 if not fill else 1.2, label=label, zorder=3)
    return ys


SYSTEMS = None  # filled below: (title, data, color, x label, rounds)


def row(kind: str, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), dpi=400, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (title, d, color, xlabel, rounds) in zip(axes, SYSTEMS):
        style(ax)
        xs = sorted(set(d["N"]))
        pad = (xs[-1] - xs[0]) * 0.1 or 4
        if kind == "thr":
            thr = line(ax, d, "thr", xs, color, rounds, "Throughput (tasks)", fill=False)
            good = line(ax, d, "good", xs, color, rounds, "Goodput (solved tasks)")
            for x, t, g in zip(xs, thr, good):
                ax.annotate(f"{t:.0f}", (x, t), xytext=(0, 6), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5, color=INK)
                ax.annotate(f"{g:.0f}", (x, g), xytext=(0, -7), textcoords="offset points",
                            ha="center", va="top", fontsize=7.5, color=INK)
            ax.legend(frameon=False, loc="upper left", fontsize=7.5, labelcolor=INK, ncols=2,
                      handlelength=1.6, columnspacing=1.0)
        else:
            ys = line(ax, d, "mean", xs, color, rounds, None)
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.0f}", (x, y), xytext=(0, 6), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.set_xlim(xs[0] - pad, xs[-1] + pad)
        ax.set_xlabel(xlabel, color=INK, fontsize=9)
        ax.set_title(title, color=INK, fontsize=10.5, fontweight="bold", loc="left", pad=6)
        if kind == "thr":  # just above the x axis
            ax.text(0.97, 0.04, f"Success rate: ~{np.mean(d['suc']):.0%}",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=MUTED)
    if kind == "thr":
        axes[0].set_ylim(0, max(d9["thr"] + d27["thr"] + dda["thr"]) * 1.3)
        axes[0].set_ylabel("Tasks per hour (2 H200)", color=INK, fontsize=9)
    else:
        axes[0].set_ylim(0, max(d9["mean"] + d27["mean"] + dda["mean"]) * 1.2)
        axes[0].set_ylabel("Seconds", color=INK, fontsize=9)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def combined(out: Path) -> None:
    """Top row: throughput + goodput; bottom row (shorter): mean task time. Columns share x."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 4.9), dpi=400, sharex="col", sharey="row",
                             gridspec_kw={"height_ratios": [1.55, 1]})
    fig.patch.set_facecolor(SURFACE)
    for c, (title, d, color, xlabel, rounds) in enumerate(SYSTEMS):
        xs = sorted(set(d["N"]))
        pad = (xs[-1] - xs[0]) * 0.1 or 4
        ax, axm = axes[0, c], axes[1, c]
        style(ax)
        thr = line(ax, d, "thr", xs, color, rounds, "Throughput (tasks)", fill=False)
        good = line(ax, d, "good", xs, color, rounds, "Goodput (solved tasks)")
        for x, t, g in zip(xs, thr, good):
            ax.annotate(f"{t:.0f}", (x, t), xytext=(0, 6), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, color=INK)
            ax.annotate(f"{g:.0f}", (x, g), xytext=(0, -7), textcoords="offset points",
                        ha="center", va="top", fontsize=7.5, color=INK)
        ax.legend(frameon=False, loc="upper left", fontsize=7.5, labelcolor=INK, ncols=2,
                  handlelength=1.6, columnspacing=1.0)
        ax.text(0.97, 0.04, f"Success rate: ~{np.mean(d['suc']):.0%}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.5, color=MUTED)
        ax.set_title(title, color=INK, fontsize=10.5, fontweight="bold", loc="left", pad=6)
        style(axm)
        ys = line(axm, d, "mean", xs, color, rounds, None)
        for x, y in zip(xs, ys):
            axm.annotate(f"{y:.0f}", (x, y), xytext=(0, 5), textcoords="offset points",
                         ha="center", va="bottom", fontsize=7.5, color=INK)
        axm.set_xticks(xs, [str(x) for x in xs])
        axm.set_xlim(xs[0] - pad, xs[-1] + pad)
        axm.set_xlabel(xlabel, color=INK, fontsize=9)
        ax.tick_params(axis="x", labelbottom=False)
    axes[0, 0].set_ylim(0, max(d9["thr"] + d27["thr"] + dda["thr"]) * 1.3)
    axes[0, 0].set_ylabel("Tasks per hour (2 H200)", color=INK, fontsize=9)
    axes[1, 0].set_ylim(0, max(d9["mean"] + d27["mean"] + dda["mean"]) * 1.25)
    axes[1, 0].set_yticks([0, 400, 800, 1200])
    axes[1, 0].set_ylabel("Mean task time (s)", color=INK, fontsize=9)
    fig.tight_layout(w_pad=1.5, h_pad=1.0)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def lighten(hexc: str, f: float = 0.45) -> str:
    """Mix a hex color with white; f = share of white."""
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02X%02X%02X" % tuple(round(c + (255 - c) * f) for c in (r, g, b))


def merged(out: Path) -> None:
    """One row: throughput + goodput (left axis, tasks/h) and mean task time (right axis, s)."""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), dpi=400)
    fig.patch.set_facecolor(SURFACE)
    tmax = max(d9["thr"] + d27["thr"] + dda["thr"]) * 1.35
    mmax = max(d9["mean"] + d27["mean"] + dda["mean"]) * 1.35
    for c, (ax, (title, d, color, xlabel, rounds)) in enumerate(zip(axes, SYSTEMS)):
        style(ax)
        xs = sorted(set(d["N"]))
        pad = (xs[-1] - xs[0]) * 0.1 or 4
        thr = line(ax, d, "thr", xs, color, rounds, "Throughput", fill=False)
        good = line(ax, d, "good", xs, color, rounds, "Goodput")
        for x, t, g in zip(xs, thr, good):
            ax.annotate(f"{t:.0f}", (x, t), xytext=(0, 6), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, color=INK)
            ax.annotate(f"{g:.0f}", (x, g), xytext=(0, -7), textcoords="offset points",
                        ha="center", va="top", fontsize=7, color=INK)
        axr = ax.twinx()
        light = lighten(color)
        ys = means(d, "mean", xs)
        axr.plot(xs, ys, color=light, linewidth=1.8, linestyle=(0, (4, 2)), marker="^",
                 markersize=5, markerfacecolor=light, markeredgecolor=SURFACE,
                 markeredgewidth=0.8, label="Mean task time (right)", zorder=2)
        axr.set_ylim(0, mmax)
        ax.set_zorder(axr.get_zorder() + 1)  # throughput/goodput and their labels on top
        ax.patch.set_visible(False)
        axr.tick_params(axis="y", colors=MUTED, length=0, labelsize=8.5)
        for side in ("top", "right", "left", "bottom"):
            axr.spines[side].set_visible(False)
        if c == 2:
            axr.set_ylabel("Mean task time (s)", color=MUTED, fontsize=9)
        else:
            axr.set_yticklabels([])
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = axr.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=7, ncols=3,
                  labelcolor=INK, handlelength=1.6, columnspacing=0.8)
        ax.text(0.97, 0.04, f"Success rate: ~{np.mean(d['suc']):.0%}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.5, color=MUTED)
        ax.set_ylim(0, tmax)
        if c:
            ax.set_yticklabels([])
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.set_xlim(xs[0] - pad, xs[-1] + pad)
        ax.set_xlabel(xlabel, color=INK, fontsize=9)
        ax.set_title(title, color=INK, fontsize=10.5, fontweight="bold", loc="left", pad=6)
    axes[0].set_ylabel("Tasks per hour (2 H200)", color=INK, fontsize=9)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def best(out: Path) -> None:
    """Success rate vs throughput at each system's best-goodput point, with iso-goodput curves."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=400)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=1, zorder=0)
    xs = np.linspace(200, 600, 200)
    for g in (150, 200, 250):  # iso-goodput: success = goodput / throughput
        ax.plot(xs, g / xs, color="#C9D2DE", linewidth=1.1, linestyle="--", zorder=1)
        ax.text(g / 0.705 + 4, 0.705, f"goodput {g}", fontsize=7.5, color=MUTED, ha="left",
                va="center")
    rows = []
    for title, d, color, _, rounds in SYSTEMS:
        ns = sorted(set(d["N"]))
        thr, suc, good = (means(d, k, ns) for k in ("thr", "suc", "good"))
        ax.scatter(thr, suc, s=18, color=color, alpha=0.35, edgecolors="none", zorder=2)
        i = int(np.argmax(good))
        ax.scatter([thr[i]], [suc[i]], s=90, color=color, edgecolors=SURFACE, linewidths=1.5,
                   zorder=4)
        name = title.split("  (")[0].replace("27B + 9B difficulty-aware", "Difficulty-aware")
        rows.append((name, ns[i], thr[i], suc[i], good[i]))
    offsets = {"All 9B": (-4, 14, "right"), "All 27B": (10, 0, "left"),
               "Difficulty-aware": (0, -14, "center")}
    for name, n, t, sc, g in rows:
        dx, dy, ha = offsets[name]
        va = "bottom" if dy > 0 else "top" if dy < 0 else "center"
        ax.annotate(f"{name} (c{n})\ngoodput {g:.0f}", (t, sc), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va=va, fontsize=8.5, color=INK,
                    linespacing=1.1)
        print(f"best {name:17s} c{n:<4d} thr {t:6.1f}  suc {sc:.1%}  good {g:6.1f}")
    ax.set_xlim(200, 600)
    ax.set_ylim(0.38, 0.72)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Throughput (tasks per hour, 2 H200)", color=INK, fontsize=9)
    ax.set_ylabel("Success rate", color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


plt.rcParams.update({"font.family": "Arial", "font.size": 10})
d9, d27, dda = single("9b"), single("27b"), da()
for name, d in (("9B", d9), ("27B", d27), ("Difficulty-aware", dda)):
    print(name)
    for i, n in enumerate(d["N"]):
        extra = f"  {d['round'][i]}" if "round" in d else ""
        print(f"  c{n:<3d} thr {d['thr'][i]:6.1f}  suc {d['suc'][i]:.1%}  good {d['good'][i]:6.1f}"
              f"  mean {d['mean'][i]:5.0f} s{extra}")

for d in (d9, d27):  # two one-H200 replicas
    for k in ("N", "thr", "good"):
        d[k] = [v * REPLICAS for v in d[k]]
SYSTEMS = [("All 9B  (2 H200)", d9, C9, "Concurrent tasks", False),
           ("All 27B  (2 H200)", d27, C27, "Concurrent tasks", False),
           ("27B + 9B difficulty-aware  (2 H200)", dda, CDA, "Concurrent tasks", True)]
row("thr", HERE / "fig_sweep_thr_good.png")
row("mean", HERE / "fig_sweep_mean.png")
combined(HERE / "fig_sweep_combined.png")
merged(HERE / "fig_sweep_merged.png")
best(HERE / "fig_sweep_best.png")
print("wrote fig_sweep_thr_good.png, fig_sweep_mean.png, fig_sweep_best.png")
