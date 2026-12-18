"""Smoke test and figure regeneration: rebuild every paper figure from artifact/results/.

    uv run --with matplotlib python artifact/figures.py      (about 10 s, no GPU, no network)

Writes artifact/figures/:
  fig_predictability.png   Fig. 6  Spearman of Clef's predictions vs. ground truth
  fig_sweep_thr_good.png   Fig. 3  routing throughput and goodput
  fig_sweep_best.png       Fig. 4  best-goodput operating point of each routing setup
  fig_priority_mean_p90.png Fig. 5 mean and p90 task time, FCFS vs. remaining-time priority
  fig_sweep_mean.png       Fig. 7  routing mean task time (appendix)
"""

import runpy
from pathlib import Path

HERE = Path(__file__).parent
(HERE / "figures").mkdir(exist_ok=True)
for script in ("fig_predictability.py", "fig_routing.py", "fig_priority.py"):
    print(f"== {script}")
    runpy.run_path(str(HERE / script), run_name="__main__")
print("OK: figures in", HERE / "figures")
