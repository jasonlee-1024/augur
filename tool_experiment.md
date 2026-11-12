# Tool Latency Prediction — Experiment Design

## Target

Three classes by measured tool-call latency:

| class | range | n | share |
|---|---|---|---|
| short | < 1s | 3577 | 84.0% |
| medium | 1–5s | 550 | 12.9% |
| long | > 5s | 129 | 3.0% |

## Data

300 sessions, **4256 tool calls** after excluding `write_stdin`:

| op | n |
|---|---|
| exec_command | 3695 |
| apply_patch | 547 |
| unknown | 11 |
| web__run | 3 |

Latency percentiles:

| set | n | p50 | p90 | p99 | max |
|---|---|---|---|---|---|
| all tool calls | 4431 | 79ms | 1.7s | 8.7s | 31.0s |
| excluding `write_stdin` | 4256 | 78ms | 1.3s | 8.9s | 31.0s |
| `exec_command` | 3695 | 82ms | 1.5s | 10.0s | 31.0s |
| `apply_patch` | 547 | 41ms | 99ms | 1.7s | 4.0s |
| `write_stdin` | 175 | 2.3s | 5.0s | 5.0s | 5.0s |

By first command, `exec_command` only:

| first command | n | share | p50 | p90 | p99 | share of exec time |
|---|---|---|---|---|---|---|
| python | 1015 | 27.5% | 889ms | 3.7s | 30.2s | 65.2% |
| sed | 987 | 26.7% | 60ms | 290ms | 2.3s | 6.2% |
| grep | 636 | 17.2% | 62ms | 235ms | 2.6s | 3.6% |
| pwd | 183 | 5.0% | 78ms | 103ms | 321ms | 0.6% |
| rg | 146 | 4.0% | 78ms | 83ms | 147ms | 0.4% |
| (noop) | 143 | 3.9% | 53ms | 85ms | 242ms | 0.3% |
| git | 141 | 3.8% | 124ms | 947ms | 5.1s | 2.8% |
| ls | 139 | 3.8% | 65ms | 554ms | 11.0s | 2.3% |
| pytest | 110 | 3.0% | 1.6s | 7.2s | 30.2s | 14.8% |
| find | 101 | 2.7% | 73ms | 260ms | 924ms | 0.5% |

Split **by session**: 200 train / 100 test.

## Gate

Only calls **still running at X ms (default to 300)** are predicted. Deciding keep-or-evict for a  
call that ends in 80ms saves nothing either way, so the prediction budget goes to  
calls already proven not to be instant. The gate drops 70% of the work.

## Methods

**M1 — tool-name median.** Group training calls by tool name. Predict the group
median; map it to a class.

**M2 — tool-name + first-command median.** Group training calls by (tool name,
first command). The first command applies to `exec_command` only; other tools
fall back to M1's grouping. Predict the group median; map it to a class.

**M3 — regression model.** Deferred — higher cost, not run in this round.

**M4 — Jev with recent history, by tool name.** Treat the 300 sessions as one
sequential stream. For each test call, take the most recent *x* calls sharing
its tool name (`x` = 50 by default, a hyperparameter). Pass Jev those calls as
`{name, command, latency class}` together with the current call's name and
command. Jev returns the class directly.

**M5 — Jev with recent history, by tool name + first command.** Same as M4, but  
the history is filtered to calls sharing both the tool name and the first  
command.

**M7 — M5 with a class-balanced history window.** Identical to M5 — same
stream, same Choice over three classes, same wording, same tool-name plus
first-command filter, same gate and the same conditioning of the reference set
— except for which calls go into the window. Instead of the most recent 50
matching calls, M7 takes the most recent 17 of each class and re-sorts them by
time, so the window still reads as a history but carries no prior about how
often each class occurs. A class with fewer than 17 available contributes what
it has; the window holds 51 calls at p50 and 29 at p10.

**The question (M4/M5/M7).** The three classes are asked for as a **Choice**
over `short` / `medium` / `long`. The answer carries a probability per class
and a `confidence`; the prediction is the class with the highest probability.
The probability-weighted position `0*p_short + 1*p_medium + 2*p_long` is kept
as well, for thresholding something finer than the winning class.

## Metrics

Report both, for every method:

1. **Overall accuracy** over all test calls.
2. **Per-class recall** for short, medium and long.

M6/M7 return the same shape of answer as M4/M5 and are scored identically.

Accuracy alone is not interpretable here: predicting the majority class for  
every call already scores **82.7%** ungated and **47.8%** gated. Any method must be read against that floor, and the per-class  
recalls are what separate methods that differ only in how they handle the 16%  
that is not short.

## Results

300 sessions split 200/100 at seed 0, window 50, model `jev-latest`. M3 not run.

**No gate** — n = 1289, majority floor 82.7%

| method | accuracy | short | medium | long | false-evict | false-keep |
|---|---|---|---|---|---|---|
| M1 tool median | 83.0% | 100.0% | 2.2% | 0.0% | 0.0% | 98.2% |
| M2 + first command | 85.0% | 99.4% | 19.4% | 0.0% | 0.6% | 81.2% |
| M4 Jev, tool history | 84.9% | 89.7% | 65.1% | 48.6% | 10.3% | 17.0% |
| M5 Jev, + command history | 87.2% | 93.8% | 59.7% | 35.1% | 6.2% | 29.6% |

**Gate 300ms** — n = 389, majority floor 47.8%. Reference set conditioned the
same way: calls under 300ms are dropped from the medians (M1/M2) and from the
history window (M4/M5).

| method | accuracy | short | medium | long | false-evict | false-keep |
|---|---|---|---|---|---|---|
| M1 tool median | 47.8% | 0.0% | 100.0% | 0.0% | 100.0% | 0.0% |
| M2 + first command | 49.4% | 93.4% | 19.9% | 0.0% | 6.6% | 80.7% |
| M4 Jev, tool history | 59.1% | 54.8% | 69.4% | 27.0% | 45.2% | 21.5% |
| M5 Jev, + command history | 63.2% | 59.6% | 72.0% | 35.1% | 40.4% | 17.9% |
| M7 Jev, balanced window | 57.1% | 59.6% | 58.1% | 40.5% | 40.4% | 22.4% |

**Gate 300ms, two classes** — `medium` and `long` merged into `long` (the 1s
boundary), same runs re-scored. Each method keeps the class it already picked —
the one with the highest probability — and that class is mapped through the
boundary. n = 389, majority floor 57.3% (short 166 / long 223).

| method | accuracy | short | long | false-evict | false-keep |
|---|---|---|---|---|---|
| M1 tool median | 57.3% | 0.0% | 100.0% | 100.0% | 0.0% |
| M2 + first command | 50.9% | 93.4% | 19.3% | 6.6% | 80.7% |
| M4 Jev, tool history | 68.4% | 54.8% | 78.5% | 45.2% | 21.5% |
| M5 Jev, + command history | 72.5% | 59.6% | 82.1% | 40.4% | 17.9% |
| M7 Jev, balanced window | 69.9% | 59.6% | 77.6% | 40.4% | 22.4% |

Where the merged `long` recall comes from, by original class (M5):

| original class | n | caught as `long` |
|---|---|---|
| medium | 186 | 78.5% |
| long | 37 | 100.0% |
