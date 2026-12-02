# Poster outline (poster session, December 3, 2026)

Updated 2026-12-01 with the results. A skeleton: sections, one message per panel, where each figure and table
goes, captions, and the figures and scripts to make. Every number is cited from `README.md` section 5 or
`docs/results-2026-11-29.md`. Every result carries its status: **registered** or **exploratory**. Put that label
on the poster itself, in each panel heading.

## Assumptions about the format

- **Size and layout [assumption, unconfirmed]:** 48 x 36 inches, landscape, three columns, one title band across
  the top. The course slides (`L11-mega-assignment.pdf`) give no size or template. Oscar is asking the
  instructors. A 36 x 24 inch board would need panel 4 cut, panels 9 and 10 merged, and the Phase 0 figure reduced
  to its totals.
- **Reading distance:** title readable at 5 m, panel headings at 2 m, body text at 1 m (roughly 85 pt, 44 pt,
  28 pt on a 48 x 36 board). At most 60 words of body text per panel; the figures carry the argument.
- **Order of the argument (Miguel's framing):** lead with the registered answer, which is negative. Then the
  exploratory mechanism that explains it. Then DAgger, then what we would do next. The left column is what a
  visitor needs to read the centre; the right column is why the numbers can be trusted.
- **Colour:** one colour per method, the same in every figure. Suggested: X-VLA alone grey, π0.5 alone black,
  routers blue, cascaders orange (history variants darker), random escalation green, the privileged control R1
  purple. Registered results in solid marks, exploratory ones hollow. Check the palette for colour-blind safety.

## Layout

```
+--------------------------------------------------------------------------------------------------+
| TITLE BAND: title, one-sentence finding, names, course                                            |
+------------------------------+----------------------------------+--------------------------------+
| 1. The question              | 5. REGISTERED ANSWER: no decider | 8. DAgger (exploratory)        |
|                              |    learned when to escalate      |    (T6)                        |
| 2. The system (F1)           |    (F5, T5)                      |                                |
|                              |                                  | 9. Can the numbers be trusted? |
| 3. Data and labels (T1)      | 6. MAIN FIGURE: success against  |    Phase 0 on two machines     |
|                              |    π0.5 usage (F6)               |    (F2, T2, T3)                |
| 4. What a decision costs     |                                  |                                |
|    (F3)                      | 7. Mechanism (exploratory): same | 10. Lesson, limits, next       |
|                              |    calls, different timing (F7)  |                                |
+------------------------------+----------------------------------+--------------------------------+
| FOOTER: stop numbers and their outcomes (T4) | compute used | repository and how to reproduce      |
+--------------------------------------------------------------------------------------------------+
```

The centre column gets about 40% of the width.

## Title band

- **Title (working):** "When should a small onboard robot model call a large remote one? Neither a router nor a
  cascader learned when, and a few random calls did better."
- **One-sentence finding:** "On held-out tasks no learned decider ranked the benefit of a π0.5 call above chance
  or beat X-VLA alone under the time limit (registered); random calls on 12.5% of steps recovered most of the gap,
  442 of 500 against 408 and 451 (exploratory)."
- Oscar Rodriguez and Miguel Ramirez-Aleman. CSCI 5942, AI Engineering, CU Boulder. Repository:
  `Aaron1776/vla-router` (QR code).

## Panels

### 1. The question

- **Message:** the small onboard model fails on about 1 episode in 5; the large remote one on about 1 in 20, but
  each call costs time and a network round trip. When is a remote call worth it?
- **Content:** X-VLA alone 405/500, π0.5 alone 478/500 in the reference run (V36). Cost first: minimise π0.5
  usage subject to success close to π0.5's. Two deciders compared at equal overhead: a router (observation only)
  and a cascader (also sees X-VLA's next 10 actions).
- **No figure.**

### 2. The system (figure F1)

- **Message:** every 10 steps a small decider chooses between X-VLA's next 10 actions and one π0.5 call, under a
  budget, a time limit and a simulated network.
- **Figure F1:** block diagram (the ASCII diagram in `README.md` section 1, redrawn). Callouts: 52 decision
  points per episode, budget 260 π0.5 steps, network 60 ms median round trip with 5% failures, time limit 30 s to
  62 s by task. Make the time limit visually prominent: it is what the results turn on.
- **Caption:** "The decision loop. A router sees only the observation; a cascader also sees the 10 actions X-VLA
  is about to execute. Both are charged the same simulated overhead."

### 3. Data and labels (table T1)

- **Message:** labels are measured: restore the exact simulator state, run both choices three times, compare.
- **Content:** a two-row schematic of a branch (b1: X-VLA continues; b2: one π0.5 call, then X-VLA).
- **Table T1:** 1,390 labelled decision points from about 600 episodes, 1,296 used; leave one task out.
- **One table from the labels (exploratory, `docs/notes/2x2-learning-plan.md`):** failed-parent points, success
  if X-VLA continues against one call: steps 0 to 170, 0.285 against 0.533; 170 to 340, 0.052 against 0.157;
  after 340, 0.009 against 0.073. Caption: "One call helps, and it helps early. The label is about 0.8 reliable."
- **Flag the limit of the label here**, in one line, because panel 7 depends on it: "A label prices one call,
  with X-VLA alone afterwards."

### 4. What a decision costs (figure F3)

- **Message:** each π0.5 call costs more simulated time than three X-VLA segments' worth of model time, and the
  time limit is 2.0 times X-VLA's own 90th-percentile time.
- **Figure F3:** horizontal stacked bars, simulated seconds per 10-step segment: robot motion (0.5 s), model
  call, decider overhead, network. Bars: X-VLA with no decider; `router` and `cascader_nospread` (same bar);
  `cascader_full`; one π0.5 call.
- **Caption:** "Simulated time per 10 steps, from latencies calibrated on the L4 (X-VLA call 0.702 s per 30
  actions, encoder-only call 0.141 s, 5 samples 1.549 s, π0.5 0.716 s plus 0.174 s of network on average). Ten steps cost about 0.83 s with X-VLA and 1.39 s with π0.5."
- **Callout:** the sampling cascader was dropped after the pilot: 0 of 59 failed-episode points were worth
  escalating under its charges (S21).
- First to cut if space is short.

### 5. Registered answer: no decider learned when to escalate (figure F5, table T5)

- **Heading label:** REGISTERED (amendment 78).
- **Message:** offline, every decider ranks the benefit of a call at chance; live, none beats X-VLA alone.
- **Quote in a box:** lines 24 to 26 of the registered `benefit.txt`, unchanged (source and SHA-256 in `README.md`
  5.1):

```text
PRIMARY: xvla_given_memory, gain_at_10: -0.0069 [-0.0159, -0.0003]
VERDICT: reversed (supported: the 95% interval lies above zero; reversed: below zero; not shown: zero inside the interval, or no interval)
every other number is secondary, with no correction for multiple comparisons; intervals reported: 64
```

  Under it: "`xvla_given_memory` is `cascader_hist` minus `router_hist`." Directly beside it, same size: "Across 10 training-seed sets
  (exploratory): mean +0.0009, SD 0.0035; the registered value is the lowest of the ten."
- **Figure F5:** left, marked EXPLORATORY in the figure: four bars of benefit AUROC (`router` 0.497, `router_hist`
  0.498, `cascader_nospread` 0.483, `cascader_hist` 0.502; recomputed in `docs/notes/2x2-second-opinion.md`, not in
  the registered report) on an axis from 0.4 to 0.6 with the 0.5 line. A registered alternative for this half: excess
  over random at 10% (-0.0060, +0.0016, +0.0015, -0.0052, every interval including zero). Right, the ten seed-set values of the primary as dots with the registered one marked and its
  interval drawn.
- **Table T5 (live round 1, of 500, within the limit):** X-VLA alone 408; `router` 378 (-0.060, p 0.007);
  `router_hist` 392 (-0.032, p 0.12); `cascader_nospread` 398 (-0.020, p 0.22); `cascader_hist` 379 (-0.058,
  p 0.004); π0.5 alone 451 (479 without the limit). Add two columns: π0.5 share (0.312, 0.291, 0.198, 0.300) and
  time-limit endings (95, 94, 72, 110).
- **Third registered line:** K1, `cascader_hist` minus random at its own usage: -0.074 [-0.112, -0.034], Holm
  p 0.0009, sign-flip p 0.055. K1 covers `cascader_hist` only; do not word it as "learned routing lost to random".
- **Caption:** "Pre-registered analysis and evaluation. The verdict is reported as logged; the seed spread shows
  it is not evidence that X-VLA's information hurts."

### 6. Main figure: success against π0.5 usage (figure F6)

- **Heading label:** registered points solid, exploratory points hollow.
- **Message:** thin random calls sit near the top; the learned deciders sit below X-VLA alone.
- **Figure F6:** horizontal axis: π0.5 share of executed steps, 0 to 0.35, with a break to 1.0 for π0.5 alone.
  Vertical axis: successes of 500 within the limit, with 95% intervals. Points: X-VLA alone (408, at 0); random
  X1 (424, at 0.05), R2 (442, at 0.125), X2 (419, at 0.20), R4 (416, at 0.30), joined by a light line labelled
  "random escalation"; R1 privileged control (420, at 0.125); R3 early-first (432, at 0.130); the four round 1
  deciders (378 at 0.312, 392 at 0.291, 398 at 0.198, 379 at 0.300); post-DAgger `cascader_hist` (428, at 0.20
  and 0.27 for the two seeds) and `router_hist` (404, at 0.22); π0.5 alone (451). A horizontal band at 436 to 451
  marks "within 3 points of π0.5 alone". Faint ticks above each scripted point show its no-limit score (X1 425, R2 446, R1 456,
  R3 434, R4 449, X2 437, π0.5 alone 479; X-VLA alone is 408 either way).
- **Caption:** "Success within the time limit against π0.5 usage, 500 paired episodes per method. Ticks: the same
  runs scored without the limit. The random runs use per-task rates from different sources, so their line is a
  description, not a dose-response curve."

### 7. Mechanism: same calls, different timing (figure F7)

- **Heading label:** K3 REGISTERED; the reading EXPLORATORY.
- **Message:** R1 and R2 make the same number of calls. Concentrating them costs 36 successes to the time limit;
  spreading them costs 4.
- **Figure F7:** paired bars for R1, R2, R3, R4 and π0.5 alone: success without the limit (456, 446, 434, 449,
  479) and within it (420, 442, 432, 416, 451), with the loss written on each pair (36, 4, 2, 33, 28). Usage under
  each pair (0.125, 0.125, 0.130, 0.298, 1).
- **Beside it, three numbers:** K3, R1 minus R2 = -0.044 [-0.076, -0.012], Holm p 0.021 (sign-flip p 0.19).
  Episodes cut by the limit carry about 16 to 17 calls; successes carry 1 to 8. K2, early-first minus random,
  -0.020, Holm p 0.34, sign-flip p 0.43: timing within the episode mattered little once the number of calls was fixed.
- **Caption:** "Knowing where X-VLA fails wins without a clock (456 against 446) and loses with one (420 against
  442). The learned deciders concentrate calls the most."

### 8. DAgger (table T6)

- **Heading label:** EXPLORATORY, outside the registered plan.
- **Message:** retraining on the deciders' own states raised `cascader_hist` from 379 to 428, twice, but random
  escalation at the same per-task volume scores 419.
- **Table T6:** round 1 379 (usage 0.30, 110 time-limit endings); small round 404 (0.28, 86); full round seed 0
  428 (0.20, 57); full round seed 1 428 (0.27, 59); X2 random at the same per-task rates 419 (0.20); X-VLA alone
  408. Decider minus X2: +0.018 [-0.012, +0.048], p 0.32. Against X-VLA alone: +0.040, McNemar p 0.013 and 0.029,
  task sign-flip p 0.06 and 0.12.
- **Caption:** "The gain replicates across two training seeds, but it is a change in how much to call, not
  better targeting: offline ranking did not improve, and the matched random baseline does about as well."

### 9. Can the numbers be trusted? Phase 0 on two machines (figure F2, tables T2 and T3)

- **Heading label:** VERIFIED.
- **Message:** the harness reproduces each model's standalone result, and a second machine with a different CPU
  architecture and GPU reproduces the harness.
- **Figure F2:** grouped bars per task, X-VLA successes of 50: reference run, L4, Spark. Totals 405, 398, 403.
- **Table T2:** exact McNemar: L4 against the reference p = 0.47 (S22); Spark against the L4 p = 0.625; Spark
  against the reference p = 0.878; π0.5 parity 97, 94, 90 of 100 with p = 0.289 and 0.065 (V49).
- **Table T3, two rows:** rendering on the Spark is not bit-repeatable (11 of 120 repeated episode pairs diverged,
  4 changed outcome, all task 8; V45), so Spark results are statistical; π0.5 depends on batch position there (V50), so it
  serves one request at a time (1,272 of 1,272 exact; V51).
- **Caption:** "Pass criteria were written before the Spark runs. π0.5 on task 8 is the one visible difference
  (4 of 10 on the Spark against 8 on the L4), unexplained; task 8 is one of the two tasks whose rendering is not
  bit-repeatable on that GPU."

### 10. Lesson, limits, next

- **Lesson, large type:** "Single-call labels do not price the time cost of repeated calls."
- **Two failures (from `README.md` 5.6):** selection (no usable signal of where a call helps; which episodes
  fail is mostly the scene) and budgeting (the deciders called too often and too close together).
- **Limits, three bullets:** one simulated suite of 10 tasks; a modelled time limit drives the live results; DAgger
  and the random-usage row are exploratory and uncorrected.
- **Next:** learn the policy at the episode level with time cost included, using the randomized runs already
  collected; the baseline to beat is thin random calls, 442 of 500 at 12.5% usage. Scene memory. Miguel's headroom
  result: resampling X-VLA has little headroom; π0.5 is where the rescues are.

### Footer

- **Table T4, stop numbers:** gap below 15 points (measured 13.2 to 14.6; accepted as decision D2, relaxed after
  the measurement); AUROC below 0.65 (design study 0.63 to 0.70 for failure; benefit AUROC 0.48 to 0.50 on the
  real labels, so the negative is the finding); the pilot's label stop (fired, led to the re-plan); the Spark
  reproduction criteria (passed); DAgger no-go on Nov 27 (then run as exploratory).
- **Compute:** one cloud L4 within a $50 credit (final spend **TBD**); one DGX Spark, 63.76 wall hours of logged GPU
  work, 23.41 of them exploratory DAgger (the concept document estimated 85 GPU-hours for its original plan); 500 X-VLA episodes take 37 minutes there with 8 workers (V53).
- **Reproduce:** repository, branch names and the three commands (reproduction, training with the 2 x 2, benefit
  analysis).

## Figures and tables to make

| ID | What | Data it needs | Data in the repository now? |
| --- | --- | --- | --- |
| F1 | System diagram | None; drawn by hand | Yes |
| F2 | Phase 0 per-task successes, three settings | `References/spark-phase0/tables/base-per-task.csv` and `pi05-parity-per-task.csv` | Yes |
| F3 | Simulated time per 10-step segment by profile | The frozen calibration, the profile definitions in `src/vlar_harness/configs/harness-v1.yaml`, and the mean network time per π0.5 request from the event logs (analysis 63 (3c)) | Yes: `README.md` section 3 (charges table) |
| F5 | Benefit AUROC bars and the seed spread of the primary | Four AUROC values (`docs/notes/2x2-second-opinion.md` §1.3); the ten seed-set values of the primary (`docs/notes/2x2-learning-curve.md`, section 3) | Yes |
| F6 | Success against π0.5 usage | Success, π0.5 share, no-limit success per method (`docs/results-2026-11-29.md`); intervals from per-episode outcomes on the Spark | Point values yes (`README.md` section 5); paired intervals need the per-episode outcome files from the Spark, a figure-script item |
| F7 | With and without the limit, R1 to R4 and π0.5 alone | `docs/results-2026-11-29.md`, baselines table | Yes |
| T1 | Label counts and the early-benefit table | `docs/notes/2x2-learning-plan.md` | Yes |
| T2, T3 | McNemar tests; platform findings | `References/spark-phase0/compare/*.json`; `docs/ASSUMPTIONS.md` V44 to V52 | Yes |
| T4 | Stop numbers | `README.md` section 4 | Yes |
| T5 | Live round 1 | `README.md` 5.2 | Yes |
| T6 | DAgger | `README.md` 5.5, `docs/notes/dagger-round.md` | Yes |
| Backup | Per-task success and time-limit endings, round 1 against post-DAgger `cascader_hist` | The per-task line in `docs/notes/dagger-round.md` | Yes |

Dropped from the earlier outline: benefit curves (all four are at chance, so the AUROC bars say it in less space)
and the forest plot of contrasts (the primary's lines are quoted from the report instead). The forest plot can return as a backup figure from the contrast
table in `README.md` 5.1; the curves would need `benefit.json` copied from the Spark.

## Figure scripts needed (not written yet)

All read small files only, need no GPU, and write a PDF (for the poster) and a PNG (for the README) to
`docs/figures/`. Because most numbers now exist only as text in the results documents, each script should read a
small committed data file (`docs/figures/data/*.csv`) whose rows cite their source, not hard-code numbers.

| Script | Makes | Inputs | Outputs |
| --- | --- | --- | --- |
| `scripts/figures/style.py` | Shared method colours, solid or hollow marks by status, poster and README font sizes | None | Imported by the others |
| `scripts/figures/fig_phase0.py` | F2 and table T2 | The two per-task CSV files and the two compare JSON files under `References/spark-phase0/` | `phase0-per-task.pdf/.png`, `phase0-mcnemar.md` |
| `scripts/figures/fig_cost.py` | F3 | Frozen calibration YAML; profile definitions; the charges table in `README.md` section 3 as `data/charges.csv` | `cost-per-decision.pdf/.png` |
| `scripts/figures/fig_registered.py` | F5 | `data/benefit_auroc.csv` (4 rows); `data/primary_seed_sets.csv` (10 rows, from `docs/notes/2x2-learning-curve.md`, section 3) | `registered-offline.pdf/.png` |
| `scripts/figures/fig_usage.py` | F6 | `data/methods.csv`: method, status, π0.5 share, success within and without the limit; optionally per-episode outcome files from the Spark for the intervals (otherwise binomial intervals, labelled as such) | `success-vs-usage.pdf/.png` |
| `scripts/figures/fig_limit.py` | F7 | The same `data/methods.csv`, rows R1 to R4 and π0.5 alone | `limit-cost.pdf/.png` |
| `scripts/figures/tables.py` | T5 and T6 as formatted tables for the poster | `data/methods.csv`, `data/paired.csv` (difference, interval, McNemar p, sign-flip p per comparison) | `round1-table.pdf`, `dagger-table.pdf` |

Open points:

- The per-episode outcome files are not in the repository. `fig_usage.py` either reads them from the Spark for
  paired intervals or draws binomial intervals and says so in the caption.
- F6's axis break (0.35 to 1.0) must be drawn clearly, or π0.5 alone goes in a side box.
