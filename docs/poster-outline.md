# Poster outline (poster session, December 3, 2026)

Draft, 2026-11-27. A skeleton: sections, one message per panel, where each figure and table goes, placeholder
captions, and the figures and scripts still to make. Every number here is cited from `README.md` or
`docs/ASSUMPTIONS.md`; anything not yet measured is **TBD**.

## Assumptions about the format

- **Size and layout [assumption]:** 48 x 36 inches, landscape, three columns, one title band across the top. The
  course slides (`L11-mega-assignment.pdf`) give no size or template, so this is a common academic default. A
  36 x 24 inch board would need panels 7 and 9 merged into panel 6 and the Phase 0 table cut to its "All" column.
  **Confirm the size with the instructors before laying anything out.**
- **Reading distance:** title readable at 5 m, panel headings at 2 m, body text at 1 m (roughly 85 pt, 44 pt,
  28 pt on a 48 x 36 board). At most 60 words of body text per panel; the figures carry the argument.
- **Order of the argument:** the four questions the course asked (what was built, on what data, on what compute,
  how we know it worked), then the results, with cost on the horizontal axis wherever a figure shows success.
- **Colour:** one colour per method, the same in every figure. Suggested: X-VLA alone grey, π0.5 alone black,
  `router` blue, `router_hist` light blue, `cascader_nospread` orange, `cascader_hist` light orange, random and
  fixed schedule as dashed grey. Check the palette for colour-blind safety before use.

## Layout

```
+--------------------------------------------------------------------------------------------------+
| TITLE BAND: title, one-sentence finding, names, course                                            |
+------------------------------+----------------------------------+--------------------------------+
| 1. The question              | 5. HEADLINE: success against     | 8. Does the harness hold up?   |
|                              |    π0.5 usage (F6)               |    Phase 0 on two machines     |
| 2. The system (F1)           |                                  |    (F2, T2)                    |
|                              | 6. Benefit curves (F4)           |                                |
| 3. Data and labels (T1)      |                                  | 9. What broke, and what we     |
|                              | 7. The 2 x 2: memory against     |    did about it (T3)           |
| 4. What a decision costs     |    X-VLA information (F5, F8)    |                                |
|    (F3)                      |                                  | 10. Limits, and what is next   |
+------------------------------+----------------------------------+--------------------------------+
| FOOTER: stop numbers and their outcomes (T4) | compute used | repository and how to reproduce      |
+--------------------------------------------------------------------------------------------------+
```

The centre column is the result and gets the most area (about 40% of the width). The left column is what a visitor
needs to read the centre; the right column is why the numbers can be trusted.

## Title band

- **Title (working):** "When should a small onboard robot model call a large remote one? Routers, cascaders and
  the cost of asking."
- **One-sentence finding:** **TBD**, written last. Templates, one of which will apply:
  - "With π0.5 on **TBD**% of steps, a learned decider recovers **TBD** of the **TBD**-point gap between X-VLA
    alone and π0.5 alone."
  - "Seeing X-VLA's proposed actions changed the benefit of escalation by **TBD** [interval] at equal usage."
  - If negative: "At equal overhead, seeing X-VLA's plan did not measurably improve escalation: **TBD**."
- Oscar Rodriguez and Miguel Ramirez-Aleman. CSCI 5942, AI Engineering, CU Boulder. Repository:
  `Aaron1776/vla-router` (QR code).

## Panels

### 1. The question

- **Message:** a robot's small onboard model fails on about 1 episode in 5; a large remote model fails on about 1
  in 20 but costs time and a network round trip. When is a remote call worth it?
- **Content:** three lines. X-VLA alone 405/500, π0.5 alone 478/500 in the reference run (V36). The cost-first
  objective: minimise π0.5 usage subject to success close to π0.5's.
- **No figure.** Optionally two simulator frames of one task (a success and a failure) as a visual hook. Needs
  frames saved from a recorded episode: **TBD** whether any are at hand.

### 2. The system (figure F1)

- **Message:** every 10 steps a small decider chooses between X-VLA's next 10 actions and one π0.5 call, under a
  budget, a time limit and a simulated network.
- **Figure F1:** block diagram (the ASCII diagram in `README.md` section 1, redrawn). Callouts: 52 decision points
  per episode, budget 260 π0.5 steps, network 60 ms median round trip with 5% failures, time limit 30 s to 62 s by
  task.
- **Caption (placeholder):** "The decision loop. A router sees only the observation; a cascader also sees the 10
  actions X-VLA is about to execute. Both are charged the same simulated overhead."
- **Small inset table:** the deciders and what each sees (from `README.md`, "The deciders", four rows only).

### 3. Data and labels (table T1)

- **Message:** labels are measured, not guessed: restore the exact simulator state, run both choices three times,
  compare outcomes.
- **Content:** a two-row schematic of a branch (b1: X-VLA continues; b2: one π0.5 call, then X-VLA), and table T1.
- **Table T1 (placeholder):** labelled decision points per task, positives per task, episodes they come from.
  Tranche A: 640 points, 138 positive, from 63 episodes (S25). Tranche B, final tier and totals: **TBD**.
- **One line on the split:** leave one task out, so every decider is tested on a task it never saw.
- **One line from the pilot (S21):** from failed episodes, success was 10% if X-VLA continued, 24% after one π0.5
  call, 40% at maximum escalation.

### 4. What a decision costs (figure F3)

- **Message:** the price of each choice in simulated seconds, and why the sampling cascader was dropped.
- **Figure F3:** horizontal stacked bars, simulated seconds per 10-step segment: robot motion (0.5 s), model
  call, decider overhead, network. Bars: X-VLA with no decider; `router` and `cascader_nospread` (same bar);
  `cascader_chunkspread`; `cascader_full`; one π0.5 call.
- **Caption (placeholder):** "Simulated time per 10 steps under each overhead profile, from the latencies
  calibrated on the L4 (X-VLA call 0.702 s per 30 actions, encoder-only call 0.141 s, 5 samples 1.549 s, π0.5
  0.716 s plus network). Sampling 5 plans costs as much as a π0.5 call: **TBD** s against **TBD** s."
- **Callout:** under the sampling cascader's charges alone, only 34 of X-VLA's 398 successes still fit the time
  limit (`docs/STATUS.md` on `harness-v1`), and 0 of 59 failed-episode points were worth escalating (S21).

### 5. Headline: success against π0.5 usage (figure F6)

- **Message:** **TBD.** Where each method lands between "never call" and "always call".
- **Figure F6:** scatter. Horizontal axis: π0.5 share of executed steps (0 to 100%). Vertical axis: success rate
  on 500 episodes with 95% intervals. Points: X-VLA alone (408/500, provisional, V53), π0.5 alone with and without
  the time limit, `router`, `cascader_nospread`, the two history variants if run live, random and fixed schedule
  at matched usage. If the DAgger round ran, before and after joined by an arrow. A shaded band 3 points below
  π0.5 alone marks the bar; a vertical line at 50% marks the budget.
- **Caption (placeholder):** "Success against π0.5 usage, 500 paired episodes per method, each decider on tasks it
  never trained on. The band is the concept document's bar (within 3 points of π0.5 alone)."
- **Table under the figure (from `README.md` 5.2):** success, π0.5 share, simulated time per episode, and the
  paired difference `cascader_nospread` minus `router` with its interval: **TBD**.

### 6. Benefit curves (figure F4)

- **Message:** **TBD.** At the same number of π0.5 calls, which decider picks the calls that help?
- **Figure F4:** gain per offered decision point (weighted mean of b2 - b1 over escalated points) against
  escalation rate from 0 to 0.5. One line per variant, the diagonal for random escalation, a marker at each
  variant's validation-chosen λ, vertical guides at 10% and 20%. Pooled over the 10 held-out tasks; small
  multiples per task only if space allows.
- **Caption (placeholder):** "Benefit curves on held-out tasks. A curve above the dashed line escalates better
  than chance at that usage. Fixed before any label was opened."

### 7. The 2 x 2: memory against X-VLA information (figures F5 and F8)

- **Message:** **TBD.** How much of the cascader's advantage is memory a router could also keep, and how much
  needs X-VLA's plan?
- **Figure F5:** forest plot of the four contrasts (X-VLA information given memory, marked primary; memory;
  X-VLA information without memory; interaction), gain at 10% escalation with 95% episode-bootstrap intervals,
  zero line marked. Second row of the same plot at 20% in lighter ink.
- **Caption (placeholder):** "Pre-registered contrasts. Primary: `cascader_hist` minus `router_hist` at a 10%
  escalation rate: **TBD** [**TBD**, **TBD**]."
- **Figure F8 (small, beside F5):** the design-stage 2 x 2 on the failure label, as four bars: 0.628, 0.669,
  0.658, 0.699 (step-stratified AUROC, Spark base rollouts), with the 0.65 stop line. Labelled "design study,
  failure label, not benefit".
- **Why both:** F8 is what motivated the 2 x 2; F5 is its test on labels the design never saw.

### 8. Does the harness hold up? Phase 0 on two machines (figure F2, table T2)

- **Message:** the harness reproduces each model's standalone result, and a second machine with a different CPU
  architecture and GPU reproduces the harness.
- **Figure F2:** grouped bars per task (0 to 9), X-VLA successes of 50: reference run, L4, Spark. Totals in the
  legend: 405, 398, 403.
- **Table T2:** paired exact McNemar tests: L4 against the reference p = 0.47 (S22); Spark against the L4
  p = 0.625; Spark against the reference p = 0.878; π0.5 parity 97, 94, 90 of 100 with p = 0.289 and 0.065 (V49).
- **Caption (placeholder):** "X-VLA alone, 500 episodes, three settings. Pass criteria were written down before
  the Spark runs. π0.5 in task 8 is the one visible difference (4 of 10 on the Spark against 8 on the L4); its
  cause is unknown."

### 9. What broke, and what we did about it (table T3)

- **Message:** three engineering findings that would have silently bent the results.
- **Table T3:**

| Finding | Evidence | What we did |
| --- | --- | --- |
| 4x MSAA rendering is not bit-repeatable on the Spark's GPU | 109 of 120 repeated episode pairs identical; 4 changed outcome, all in task 8 (V45) | Kept MSAA, treat Spark results statistically; golden set replays 10 of 10 (V52) |
| π0.5's output depends on its row in a batch of 2 to 6 on that GPU | executed actions differ by at most 0.0029 (V50) | One request at a time through a gate; 1,272 of 1,272 match bit for bit; +3% run time at 10% usage (V51) |
| The sampling cascader could not afford its own measurements | 0 of 59 positives; stop rule fired (S21) | Re-plan: equal-overhead cascader as headline (amendment 63) |

- Optional fourth row: the π0.5 server's HTTP 422 bug (V48).

### 10. Limits, and what is next

- **Message:** what the result does and does not show.
- **Content (bullets from `README.md` section 7):** one simulated suite, 10 tasks; modelled latency and network;
  labels compare one call against X-VLA continuing; labels from one machine, evaluation from another; positives
  clustered in few episodes. Next: **TBD** (DAgger round if it was cut; a real network link; more tasks).

### Footer

- **Table T4, stop numbers:** the five rows of "Stop numbers" in `README.md` section 4, shortened to rule,
  threshold, outcome. Two outcomes are already known (gap 13.2 to 14.6 points against a 15-point bar, accepted as
  D2; the pilot's stop fired and led to the re-plan).
- **Compute:** one cloud L4 within a $50 credit (final spend **TBD**); one DGX Spark (hours **TBD**);
  500 X-VLA evaluation episodes take 37 minutes on the Spark with 8 workers (V53).
- **Reproduce:** branch names and the three commands (reproduction, training with the 2 x 2, benefit analysis).

## Figures and tables to make

| ID | What | Data it needs | Data exists now? |
| --- | --- | --- | --- |
| F1 | System diagram | None; drawn by hand | Yes |
| F2 | Phase 0 per-task successes, three settings | `References/spark-phase0/tables/base-per-task.csv` and `pi05-parity-per-task.csv` on `spark-port` | Yes |
| F3 | Simulated time per 10-step segment by profile | The frozen calibration (`References/l4-phase0/calibration/calibration.redacted.yaml` on `harness-v1`), the profile definitions in `src/vlar_harness/configs/harness-v1.yaml`, and the mean network time per π0.5 request from the event logs (analysis 63 (3c)) | Calibration yes; network mean and the chunk-to-mid mix **TBD** |
| F4 | Benefit curves | `benefit.json` from `python -m vlar_train.benefit`, or the per-fold `test_predictions.npz` if `benefit.json` holds only summary numbers (to check) | No; needs Phase 1 labels and training |
| F5 | 2 x 2 contrasts with intervals | `benefit.json` | No |
| F6 | Success against π0.5 usage | Per-method result lines from `ops/spark/evaluate.py` and `score_eval.py` (success, π0.5 steps, steps, end reason per episode) | X-VLA alone only |
| F7 | Per-task success by method (heat map; backup, or replaces the table under F6) | Same as F6 | X-VLA alone only |
| F8 | Design-stage 2 x 2 on the failure label | The intent screen's result files in the Spark's data folder (`results_intent*.json`), or the four numbers and intervals in `notes/cascader-intent-screen.md` | Yes |
| F9 | End reasons per method (stacked bars: success, step limit, time limit, network); backup | Same as F6 | X-VLA alone only |
| T1 | Label counts per task | The label maps and points tables of Phase 1 | Tranche A partly; rest **TBD** |
| T2 | McNemar tests | `References/spark-phase0/compare/*.json` on `spark-port` | Yes |
| T3 | Engineering findings | `docs/ASSUMPTIONS.md` V44, V45, V50 to V52 | Yes |
| T4 | Stop numbers | `README.md` section 4 | Partly |

F2, F3 (without the network term), F8, T2 and T3 can be made now, before any result arrives.

## Figure scripts needed (not written yet)

All read small result files only, need no GPU, and write a PDF (for the poster) and a PNG (for the README) to
`docs/figures/`. One shared style module so colours and fonts match.

| Script | Makes | Inputs | Outputs |
| --- | --- | --- | --- |
| `scripts/figures/style.py` | Shared method colours, font sizes for poster and README | None | Imported by the others |
| `scripts/figures/fig_phase0.py` | F2 and table T2 | The two per-task CSV files and the two compare JSON files under `References/spark-phase0/` | `phase0-per-task.pdf/.png`, `phase0-mcnemar.md` |
| `scripts/figures/fig_cost.py` | F3 | Frozen calibration YAML; profile definitions; mean network time per request and the share of chunk and mid decision points (from the base event logs, `References/l4-phase0/events/base-events.tar.gz`, and a π0.5 run's event logs) | `cost-per-decision.pdf/.png`, `cost-per-decision.csv` |
| `scripts/figures/fig_benefit.py` | F4 and F5, and the two tables of README 5.1 | `benefit.json` (and `test_predictions.npz` per fold if the curve points are not in it) | `benefit-curves.pdf/.png`, `contrasts.pdf/.png`, `benefit-tables.md` |
| `scripts/figures/fig_eval.py` | F6, F7, F9, and the table of README 5.2 with paired differences | One results folder per method from the evaluation driver; the frozen calibration for offline scoring of scripted methods | `success-vs-usage.pdf/.png`, `per-task.pdf/.png`, `end-reasons.pdf/.png`, `eval-table.md` |
| `scripts/figures/fig_signal_2x2.py` | F8 | The four AUROC values and intervals (a small JSON copied from the intent screen's results) | `signal-2x2.pdf/.png` |
| `scripts/figures/table_labels.py` | T1 | Phase 1 label maps and points tables | `label-counts.md` |

Open points for these scripts:

- Whether `benefit.json` stores the curve points or only the summary numbers has not been checked; `fig_benefit.py`
  must not recompute anything the pre-registered script already defines differently.
- `benefit.json` can contain bare `NaN` tokens (`notes/dryrun-writeup.md`); read it with Python's `json`, or fix
  the writer first.
- The paired intervals in `fig_eval.py` should use the same method as the spec asks for (paired per-episode
  differences over the same task and initial state, spec §10); which interval (exact McNemar, bootstrap by task)
  is **TBD** and should be fixed before the evaluation results are read.
