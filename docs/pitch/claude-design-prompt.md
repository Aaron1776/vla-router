# Prompt for Claude Design: pitch deck for the edge-cloud router project

How to use this file: paste everything below the line into Claude Design. Attach `docs/CONCEPT.pdf` (the submitted concept document) as background. Ask for a PPTX export at the end.

---

## What I need

A pitch deck for a class presentation: **four content slides plus one backup slide**, 16:9, exported as an **editable PPTX** (real text boxes and native shapes, not pictures of slides). Include speaker notes on every slide.

The attached concept document is background. Where it and this prompt disagree, **this prompt wins**: the project's objective changed after instructor feedback (see "What changed" below).

## The setting

- **Course:** CSCI 5942, AI Engineering, University of Colorado Boulder. Mega Assignment, pitch day, Tuesday Oct 27, 2026.
- **Team:** Oscar Rodriguez and Miguel Ramirez-Aleman.
- **Format, set by the course:** five minutes, four slides, about 75 seconds per slide. The four slides are the four sections of the concept document, in order:
  1. What we will build
  2. On what data
  3. On what compute
  4. How we will know it worked
- **Audience:** two instructors who interrupt with questions. That is the assessment. The course says two questions are asked every year: **"Where did that number come from?"** and **"What is your baseline?"** The deck must make both answers visible at a glance.
- **Grading emphasis:** a plan that can actually be measured, with named numbers, a baseline, and a stop number. Ambitious plans without measurement score lower.

## The project in two sentences

A simulated robot runs a small vision-language-action model (VLA) onboard and can escalate to a much larger VLA on a remote server. Every 10 actions a router decides whether to act on the small model's output or pay to ask the large one. The goal is to use the onboard model by default and call the large model only when the task needs it.

## What changed after the instructor feedback (Oct 20)

The instructor wrote, in short: as originally written, the router would almost always choose the large model, except when network jitter or latency causes deadline misses. So the router effectively becomes a jitter predictor, which is not the point. The suggestion was to make the first objective a **cost** objective, where the onboard model is cheap and the remote model is expensive, so the router uses the onboard model unless it predicts the task needs the remote one; then add network variability as a second step.

Our revised objective:

- **Step 1, cost first:** minimize remote calls (the share of decisions sent to the large model, priced in measured GPU-seconds), subject to staying within 3 points of always-remote task success.
- **Step 2:** add network delay, jitter and loss with a deadline (a new action chunk must arrive before the robot finishes its current 10 actions).

Slide 4 must present this revised objective and say it was revised after feedback. Do not present "success within deadline" as the main metric.

## Facts to use exactly

Do not round differently, invent numbers, or add statistics that are not listed here. All latency and memory numbers were measured by us; published numbers are cited.

**Models**
- Onboard: **SmolVLA**, about 450M parameters, checkpoint `lerobot/smolvla_libero`.
- Remote: **π0.5**, about 4.1B parameters, checkpoint `lerobot/pi05_libero_finetuned`.

**Measured by us** on an NVIDIA DGX Spark (GB10): one 50-action chunk, real instructions through each model's full preprocessing, median of 100 calls, uncompiled.
- SmolVLA: **0.107 s** per decision, **1.0 GB** peak GPU memory (0.082 s for the model call alone).
- π0.5 in bfloat16: **0.268 s**, **9.5 GB**.
- Eight SmolVLA samples in one batch (for a "spread" uncertainty signal): **0.236 s** model call, **1.2 GB**.
- π0.5 in float32 is **1.65×** slower than bfloat16 on the Spark.

**Data** (LIBERO robot-manipulation simulator; we train no VLA)

| Suite | Episodes | Max decision records |
| --- | --- | --- |
| LIBERO-10 (long-horizon), headline | 500 (10 tasks × 50 starts) | 26,000 (52 per episode) |
| LIBERO-Plus perturbed variants of LIBERO-10, headline | 2,519 | 131,000 |
| Spatial, Object, Goal suites, only if more training data is needed | 1,500 | 40,000 |

- Headline total: **157,000** decision records (an upper bound; successful episodes end early).
- **Labels:** for 2,000 decisions we restore the saved simulator state, run each model's chunk, finish both branches and compare task success. A cheaper proxy label (distance between the two chunks) is validated against those.
- **Split:** train on 9 of the 10 LIBERO-10 tasks, test on the tenth, rotate through all 10.
- **Published LIBERO-10 success:** SmolVLA **71%** (SmolVLA paper, arXiv 2506.01844); π0.5 **92.4%** (OpenPI) and **96.0%** (LeRobot's reproduction, the checkpoint we use). That is a **21 to 25 point** published gap. The released SmolVLA checkpoint scores **76%** against the paper's **87%** (four-suite average; arXiv 2609.15940). We have **not yet measured** the gap ourselves; it is our first experiment.
- **If the gap is missing:** under 15 points, we switch the remote model to GR00T N1.7 or move to the harder RoboCasa365 tasks.

**Compute** (one multiplication from measured throughput)

| Step | Calculation | GPU-hours |
| --- | --- | --- |
| Harvest: both models on every decision | 157,000 × (0.107 + 0.268) s | 16.4 |
| Spread signal: 7 extra samples | 157,000 × (0.236 − 0.082) s | 6.7 |
| Always-remote baseline episodes | 157,000 × 0.268 s | 11.7 |
| Gold labels: 2,000 × 2 branches × 26 remaining large calls | 104,000 × 0.268 s | 7.7 |
| **Total, then 2× for reruns and debugging** | 42.5 × 2 | **85** |

- 85 GPU-hours is about **3.5 days** of one DGX Spark; **103** if the extra training suites are needed.
- Machines: DGX Spark (GB10, 128 GB) as the server; MacBook M2 Max as the robot-side node; course cluster, 4× RTX 8000 (48 GB), for overflow.
- **Not yet counted** (say so on the slide): simulator stepping time, and RTX 8000 throughput.

**Success criteria and baselines**
- **Baselines:** always-local, always-remote, random escalation at equal cost, and an oracle that escalates exactly the decisions the small model gets wrong.
- **It worked if,** on held-out tasks, the best policy stays within **3 points** of always-remote success, sends at most **half** of the decisions remote, and beats random escalation at the same cost.
- **We stop if** the model gap is under **15 points** on every headline suite (nothing to route), or no routing signal reaches **0.65 AUROC** at predicting small-model failure.
- With 100 episodes per model, about 14 points is the smallest gap distinguishable from noise.

**What we build**
1. A routing model server for AllenAI's vla-evaluation-harness: it owns the action buffer, calls both models, applies an escalation policy, logs every decision.
2. A dataset of decision records harvested from LIBERO.
3. Four escalation policies in a 2×2 (decide before running the small model, "router", or after inspecting its output, "cascade"; each hand-written or learned), plus a scorer that prices every decision.

**Cost model** (backup slide), per decision in GPU-seconds, where p is the share of decisions sent remote:
- Always-local 0.107; always-remote 0.268.
- Cascade (run the small model, then maybe escalate): 0.107 + p × 0.268.
- Router (decide before running the small model): (1 − p) × 0.107 + p × 0.268 + its own overhead.
- Oracle: p equals the small model's failure rate.

## Slide-by-slide content

Each slide carries its section name as a small label, a one-line message as the title, and a visual. Keep body text short; details go in the speaker notes.

**Slide 1: What we will build** (also serves as the title slide)
- Title: "When to ask the cloud".
- Visual: three boxes in a row with arrows: Onboard robot (SmolVLA · 450M · 0.107 s · 1.0 GB) → Router (every 10 actions: act, or escalate?) → Remote server (π0.5 · 4.1B · 0.268 s · 9.5 GB).
- One line: "Goal: use the onboard model unless the task needs the big one. Fewest remote calls, within 3 points of always-remote success."
- Three small items: routing model server for AllenAI's eval harness; decision records harvested from LIBERO; four escalation policies and a cost scorer.
- Footer: CSCI 5942 · Pitch day, Oct 27, 2026 · Oscar Rodriguez and Miguel Ramirez-Aleman.

**Slide 2: On what data**
- Title: "157,000 decisions from simulation".
- The suite table above (short form).
- A small horizontal bar chart of published LIBERO-10 success: SmolVLA 71%, π0.5 92.4% (OpenPI), π0.5 96.0% (our checkpoint), captioned "A 21 to 25 point gap, published. Our first experiment measures it ourselves."
- Three short cards: Labels; Split; If the gap is missing.
- Source line: SmolVLA arXiv 2506.01844 · π0.5, LeRobot LIBERO docs · LIBERO-Plus arXiv 2510.13626.

**Slide 3: On what compute**
- Title: "85 GPU-hours, from times we measured".
- A big "85 GPU-hours" callout with "≈ 3.5 days of one DGX Spark" and "103 if we need the extra training suites".
- Three measured-number cards: SmolVLA 0.107 s / 1.0 GB; π0.5 0.268 s / 9.5 GB; 8 SmolVLA samples 0.236 s / 1.2 GB.
- The arithmetic table above, so "where did that number come from?" is answered on the slide.
- The machines, and a visible "Not yet counted: simulator time and RTX 8000 throughput."

**Slide 4: How we will know it worked** (label it "revised after Oct 20 feedback")
- Title: "Fewest remote calls, same success".
- Visual: a **schematic** plot, clearly labeled "schematic, no results yet". The x-axis is remote calls as a percentage of decisions (0 to 100%); the y-axis is task success. Mark always-local at 0% with lower success and always-remote at 100% with the highest success. Mark the oracle at high success with few remote calls, and show a dashed policy curve rising between them. Shade a target zone: success within 3 points of always-remote at 50% or fewer remote calls. Do not put real-looking numbers on the y-axis.
- "It worked if" (held-out tasks): within 3 points of always-remote; at most half the decisions sent remote; beats random escalation at equal cost.
- "We stop if": two big callouts: "< 15 pts" (model gap on every headline suite: nothing to route) and "< 0.65" (AUROC for every routing signal: it cannot tell hard from easy).
- Baselines line: always-local, always-remote, random at equal cost, oracle.
- One line: "Step 2 adds network delay, jitter and loss against a deadline."

**Slide 5: Backup, for questions** (after the four, clearly marked as backup)
- Title: "Where the numbers come from".
- The cost-model table above.
- "Why cost first": scored on success within a deadline alone, π0.5 wins unless the network fails, so the router would only learn to predict jitter (Oct 20 feedback).
- "Published numbers": the LIBERO-10 figures with their arXiv IDs.

## Speaker notes

About 75 seconds each (roughly 170 words), written to be spoken. Slide 1 introduces the two models and the measured numbers, and states the cost-first objective. Slide 2 explains where 157,000 comes from (520-step limit, 10 actions per decision, so 52 decisions per episode), how labels work, and that the gap is the first experiment. Slide 3 walks the arithmetic row by row and names what is not yet counted. Slide 4 explains why the objective changed, how to read the plot, and the success and stop numbers. The backup notes explain the cost formulas and the 14-point noise floor.

## Design direction

- A technical, systems-research look; calm and precise, not marketing.
- Two semantic accent colors used consistently: one for **onboard/local** (teal works) and one for **remote/cloud** (amber works), on a dark ink navy and an off-white. Slide 1 can be dark; the others light.
- A clean sans-serif for text and a monospace face for measured numbers, so measured values read as measurements.
- One idea per slide; large readable type (nothing smaller than about 18 pt); numbers big where they matter (85, 0.107 s, 0.268 s, < 15 pts, < 0.65).
- No stock photos of robots, no decorative stripes or underlines under titles, no clip art.
- Every number on a slide must match the facts above exactly.

## Things the deck must not do

- Must not claim any measured task-success results or a measured gap: none exist yet.
- Must not present the schematic plot as data.
- Must not mention "Oct 20" as a deadline for the gap decision (that date has passed).
- Must not add models, benchmarks, numbers or citations that are not in this prompt.
