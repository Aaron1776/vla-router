# vla-router: when should a small onboard robot model call a large remote one?

CSCI 5942 (AI Engineering, CU Boulder), semester project. Team: Oscar Rodriguez and Miguel Ramirez-Aleman.
Final submission for the poster session on December 3, 2026.

> **Draft, 2026-11-27.** Results that do not exist yet are marked **TBD**. Nothing marked TBD is an estimate.

## Summary

A simulated robot arm runs a small vision-language-action model (VLA), X-VLA (0.9B parameters, LoRA adapter), on
LIBERO-Long: 10 long household tasks with 50 fixed initial states each, 500 episodes in all. Every 10 control steps
a small learned **decider** may escalate to a large remote VLA, π0.5, for the next 10 steps. Escalation is limited
by a budget of 260 π0.5 steps per episode, a per-task time limit on a simulated clock, and a simulated network that
delays and drops requests.

**The question, cost first:** how close can the system get to π0.5's success rate while using π0.5 as little as
possible, and does a decider that sees X-VLA's proposed actions (a **cascader**) spend π0.5 calls better than one
that sees only the observation (a **router**), when both pay the same overhead?

**Where it stands:**

| Stage | State | Source |
| --- | --- | --- |
| Reference run: both models standalone on LIBERO-Long | done: π0.5 478/500, X-VLA 405/500 at 520 steps | V36 |
| Phase 0: harness built, checked and frozen as v1.0 on a cloud L4 | done: X-VLA 398/500 against the reference's 405, exact McNemar p = 0.47 | S22 |
| Phase 0 reproduced on a second machine (DGX Spark, aarch64) | done: X-VLA 403/500, π0.5 90/100, statistically equal to the L4 | V49 |
| Phase 1: labels from scripted branch rollouts on the L4 | finishing; final counts **TBD** | S25, S27 |
| Pre-registered 2 x 2 analysis (memory by X-VLA information) | written before any Phase 1 label was opened; logging by Miguel pending | D10, U29 |
| End-to-end dry run of labels, training, analysis and live evaluation | passed on Spark-only data | V54 |
| Training, evaluation, DAgger round | **TBD** | `docs/plan-to-dec3.md` |

Identifiers such as V49, S22 and D7 point to rows of [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md), where every claim
is labelled **V** (verified by a run of ours, with the evidence), **S** (stated in a named source, not tested by
us), **A** (assumption), **U** (unknown) or **D** (team decision). "spec §n" is `docs/SPEC.md` on branch
`harness-v1`; "amendment n" is an entry in its §17 log.

## 1. What we built

### The system

```
            every 10 steps (a decision point)
 LIBERO  ->  observation  ->  X-VLA (onboard, drives by default; chunks of 30 actions)
 simulator                        |  features, and for the cascader the next 10 proposed actions
                                  v
                              decider  --continue-->  execute X-VLA's next 10 actions
                                  |
                                  +------escalate-->  simulated network -> π0.5 (remote) -> execute its 10 actions
 simulated clock: charges every step, model call, network wait and the decider's own measurement overhead
```

- **Models.** X-VLA is `2toINF/X-VLA-Pt` with the LIBERO-Long LoRA adapter `2toINF/X-VLA-libero-long-peft`, in
  float32 (D1, V39). π0.5 is `lerobot/pi05_libero_finetuned`, 4.1B parameters as loaded (V13). Neither is trained
  by us. Each keeps its own preprocessing and control convention: X-VLA predicts 30 absolute poses per call, π0.5
  predicts 50 relative actions and 10 are executed (V40, spec §2).
- **Decision points.** Every 10 steps, up to 52 per 520-step episode. "Continue" executes X-VLA's next 10 queued
  actions; "escalate" discards the queue and executes the first 10 actions of one π0.5 call (spec §4).
- **Budget.** At most 260 π0.5 steps per episode, which is 26 escalations, half the episode (spec §4).
- **Simulated clock.** A deterministic function of the episode's event log and latencies measured on the L4
  (spec §5). Each control step costs 0.05 s. The frozen calibration charges 0.702 s per X-VLA call, 0.141 s for an
  encoder-only X-VLA call, 1.549 s for 5 X-VLA samples and 0.716 s for π0.5 inference
  (`References/l4-phase0/calibration/calibration.redacted.yaml` on `harness-v1`). The robot stands still during
  every model call, so waiting is a real cost.
- **Simulated network** for each π0.5 request (spec §5): upload at 20 Mbps, a log-normal round trip with a 60 ms
  median, a 5% independent failure rate, a 1.0 s timeout and a 0.2 s backoff. After 3 failed attempts a routed
  episode hands the segment back to X-VLA. In the π0.5 parity runs 213 of 2,667 requests failed on the L4 and 210
  of 2,711 on the Spark (`References/spark-phase0/network.json` on `spark-port`).
- **Time limit.** Per task, 2.0 times the 90th percentile of X-VLA's successful completion time, which gives 30.2 s
  to 62.3 s depending on the task (S22, the frozen calibration). An episode succeeds only if the task is done
  within 520 steps and within the time limit.
- **Overhead profiles.** Each decider type is charged for what it would measure when deployed. The router and the
  headline cascader pay the same: one encoder-only X-VLA call at decision points that fall inside a chunk and
  nothing at a chunk's start (spec §5).

### The deciders

| Decider | Sees | Profile | Role |
| --- | --- | --- | --- |
| `router` | Pooled X-VLA encoder features, robot state, remaining budget, remaining time, steps elapsed (2,062 inputs) | `router` | Headline |
| `cascader_nospread` | The router's inputs plus X-VLA's next 10 proposed actions, the position in the chunk, tracking error and gripper mismatch from the previous segment (2,139 inputs) | same charges as `router` | Headline (amendment 63, D7) |
| `router_hist` | The router's inputs plus 13 memory features built from earlier robot states (2,075 inputs) | `router` | 2 x 2 |
| `cascader_hist` | `cascader_nospread`'s inputs plus the memory features and 27 features that depend on X-VLA's commands (2,179 inputs) | `cascader_nospread` | 2 x 2 |
| `cascader_full`, `cascader_chunkspread` | Add disagreement between 5 sampled X-VLA plans | pay for the samples | Ablations, offline only (D7) |

Every decider is a small MLP (hidden layers 512 and 256; `src/vlar_train/train.py` on `cascader-2x2`) that predicts
the probability of success if X-VLA continues and if π0.5 is called once. It escalates when
p(one call) - p(continue) > λ and budget remains (spec §8). Input widths are from `docs/amendment-2x2-draft.md`.

### Who built what

| Part | Who | Where |
| --- | --- | --- |
| Reference run of both models standalone (Colab) | Miguel | `Updates/` on `main`; V36 to V41 |
| Harness v1.0: simulator layer, both model servers with batch-invariant batching, exact snapshots, decision loop, clock, network model, labels | Miguel | `src/vlar_harness/` on `harness-v1` |
| Operations: job planner and queue, spend guard, containers and lockfiles, cloud scripts | Miguel | `src/vlar_ops/`, `ops/`, `containers/` on `harness-v1` |
| Phase 0 (parity, base rollouts, calibration, freeze) and Phase 1 (pilot, labels) on the cloud L4 | Miguel | `References/l4-phase0/`, `docs/PILOT-REPORT-2026-11-25.md` on `harness-v1` |
| The spec with its amendment log, and the router's design | Miguel | `docs/SPEC.md` on `harness-v1`; D8 |
| Early model timing on the Spark | Oscar | `scripts/time_models.py`, `envs/`; V7 to V14 |
| Spark port: aarch64 images at the same pinned versions, step runner, Phase 0 reproduction, Spark golden set | Oscar | `containers/aarch64/`, `ops/spark/`, `References/spark-phase0/` on `spark-port`; V42, V49, V52 |
| Platform findings: MSAA rendering, π0.5 batching, the π0.5 server bug | Oscar | V44 to V46, V48, V50, V51 |
| Cascader design, signal studies, the 2 x 2 variants and the benefit analysis | Oscar | `docs/cascader-design.md`; `src/vlar_train/variants.py`, `benefit.py` on `cascader-2x2` |
| Training code changes for weighted, clustered labels and the λ fallback (amendments 57, 63 (5)) | Oscar | `src/vlar_train/` on `train-fixes` |
| Evaluation driver, live decider loop, π0.5 gate, Spark branch runner | Oscar | `ops/spark/evaluate.py`, `live.py`, `pi05_gate.py`, `branches.py` on `spark-eval` |
| Training runs, both evaluation rounds, the DAgger round | Oscar (amendment 65, D8) | **TBD** |

The work was done in Claude Code sessions directed by each of us (`docs/STATUS.md` on `harness-v1`, "How the work is
run"); each run, its command and its result are recorded in `docs/ASSUMPTIONS.md` and the spec's amendment log.

## 2. On what data

We train no VLA. All data comes from the LIBERO simulator and the two released checkpoints.

| Dataset | Size | Made on | State |
| --- | --- | --- | --- |
| Reference run, per-episode results | 500 episodes per model | Colab | done (V36) |
| Base rollouts: X-VLA alone in the harness, every decision point measured and snapshotted | 500 episodes | L4 | done (S22) |
| The same 500 base rollouts, re-run for the reproduction | 500 episodes, 15,671 decision points, 97 failing episodes | Spark | done (V49; `notes/cascader-signal-study.md`) |
| π0.5 parity | 100 episodes | L4 and Spark | done (S22, V49) |
| Label pilot: branches b1 to b4 at 109 labelled points | 1,221 branch runs | L4 | done; kept out of training (S21, amendment 65 (4)) |
| Phase 1 labels, tranche A | 640 base decision points (64 per task) | L4 | done; 138 positive points, from 63 episodes (amendment 65, S25) |
| Phase 1 labels, tranche B (exploration parents) and the final tier | planned 64 points per task and about 15 per task | L4 | finishing; final counts **TBD** (amendments 65, 76 as quoted in `docs/HANDOFF.md` on `harness-v1`) |
| DAgger points | **TBD** | Spark | go or no-go on Nov 28 (`docs/plan-to-dec3.md`) |

**Labels.** At a sampled decision point the exact simulator state is restored and two scripted continuations are
run, each with 3 seeds: **b1**, X-VLA continues; **b2**, one π0.5 call and then X-VLA to the end. A branch's label
is the share of its seeds that succeed within the step and time limits, scored under the decider's own overhead
profile (spec §7). A point is "positive" when b2 - b1 is at least 1/3 (amendment 63 (2)). Points are drawn
stratified by the parent episode's outcome, with two thirds from failed parents, and every analysis re-weights by
the inverse inclusion probability (amendments 57, 65 (4)).

**Split.** Leave one task out: fold i tests on task i, validates on task i+1 and trains on the other 8, always by
whole task (spec §7). Every decider is evaluated on a task it never saw.

**What the pilot told us (S21).** From failed-parent points, success was 10% if X-VLA continued, 24% after one
π0.5 call, 31% after three and 40% at maximum escalation. So π0.5 does rescue failures, but most failed states are
not rescued by one call. Under the spread-sampling cascader's profile, 0 of 59 failed-parent points were positive,
because its sampling alone used up the time limit. That triggered the pre-declared stop rule and the re-plan
(section 4).

**Known weakness.** Positives are clustered: tranche A's 138 positive points come from 63 episodes, and in task 9
25 points come from 2 episodes (S25). Intervals therefore resample whole episodes, and per-point counts are
optimistic.

## 3. On what compute

| Machine | Used for | Measured |
| --- | --- | --- |
| Google Cloud g2-standard-16 Spot VM, one NVIDIA L4 | Phase 0 and Phase 1 | $50 credit, spend guard hard limit $45.00; real price $0.6865 per hour (S24). $7.53 spent at the freeze (`docs/STATUS.md` on `harness-v1`). Final spend and VM hours **TBD** |
| NVIDIA DGX Spark (GB10, aarch64, 121 GiB) | Reproduction, training, evaluation, DAgger | Rows below |
| Colab GPU | Reference run | V36 to V38; the GPU model is uncertain (U18) |

Measured on the Spark:

| Run | Time | Source |
| --- | --- | --- |
| Model calls at batch 1: X-VLA 0.366 s, π0.5 0.311 s | medians of 30 calls | V43 |
| π0.5 parity reproduction, 100 episodes, one at a time | 55 min | `References/spark-phase0/README.md` on `spark-port` |
| X-VLA base reproduction, 500 episodes with full recording, 8 workers | 8 h 20 min | V49 |
| X-VLA-alone evaluation, 500 episodes, recording off, 8 workers | 37 min | V53 |
| Dry-run labels: 40 points, 200 branch jobs, 8 workers | 19 min | V54; `notes/dryrun-writeup.md` |
| Dry-run training: 4 variants, 10 folds, 40 points, CPU | 38 s | `notes/dryrun-writeup.md` |
| Serialising π0.5 (see below), per 500 episodes | +3% at 10% π0.5 steps, +14% at 31%, +103% at 90% | V51 |
| Training on the real labels; each evaluation method; the DAgger round | **TBD** | |

The concept document estimated 85 GPU-hours for its original plan (`docs/CONCEPT.md` §3). The total actually used
is **TBD** and will be reported beside that estimate.

**Cost per decision.** The clock charges the L4's calibrated latencies, not the Spark's, so results do not depend
on which machine ran them (A13). From the frozen calibration: X-VLA costs 0.702 s per 30 actions, about 0.023 s of
model time per control step; π0.5 costs 0.716 s per 10 actions, about 0.072 s per step, before any network time
(our arithmetic from the calibration file). The mean network time per request and each profile's average charge
per decision point are a planned analysis (amendment 63 (3c)): **TBD**.

## 4. How we know whether it worked

### Baselines

All on the same 500 scenes and the same evaluation seeds as the deciders, so every comparison is paired by episode
(spec §10):

- **X-VLA alone** (never escalate): 408/500 on the Spark, provisional (V53).
- **π0.5 alone**, with and without the time limit: **TBD**.
- **Fixed schedule:** escalate at evenly spaced decision points, matched to the cascader's π0.5 usage: **TBD**.
- **Random escalation** at each learned decider's usage: **TBD**.

### Stop numbers

| Rule | Set where | Outcome |
| --- | --- | --- |
| Stop if the gap between the two models is below 15 points | `docs/CONCEPT.md` §4 | Measured gap: 13.2 points with each model at its own step limit, 14.6 with both at 520 steps (V37). The gap is under the bar. The team accepted it as enough to route (D2), which supersedes the 15-point number. The rule was relaxed after the measurement, and we say so. |
| Stop if every routing signal has AUROC below 0.65 for small-model failure on held-out tasks | `docs/CONCEPT.md` §4 | On the Spark's base rollouts, compared only at equal step: router 0.628, router + history 0.669, cascader 0.658, cascader + history 0.699 (`notes/cascader-intent-screen.md`). The plain router is under the bar; the others are over it. This was used for design only. On Phase 1 labels: **TBD**. |
| Stop before Phase 1 if too few labelled points would be positive | amendments 58 and 62, set before the pilot's results | Fired for the spread-sampling cascader: 0 of 59. Re-plan: `cascader_nospread` became the headline cascader, the spread variants became ablations, and branches b3 and b4 were dropped (amendment 63). Under the router's profile 13 of 56 were positive (S21). |
| Spark reproduction: exact McNemar p at least 0.05 against the L4 and against the reference run | `ops/spark/README.md` on `spark-port`, written before the runs | Passed for both models (V49). |
| DAgger go or no-go | `docs/plan-to-dec3.md` | Decided on the evening of Nov 28: **TBD**. |

### What counts as success

The concept document's bar, kept: on held-out tasks the best decider is within 3 points of π0.5 alone, escalates
at no more than half of the decisions, and beats random escalation at the same usage (`docs/CONCEPT.md` §4). After
the instructor's feedback on the concept, the first objective is cost: π0.5 usage is the quantity to minimise, and
success is the constraint (`docs/pitch/claude-design-prompt.md`, "Step 1, cost first").

With 500 paired episodes, a difference in success rate between two deciders smaller than about 3 points is unlikely
to be distinguishable from noise (A; `docs/cascader-design.md`, summary item 5). The write-up is therefore planned
around π0.5 usage, simulated time and the offline benefit analysis, and a clear negative result is reported as
such.

### The pre-registered analysis

The plain comparison of router and cascader mixes two things: memory of earlier robot states, which a router could
also keep, and information that exists only in X-VLA's commands. A design study on the Spark's base rollouts
(label: "the episode fails"; no Phase 1 label read) found both effects at about the same size
(`notes/cascader-signal-study.md`, `notes/cascader-intent-screen.md`):

| Step-stratified held-out AUROC for "the episode fails" | No memory | Memory |
| --- | --- | --- |
| No X-VLA information | router 0.628 | `router_hist` 0.669 |
| X-VLA information | cascader 0.658 | `cascader_hist` 0.699 |

Memory added +0.041 [+0.021, +0.060]; X-VLA information on top of memory added +0.030 [+0.006, +0.054]. These are
logistic models, on one platform, and about predicting failure, which is not the same as predicting that a π0.5
call helps. Sampled spread added nothing measurable at a cost of 0.85 s to 1.55 s per decision point (V47;
`notes/cascader-signal-study.md`).

So we fixed a 2 x 2 before opening any Phase 1 label (`docs/amendment-2x2-draft.md`, D10):

- **Four variants** on identical rows, labels, weights, model family, folds and λ procedure: `router`,
  `router_hist`, `cascader_nospread`, `cascader_hist`. The feature list is frozen.
- **Metric: the benefit curve.** For each held-out task, rank its labelled points by p(one call) - p(continue).
  At each escalation rate, the gain is the weighted mean of (b2 - b1) over the points escalated, counted per
  offered point. Random escalation at the same rate is reported beside it.
- **Primary contrast:** `cascader_hist` minus `router_hist`, gain at a 10% escalation rate, pooled as the
  unweighted mean over the 10 tasks. This is the value of X-VLA's information with memory held equal.
- **Secondary:** memory (`router_hist` minus `router`), X-VLA information without memory (`cascader_nospread`
  minus `router`), their interaction, the same at 20% and at the validation-chosen λ, and failure AUROC. No
  correction for multiple comparisons; every interval is reported.
- **Intervals:** 1,000 resamples of whole episodes within each task, the same resamples for all four variants.
- **After labels are opened:** no feature, metric or contrast changes. Anything else is labelled exploratory.

The headline live comparison remains `cascader_nospread` against `router` (amendment 63).

### Things we found that a reader should know

- **Rendering on the Spark is not bit-repeatable.** With the simulator's stock 4x MSAA, one frozen state rendered
  300 times gives two images that differ by one level at one pixel (V44). Over 120 repeated episode pairs, 109
  were identical and 4 changed outcome (3.3%), all in task 8 (V45). Turning MSAA off changes outcomes, so we kept
  it and treat Spark results statistically (D5). The Spark golden set of 5 decision points, chosen outside tasks 3
  and 8, replays exactly in 10 of 10 fresh processes (V52).
- **π0.5 on the Spark depends on batch position.** At 2 to 6 rows the GPU's bfloat16 matrix kernel rounds
  alternate row groups differently, so a request's output depends on its row. Executed actions differ by at most
  0.0029 (V50). No setting removes it, so on the Spark π0.5 serves one request at a time through a gate, and every
  gated result matched its alone result bit for bit, 1,272 of 1,272 (V51, D9).
- **A server bug.** π0.5's server returned HTTP 422 on every call; found on the Spark, fixed on `harness-v1`
  (V48).
- **Live inputs equal training inputs.** In the dry run the decider's live inputs matched the training builder's
  on recorded points with a maximum difference of 0.0 in every column, for all four variants (V54).

## 5. Results

**TBD.** Every table below is filled from files that the commands in section 6 write. None of these numbers exist
yet.

### 5.1 Offline: the pre-registered 2 x 2 (Phase 1 labels)

Labelled points used: **TBD**. Tasks left out, if any: **TBD**.

| Variant | Gain at 10% | Gain at 20% | Gain and rate at chosen λ | Random at the same rate | Failure AUROC |
| --- | --- | --- | --- | --- | --- |
| `router` | TBD | TBD | TBD | TBD | TBD |
| `router_hist` | TBD | TBD | TBD | TBD | TBD |
| `cascader_nospread` | TBD | TBD | TBD | TBD | TBD |
| `cascader_hist` | TBD | TBD | TBD | TBD | TBD |

| Contrast | Gain at 10% [95% interval] | Gain at 20% | At chosen λ |
| --- | --- | --- | --- |
| **Primary: X-VLA information given memory** (`cascader_hist` - `router_hist`) | **TBD** | TBD | TBD |
| Memory (`router_hist` - `router`) | TBD | TBD | TBD |
| X-VLA information without memory (`cascader_nospread` - `router`) | TBD | TBD | TBD |
| Interaction | TBD | TBD | TBD |

### 5.2 Live evaluation on the Spark (500 episodes per method, held-out task per fold)

| Method | Success | π0.5 share of steps | π0.5 requests per episode (failed) | Simulated time per episode | Ends: success / step limit / time limit |
| --- | --- | --- | --- | --- | --- |
| X-VLA alone | 408/500 (provisional, V53) | 0 | 0 | TBD | 408 / 92 / 0 |
| π0.5 alone, no time limit | TBD | 100% | TBD | TBD | TBD |
| π0.5 alone, under the time limit | TBD | 100% | TBD | TBD | TBD |
| `router` | TBD | TBD | TBD | TBD | TBD |
| `cascader_nospread` | TBD | TBD | TBD | TBD | TBD |
| `router_hist` (if run live) | TBD | TBD | TBD | TBD | TBD |
| `cascader_hist` (if run live) | TBD | TBD | TBD | TBD | TBD |
| Fixed schedule at matched usage | TBD | TBD | TBD | TBD | TBD |
| Random at matched usage | TBD | TBD | TBD | TBD | TBD |

Paired differences on the same episodes (success, π0.5 steps, simulated time), each over all 10 tasks, over the 8
without tasks 4 and 8, and for tasks 4 and 8 apart (spec §10): `cascader_nospread` minus `router`: **TBD**; each
decider minus random at its usage: **TBD**.

Against the bar: within 3 points of π0.5 alone? **TBD.** At most half of the decisions escalated? **TBD.** Beats
random at the same usage? **TBD.**

### 5.3 DAgger round

Run or not: **TBD** (decided Nov 28). If run: before against after for `router` and `cascader_nospread`, and
deciders trained with and without the Spark-labelled points (`docs/spark-section17-draft.md`, S7): **TBD**.

### 5.4 Phase 0 on two machines (final)

Successes at 520 steps, per task (`References/spark-phase0/tables/` on `spark-port`; V53):

| Task | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| X-VLA, reference run (of 50) | 36 | 36 | 44 | 46 | 34 | 42 | 35 | 40 | 43 | 49 | 405 |
| X-VLA, harness on the L4 | 30 | 34 | 45 | 46 | 35 | 44 | 34 | 43 | 39 | 48 | 398 |
| X-VLA, harness on the Spark | 32 | 33 | 44 | 48 | 33 | 43 | 37 | 42 | 44 | 47 | 403 |
| X-VLA, Spark evaluation seeds (provisional) | 30 | 38 | 45 | 47 | 34 | 43 | 38 | 44 | 40 | 49 | 408 |
| π0.5 parity, reference run (of 10) | 10 | 10 | 10 | 10 | 10 | 10 | 9 | 10 | 9 | 9 | 97 |
| π0.5 parity, L4 | 10 | 10 | 8 | 10 | 9 | 10 | 10 | 10 | 8 | 9 | 94 |
| π0.5 parity, Spark | 10 | 10 | 9 | 10 | 9 | 10 | 10 | 9 | 4 | 9 | 90 |

| Paired comparison, exact McNemar | p |
| --- | --- |
| X-VLA, L4 against the reference | 0.47 (S22) |
| X-VLA, Spark against the L4 | 0.625 (31 episodes only the L4 solved, 36 only the Spark) |
| X-VLA, Spark against the reference | 0.878 |
| π0.5, Spark against the L4 | 0.289 (6 and 2) |
| π0.5, Spark against the reference | 0.065 |

The π0.5 result in task 8 on the Spark (4 of 10 against the L4's 8) is the largest single difference and sits
inside a comparison that passes only narrowly against the reference (p = 0.065). We report it rather than explain
it: the cause is **unknown**.

## 6. How to reproduce

The code is on branches of this repository. Merging them into `main` for the submission is **TBD**.

| Branch | Commit | Contents |
| --- | --- | --- |
| `main` | TBD | Documents, early timing script |
| `harness-v1` | `dabd18f` | Harness v1.0, operations, spec, L4 Phase 0 reference files |
| `spark-port` | `2c30121` | aarch64 images, Spark step runner, Phase 0 reproduction and its results |
| `spark-eval` | `7c5b75d` | Evaluation driver, live deciders, π0.5 gate, Spark branch runner |
| `train-fixes` | `bde8c4a` | Training code with weights, the λ fallback and episode-level intervals |
| `cascader-2x2` | `2e1083b` | The 2 x 2 variants and the benefit analysis |

**Needs.** Unit tests need only Python 3.10 or later. Everything with a simulator or a model needs the container
images, an NVIDIA GPU, the model weights from the Hugging Face Hub, and an account that has accepted the terms of
the gated `google/paligemma-3b-pt-224` tokenizer (V9, V14). Results on the Spark are statistical, not bit for bit
(D5).

Unit tests (`harness-v1`, `docs/STATUS.md`):

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]' && .venv/bin/python -m pytest
```

Check the published Phase 0 comparison without a GPU (`spark-port`, `References/spark-phase0/README.md`):

```bash
grep -v '^#' ops/spark/spark-phase0.sha256 | shasum -a 256 -c
```

Then join `References/spark-phase0/runs/base-runs.csv` with `References/l4-phase0/runs/base-runs.csv` (on
`harness-v1`) on `run_id` and take the exact binomial test on the discordant pairs.

Build the aarch64 images and run the host checks and tests (`spark-port`, `ops/spark/README.md`):

```bash
containers/aarch64/build.sh <commit>
ops/spark/run.sh 010 015 020 030 040 050 090
```

Reproduce Phase 0 on the Spark:

```bash
REPRO_PHASE=pi05_parity ops/spark/run.sh 620
REPRO_PHASE=base ops/spark/run.sh 620
```

Train the four variants and run the pre-registered analysis (`cascader-2x2`; CPU only):

```bash
python -m vlar_train --records <records folder> --label-map <label map> --variants 2x2 --out <training output>
python -m vlar_train.benefit --out <training output>
```

A dry run on synthetic points, with no data: `python -m vlar_train --synthetic --variants 2x2 --out <folder>`.

Evaluate (`spark-eval`, `ops/spark/README.md`):

```bash
ops/spark/run.sh 650                          # smoke test: servers, gate, a few episodes per method
EVAL_METHOD=xvla_only ops/spark/run.sh 640    # X-VLA alone, 500 episodes
```

The other methods (`pi05_only`, `fixed`, `random`, `decider`) are planned and run with `ops/spark/evaluate.py`,
described in `ops/spark/README.md`. The exact command lines for the live decider runs, for loading several label maps, and for the figures are **TBD**
until those runs are done.

**Data availability.** The Phase 1 records (snapshots, features, labels) are not in the repository; the project's
cloud storage held 36.2 GB in all on Nov 26, container images included (`docs/HANDOFF.md` on `harness-v1`). How they are shared for the submission is **TBD**.
The small per-episode result files for Phase 0 on both machines are in `References/`.

## 7. Limits

- One benchmark suite, in simulation, with 10 tasks. Held-out-task results rest on 10 folds.
- Latencies and the network are modelled. The clock charges L4 latencies measured once; the network model's
  parameters are assumptions (spec §5), not measurements of a real link.
- Labels measure one π0.5 call against X-VLA continuing alone, not against the decider's own later decisions. The
  DAgger round exists to address this and may be cut.
- Labels come from the L4 and evaluation from the Spark. The two agree statistically on Phase 0 (V49), and that
  is the only bridge between them.
- The 2 x 2 feature list was chosen over several passes on one dataset and one label; the disclosure is in
  `docs/amendment-2x2-draft.md`, item (4).
- The 15-point gap rule was relaxed after the measurement (D2).

## Documents

- [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md): every claim with its label and evidence.
- [docs/CONCEPT.md](docs/CONCEPT.md): the concept document as submitted on Oct 13 (it describes the earlier
  SmolVLA design).
- [docs/amendment-2x2-draft.md](docs/amendment-2x2-draft.md): the pre-registered analysis.
- [docs/cascader-design.md](docs/cascader-design.md), [docs/label-split-review.md](docs/label-split-review.md):
  design reasoning.
- [docs/plan-to-dec3.md](docs/plan-to-dec3.md): the schedule to the poster session.
- [docs/poster-outline.md](docs/poster-outline.md): the poster skeleton and the list of figures.
- `docs/SPEC.md`, `docs/STATUS.md`, `docs/PILOT-REPORT-2026-11-25.md` on branch `harness-v1`: the design, its
  amendment log and the pilot.
- `notes/`: working notes cited above (`cascader-signal-study.md`, `cascader-intent-screen.md`,
  `dryrun-writeup.md`, `pi05-batch4-diagnosis.md`, `msaa-determinism-second-opinion.md`). They are not in the
  repository yet: **TBD**, copy them into `docs/notes/` with machine paths removed.

## Conventions

- Every claim in the documents is labelled verified, stated in a source, assumed or unknown.
- Model weights, third-party clones, records and videos stay out of git.
- No hostnames, usernames, network addresses or cloud account identifiers in this repository.

## References

1. Zheng et al. X-VLA: Soft-Prompted Transformer as Scalable Cross-Embodiment Vision-Language-Action Model.
   arXiv:2510.10274. Code and adapters: https://github.com/2toinf/X-VLA
2. Black et al. (Physical Intelligence). π0.5: a Vision-Language-Action Model with Open-World Generalization.
   arXiv:2504.16054, 2025.
3. Liu et al. LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. arXiv:2306.03310, 2023.
4. Hugging Face. LeRobot documentation: LIBERO. https://huggingface.co/docs/lerobot/libero
5. Dekoninck et al. A Unified Approach to Routing and Cascading for LLMs. arXiv:2410.10347.
6. Chen et al. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance.
   arXiv:2305.05176.

References 1, 5 and 6 were checked by title and abstract only (`docs/cascader-design.md`, References).
