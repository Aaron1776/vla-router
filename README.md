# vla-router: when should a small onboard robot model call a large remote one?

CSCI 5942 (AI Engineering, CU Boulder), semester project. Team: Oscar Rodriguez and Miguel Ramirez-Aleman.
Final submission for the poster session on December 3, 2026.

> **Status, 2026-12-03.** Results are in. Every result is labelled **registered** (its analysis was fixed before
> the run it governs) or **exploratory** (decided after results were seen, uncorrected). The few items still
> missing are listed in section 8.

## Summary

A simulated robot arm runs a small vision-language-action model (VLA), X-VLA (0.9B parameters, LoRA adapter), on
LIBERO-Long: 10 long household tasks with 50 fixed initial states each, 500 episodes in all. Every 10 control steps
a small learned **decider** may escalate to a large remote VLA, π0.5, for the next 10 steps. Escalation is limited
by a budget of 260 π0.5 steps per episode, a per-task time limit on a simulated clock, and a simulated network that
delays and drops requests.

**The question, cost first:** how close can the system get to π0.5's success rate while using π0.5 as little as
possible, and does a decider that sees X-VLA's proposed actions (a **cascader**) spend π0.5 calls better than one
that sees only the observation (a **router**), when both pay the same overhead?

**The answer (registered).** Neither the router nor the cascader learned when to escalate.

- Offline, no decider ranks the benefit of a π0.5 call above chance on held-out tasks: no variant's gain exceeds
  random escalation at the same rate (registered; an exploratory benefit AUROC is 0.48 to 0.50).
  The pre-registered primary contrast, `cascader_hist` minus `router_hist` at a 10% escalation rate, is -0.0069
  [-0.0159, -0.0003]; by the registered rule the verdict is "reversed".
- Live, under the time limit, no learned decider beat X-VLA alone: 378, 392, 398 and 379 successes of 500 against
  X-VLA's 408. π0.5 alone scores 451 within the limit and 479 without it.
- `cascader_hist`, the one decider with a matched random run, lost to random escalation at its own usage: -0.074
  [-0.112, -0.034], Holm p = 0.0009.

**Why (exploratory).** A few random calls, spread thinly, recover most of the gap: random escalation on about
12.5% of steps scores 442 of 500 within the limit. Concentrated calls, whether learned or placed with privileged
knowledge of where X-VLA fails, run episodes out of time. The lesson we take: labels that price a single π0.5 call
do not price the time cost of repeated calls in one episode.

Sources for every number in this summary: section 5 and [docs/results-2026-11-29.md](docs/results-2026-11-29.md).

| Stage | State | Source |
| --- | --- | --- |
| Reference run: both models standalone on LIBERO-Long | done: π0.5 478/500, X-VLA 405/500 at 520 steps | V36 |
| Phase 0: harness built, checked and frozen as v1.0 on a cloud L4 | done: X-VLA 398/500 against the reference's 405, exact McNemar p = 0.47 | S22 |
| Phase 0 reproduced on a second machine (DGX Spark, aarch64) | done: X-VLA 403/500, π0.5 90/100, statistically equal to the L4 | V49 |
| Phase 1: labels from scripted branch rollouts on the L4 | done: 1,390 labelled decision points | `docs/notes/2x2-learning-plan.md` |
| Pre-registered 2 x 2 analysis (memory by X-VLA information) | logged as amendment 78 before any Phase 1 label file was opened; run | spec §17 |
| Live evaluation of the four deciders, 2,000 episodes | done (registered) | section 5.2 |
| Scripted baselines R1 to R4 | done (registered in a draft amendment that Miguel had not yet reviewed) | section 5.3 |
| DAgger round | dropped from the registered plan, then run as exploratory | section 5.5 |

Identifiers such as V49, S22 and D7 point to rows of [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md), where every claim
is labelled **V** (verified by a run of ours, with the evidence), **S** (stated in a named source, not tested by
us), **A** (assumption), **U** (unknown) or **D** (team decision). "spec §n" is `docs/SPEC.md` (from branch
`harness-v1`); "amendment n" is an entry in its §17 log. A path cited as "on `<branch>`" comes from that branch
(section 6).

## Changes from the concept document (Oct 13)

Planned is what [docs/CONCEPT.md](docs/CONCEPT.md) proposed; Done is what this README reports. Why cites a record
made at the time where there is one. Reasons marked (team, written Dec 3) are our own account, written for this
table; "not recorded" means we have neither.

| Planned | Done | Why |
| --- | --- | --- |
| Small model: SmolVLA, 450M parameters | X-VLA, 0.9B, with the LIBERO-Long LoRA adapter (D1) | We needed a small model within about 20 points of π0.5, so that a decider has a reason to choose the small model (team, written Dec 3). In our own runs SmolVLA's released checkpoints scored about 50% on LIBERO-10, against the 71% published (concept §2); those runs are not in the repository (team, written Dec 3). |
| Benchmarks: LIBERO-10 and LIBERO-Plus as headline; Spatial, Object and Goal as control | LIBERO-Long (LIBERO-10) only | LIBERO-Plus became a stretch goal, to run only if a decider improved on LIBERO-Long with time to spare; none did (team, written Dec 3). Spatial, Object and Goal were to be added only if LIBERO-10 alone was not enough (concept §2); the learning curve suggests more training data would not have helped the registered MLPs (exploratory; `docs/notes/2x2-learning-curve.md`). |
| Harness: a routing model server for AllenAI's vla-evaluation-harness | Our own harness v1.0 (section 1) | Collecting labels and testing both needed the two models acting in the same simulated episode, which AllenAI's harness did not have (team, written Dec 3). |
| Deciders: a 2 x 2 of router or cascade, each as a hand-written rule or a learned classifier | A 2 x 2 of memory by X-VLA information, all learned; scripted rules only as baselines; spread sampling offline only | Spread sampling: the pilot's stop rule fired under `cascader_full`'s profile, 0 positive of the 25 scorable of 59 failed-parent points (S21; amendment 63, D7), and sampled spread added nothing measurable to predicting failure at 0.85 s to 1.55 s per point (V47; costs in section 3). The new axes: memory and X-VLA information each added about as much to predicting failure in the design study (D10, `docs/notes/cascader-signal-study.md`). No hand-written deciders: a choice of experiment design, with no further reason (team, written Dec 3). |
| Labels: 2,000 gold labels, plus a proxy label (the distance between the two chunks) validated on them | 1,390 branch-rollout labels (X-VLA continues against one π0.5 call, 3 seeds each), no proxy | Fewer labels than planned because the compute budget was tight (team, written Dec 3). More would not have helped the registered MLPs, which stay at chance from 272 to 1,037 training points; a small linear model improved slightly (exploratory; `docs/notes/2x2-learning-curve.md`). The new label design and dropping the proxy: not recorded |
| Split: train on 9 tasks, test on the tenth | Train on 8, validate on the next, test on the held-out one | Early stopping and λ are chosen on the validation task (spec §7, §8) |
| Network: a sweep of delay, jitter and loss | One fixed setting: 60 ms median round trip, 5% failures | After the instructor's cost-first feedback the sweep became Step 2 (`docs/pitch/claude-design-prompt.md`), and there was no time to reach it (team, written Dec 3). |
| Measure: success within a per-decision deadline, against mean and 95th-percentile latency | Success within a per-task time limit on a simulated clock, with π0.5 use as the cost to minimise | The instructor's feedback on the concept: with deadlines the router becomes a jitter predictor, so cost comes first and success is the constraint (`docs/pitch/claude-design-prompt.md`, "Step 1, cost first") |
| Baselines: always-local, always-remote, random at the same rate, an oracle | X-VLA alone, π0.5 alone, random at matched rates, early-first, and the privileged rule R1 in place of an oracle | Scripted runs replaced the spec's baselines, which were matched to post-DAgger deciders, when DAgger left the registered plan (section 4). An oracle would have to know, live, whether X-VLA is about to fail, which no live run can know (team, written Dec 3). R1 is a runnable positive control instead: it uses privileged knowledge of the scenes where X-VLA failed before, to show what well-placed calls are worth (`docs/notes/2x2-learning-plan.md`). |
| Compute: about 85 GPU-hours on the DGX Spark, a MacBook as the robot-side node, the course cluster for overflow | The cloud L4 (57.81 h, $44.24; section 3), the Spark (66.74 h logged) and Colab for the reference run; a Mac for development and unit tests (spec §18), not as a robot-side node; the course cluster not used | Evaluation on the Spark because Oscar had no cloud credits left (D3). Colab was the easiest way to run candidate models on the same benchmark when choosing the two models (team, written Dec 3). The L4 because Miguel had an unused $50 cloud credit, and queueing on the shared course cluster would have slowed the many smoke tests (team, written Dec 3). |
| Not in the concept | The DAgger round (spec §9), run as exploratory (section 5.5) | Dropped from the registered plan on Nov 27 for the time left and the offline result at chance (`docs/amendment-followup-draft.md`, item 1). The learning curve predicted it would not help (same item); with the Spark idle before the cutoff, it was run as an exploratory check of that prediction, outside the registered plan (team, written Dec 3). |

What stayed the same: π0.5 as the large model, a decision every 10 actions, the success bar, and testing on tasks
the decider never trained on. The stop numbers and how each came out are in section 4.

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
| Training runs, live evaluation, scripted baselines, the exploratory DAgger rounds | Oscar (amendment 65, D8) | `docs/results-2026-11-29.md`, `docs/notes/dagger-round.md` |
| Review of the results and of the follow-up amendment draft | Miguel | `docs/results-2026-11-29.md`, "Decisions made without Miguel's sign-off" |

The work was done in Claude Code sessions directed by each of us (`docs/STATUS.md` on `harness-v1`, "How the work is
run"); each run, its command and its result are recorded in `docs/ASSUMPTIONS.md` and the spec's amendment log.

## 2. On what data

We train no VLA. All data comes from the LIBERO simulator and the two released checkpoints.

| Dataset | Size | Made on | State |
| --- | --- | --- | --- |
| Reference run, per-episode results | 500 episodes per model | Colab | done (V36) |
| Base rollouts: X-VLA alone in the harness, every decision point measured and snapshotted | 500 episodes | L4 | done (S22) |
| The same 500 base rollouts, re-run for the reproduction | 500 episodes, 15,671 decision points, 97 failing episodes | Spark | done (V49; `docs/notes/cascader-signal-study.md`) |
| π0.5 parity | 100 episodes | L4 and Spark | done (S22, V49) |
| Label pilot: branches b1 to b4 at 109 labelled points | 1,221 branch runs | L4 | done; kept out of training (S21, amendment 65 (4)) |
| Phase 1 labels, tranche A | 640 base decision points (64 per task) | L4 | done; 138 positive points, from 63 episodes (amendment 65, S25) |
| Phase 1 labels, tranche B | 640 decision points (64 per task) in 320 exploration episodes, chosen from 2,838 screened with recording off and re-run with full recording (amendment 56) | L4 | done (amendment 65 (5); counts: `docs/HANDOFF.md` on `harness-v1`, "Pre-deletion checks") |
| Phase 1 labels, final tier | 110 base decision points (11 per task): the next points of tranche A's stratified draw, so A and the final tier are one draw | L4 | done (amendments 65 (5), 76 (2); inclusion probabilities in `handoff/final-tier-inclusion.json` in the L4 data) |
| Phase 1 labels, all tranches (base and exploration parents) | 1,390 labelled points from about 600 episodes; 1,296 used by the registered analysis | L4 | done (`docs/notes/2x2-learning-plan.md`, `docs/notes/dagger-alternatives-review.md` §2) |
| DAgger points (exploratory) | 640 labelled points: 320 from `cascader_hist` episodes, 320 from `router_hist` episodes | Spark | done (`docs/notes/dagger-round.md`) |
| Live evaluation and baseline episodes | 500 per method, all on the same scenes and seeds | Spark | done (section 5) |

**Phase 1 on the L4.** The three tranches ran 7,590 branch rollouts as jobs: 3,200 for tranche A, 3,840 for
tranche B and 550 for the final tier. At a base point the base rollout itself is b1's first seed, so A and the final
tier need 5 jobs per point and B needs 6 (spec §7; `src/vlar_ops/branchplan.py` on `harness-v1`). Before B, the
2,838 screened episodes and the 320 re-runs were jobs too (all counts: `docs/HANDOFF.md` on `harness-v1`,
"Pre-deletion checks").

- **Preemptions:** 11 on the Phase 1 VM, between its creation on 2026-11-25 06:27Z and its deletion on 2026-11-27
  11:33Z (Cloud Logging system events, read 2026-12-03). The restart watcher's log (`outputs/l4-retry/retry.log`,
  not in the repository) records 9 of them. The other two came at the first boot (2026-11-25 06:41Z), when the
  watcher did not yet classify stops, and during a start (2026-11-26 07:48Z), which it logged as a plain stop. The
  Phase 0 and pilot VM (2026-11-23 03:51Z to 2026-11-25 02:03Z) was never preempted: all 9 of its stops were its own
  shutdowns (same events).
- **VM cost of the labels**, as the spend ledger estimates it: guard time plus 180 s per boot, at the hourly price
  the ledger held (`vla-router/ops/ledger.json` in the L4 data). An estimate, not billed cost. Phase 1: $26.00 (parts rounded)
  (tranche A $5.28, the screen $4.88 and its top-up $1.90, tranche B's re-runs and branches $13.10, the final tier
  $0.85). The pilot: $2.37, priced at the $0.46 to $0.472 per hour the ledger assumed then; at the real $0.6865 per
  hour (S24), its 5.02 h (section 3) come to about $3.45.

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

**What the labels turned out to hold (exploratory, `docs/notes/2x2-learning-plan.md`).** The 3-seed benefit label
is about 0.8 reliable, so the labels are not the weak point. The benefit of one call is real and early: at
failed-parent points in steps 0 to 170, success is 0.285 if X-VLA continues and 0.533 after one π0.5 call, falling
to 0.009 and 0.073 after step 340. Which episodes fail is mostly a property of the scene: of the 102 scenes where
the L4 base rollout failed, X-VLA failed again in 60% on the Spark's evaluation seeds, against 8% of the other 398.

## 3. On what compute

| Machine | Used for | Measured |
| --- | --- | --- |
| Google Cloud g2-standard-16 Spot VM, one NVIDIA L4 | Phase 0 and Phase 1 | $50 credit, spend guard hard limit $45.00, lowered to $44.75 for the final tier of labels (amendment 76 (3)); real price $0.6865 per hour (S24). $7.53 spent at the freeze (`docs/STATUS.md` on `harness-v1`). Final, recorded 2026-12-03: **57.81 L4 VM hours**, Phase 0 15.49 h, pilot 5.02 h, Phase 1 37.24 h and the export boot before deletion 0.06 h (Cloud Logging audit events: instance insert, start, preemption, guest shutdown, delete; cross-checked against the spend ledger's 57.47 h of guard time and the restart watcher's log). **Spend: $44.24 of the $50 credit**, all project charges for usage dates 2026-11-22 to 2026-11-30, $0.00 billed after the credit (Cloud Billing console, read 2026-12-03). It includes 7.45 h of e2-standard-8 VMs that built the container images. The VMs and the bucket are deleted; the L4 data is kept in the handoff package (section 6) |
| NVIDIA DGX Spark (GB10, aarch64, 121 GiB) | Reproduction, training, evaluation, DAgger | Rows below |
| Colab GPU | Reference run | V36 to V38; the GPU model is uncertain (U18) |

Measured on the Spark:

| Run | Time | Source |
| --- | --- | --- |
| Model calls at batch 1: X-VLA 0.366 s, π0.5 0.311 s | medians of 30 calls | V43 |
| π0.5 parity reproduction, 100 episodes, one at a time | 55 min | `References/spark-phase0/README.md` on `spark-port` |
| X-VLA base reproduction, 500 episodes with full recording, 8 workers | 8 h 20 min | V49 |
| X-VLA-alone evaluation, 500 episodes, recording off, 8 workers | 37 min | V53 |
| Dry-run labels: 40 points, 200 branch jobs, 8 workers | 19 min | V54; `docs/notes/dryrun-writeup.md` |
| Dry-run training: 4 variants, 10 folds, 40 points, CPU | 38 s | `docs/notes/dryrun-writeup.md` |
| Serialising π0.5 (see below), per 500 episodes | +3% at 10% π0.5 steps, +14% at 31%, +103% at 90% | V51 |
| Scripted baselines R1 to R4, 500 episodes each | 1 h 51 min, 1 h 54 min, 1 h 57 min, 2 h 47 min | `docs/results-2026-11-29.md`, timeline |
| Live `cascader_hist`, one 50-episode fold | about 22 min with server start-up | `docs/notes/dagger-round.md` |
| DAgger small round (collect 250 episodes, label 320 points, retrain, evaluate 500) | about 9.1 h | `docs/notes/dagger-round.md` |
| DAgger full round (added to the small one; evaluates 1,000) | about 11.3 h | `docs/notes/dagger-round.md` |
| Retraining the 2 x 2 with 5 seeds on 2,030 points, CPU | 376 s | `docs/notes/dagger-round.md` |

Wall hours of GPU work on the Spark, summed from the step histories (computed; step wall time with the model
servers up, not utilisation):

| Campaign | Hours |
| --- | --- |
| Phase 0 reproduction | 9.36 |
| Golden set | 0.39 |
| X-VLA alone | 0.64 |
| π0.5 alone | 3.27 |
| Live round 1 (2,000 episodes) | 14.28 |
| R1 to R4 | 8.49 |
| X1 | 1.59 |
| X2 | 2.32 |
| DAgger (smoke 0.46, small 8.99, full 11.24, seed replicate 2.72) | 23.41 |
| **Total** | **63.76** |

Smoke tests, checks and dry runs add 2.99 h, for 66.74 h. Work outside the step runner (image builds, the signal
and intent studies, debugging sessions) is not logged. The concept document estimated 85 GPU-hours for its
original plan (`docs/CONCEPT.md` §3), a different design, so the two totals are close but not a like-for-like
check; 23.41 h of the total is exploratory DAgger work the plan did not contain.

**Cost per decision.** The clock charges the L4's calibrated latencies, not the Spark's, so results do not depend
on which machine ran them (A13). From the frozen calibration `b80124b2` and round 1's event logs (analysis 63 (3c),
computed by `clock_charges.py` in the sealed folder on the Spark):

| Charge | Simulated seconds |
| --- | --- |
| X-VLA call, 30 actions | 0.702 |
| One π0.5 request, mean | 0.890 = inference 0.716 + network 0.174 |
| of which network | upload 0.009, round trip 0.074, download 0.001, timeouts and backoff 0.091 |
| Decider overhead per offered point, chunk start or mid chunk: `router`, `cascader_nospread` | 0 or 0.141; mean 0.069 at round 1's mix, 0.092 at the base rollouts' mix |
| the same for `cascader_chunkspread` (not run live) | 0.847 or 0.141; mean 0.499 at round 1's mix, 0.384 at the base rollouts' mix |
| the same for `cascader_full` (not run live) | 0.847 or 1.549; mean 1.193 at round 1's mix, 1.307 at the base rollouts' mix |

- The π0.5 request has a median of about 0.79 s and a maximum of 3.4 s (an abandoned request). Of 15,543 requests
  in round 1, 1,176 attempts failed and 8 escalations were abandoned. Half of the mean network cost is waiting on
  failed attempts.
- Amendment 63 (3c) names the base rollouts' mix of chunk and mid points. The 500 L4 base rollouts have 15,764
  decision points: 5,441 at a chunk's start (34.5%) and 10,323 inside a chunk (`records/points/base` in the L4
  data). Weighting each profile's charges (`src/vlar_harness/configs/harness-v1.yaml`, `profiles`, on `harness-v1`)
  by that mix gives the second mean in each row; 0.847 s is the 5-sample call less the `/act` it replaces
  (1.549 - 0.702, the frozen calibration). The first mean is round 1's mix, from its event logs.
- Our arithmetic from these: 10 steps cost about 0.83 s when X-VLA drives an uninterrupted chunk under the router
  profile ((1.5 + 0.702 + 2 x 0.141) / 3), and about 1.39 s when π0.5 drives them (0.5 + 0.890). So each
  escalation adds roughly 0.56 s against per-task limits of 30 s to 62 s, and more when it forces X-VLA to
  re-plan afterwards.
- The cost that decided the results is that limit: the episodes it cut carried about 16 to 17 π0.5 calls each,
  the successes 1 to 8 (exploratory, `docs/results-2026-11-29.md`).

## 4. How we know whether it worked

### Baselines

All on the same 500 scenes and the same evaluation seeds as the deciders, so every comparison is paired by episode
(spec §10). The spec's baselines were matched to post-DAgger deciders; when DAgger left the registered plan they
were replaced by four scripted runs, fixed in `docs/amendment-followup-draft.md` before each run started:

- **X-VLA alone** (never escalate): 408/500 (V53).
- **π0.5 alone:** 479/500 without the time limit, 451 within it.
- **R1, privileged control (not a decider):** escalate at every decision point before step 170, only in the 102
  scenes where the L4 base rollout failed. It uses scene identity and a past outcome, which no decider may see.
- **R2, random** at R1's per-task rates. **R3, early-first:** the first N decision points of every episode, at the
  same usage. **R4, random** matched to `cascader_hist`'s escalation rates.
- Not run, and reported as not run: the spec's fixed schedule, step-matched random, random matched to
  `router_hist`, the λ sweep, and the learned deciders without the time limit.

**Tests.** Exact McNemar on success, a task-level sign-flip test on the per-task differences, and paired bootstrap
intervals (episodes resampled within task). The three key comparisons K1 to K3 are Holm-corrected as a family.

### Stop numbers

| Rule | Set where | Outcome |
| --- | --- | --- |
| Stop if the gap between the two models is below 15 points | `docs/CONCEPT.md` §4 | Measured gap: 13.2 points with each model at its own step limit, 14.6 with both at 520 steps (V37). The gap is under the bar. The team accepted it as enough to route (D2), which supersedes the 15-point number. The rule was relaxed after the measurement, and we say so. |
| Stop if every routing signal has AUROC below 0.65 for small-model failure on held-out tasks | `docs/CONCEPT.md` §4 | Design study on the Spark's base rollouts, compared only at equal step: router 0.628, router + history 0.669, cascader 0.658, cascader + history 0.699 (`docs/notes/cascader-intent-screen.md`); the plain router is under the bar. On the Phase 1 labels the quantity that matters, the benefit of a call, is ranked at chance by every decider: no gain over random at the same rate (registered), benefit AUROC 0.48 to 0.50 (exploratory). Under the spirit of this rule the project stops here and reports the negative as the finding, which is what this README does. |
| Stop before Phase 1 if too few labelled points would be positive | amendments 58 and 62, set before the pilot's results | Fired for the spread-sampling cascader: 0 of 59. Re-plan: `cascader_nospread` became the headline cascader, the spread variants became ablations, and branches b3 and b4 were dropped (amendment 63). Under the router's profile 13 of 56 were positive (S21). |
| Spark reproduction: exact McNemar p at least 0.05 against the L4 and against the reference run | `ops/spark/README.md` on `spark-port`, written before the runs | Passed for both models (V49). |
| DAgger go or no-go | `docs/plan-to-dec3.md` | No-go on Nov 27, on the offline result and the time left (`docs/amendment-followup-draft.md`, item 1). It was later run anyway as exploratory work. |

### What counts as success

The concept document's bar, kept: on held-out tasks the best decider is within 3 points of π0.5 alone, escalates
at no more than half of the decisions, and beats random escalation at the same usage (`docs/CONCEPT.md` §4). After
the instructor's feedback on the concept, the first objective is cost: π0.5 usage is the quantity to minimise, and
success is the constraint (`docs/pitch/claude-design-prompt.md`, "Step 1, cost first"). The outcome against this
bar is in section 5.6.

With 500 paired episodes, a difference in success rate between two deciders smaller than about 3 points is unlikely
to be distinguishable from noise (A; `docs/cascader-design.md`, summary item 5). The write-up is therefore planned
around π0.5 usage, simulated time and the offline benefit analysis, and a clear negative result is reported as
such.

### The pre-registered analysis

The plain comparison of router and cascader mixes two things: memory of earlier robot states, which a router could
also keep, and information that exists only in X-VLA's commands. A design study on the Spark's base rollouts
(label: "the episode fails"; no Phase 1 label read) found both effects at about the same size
(`docs/notes/cascader-signal-study.md`, `docs/notes/cascader-intent-screen.md`):

| Step-stratified held-out AUROC for "the episode fails" | No memory | Memory |
| --- | --- | --- |
| No X-VLA information | router 0.628 | `router_hist` 0.669 |
| X-VLA information | cascader 0.658 | `cascader_hist` 0.699 |

Memory added +0.041 [+0.021, +0.060]; X-VLA information on top of memory added +0.030 [+0.006, +0.054]. These are
logistic models, on one platform, and about predicting failure, which is not the same as predicting that a π0.5
call helps. Sampled spread added nothing measurable at a cost of 0.85 s to 1.55 s per decision point (V47;
`docs/notes/cascader-signal-study.md`).

So we fixed a 2 x 2 before opening any Phase 1 label (`docs/amendment-2x2-draft.md`, D10):

- **Logged** as amendment 78 on 2026-11-28, before any Phase 1 label file was opened (spec §17).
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

All four variants were evaluated live (amendment 78; section 5.2).

### Things we found that a reader should know

- **Rendering on the Spark is not bit-repeatable.** With the simulator's stock 4x MSAA, one frozen state rendered
  300 times gives two images that differ by one level at one pixel (V44). Over 120 repeated episode pairs, 109
  were bit-identical and 11 diverged; of those 11, 4 changed outcome (3.3% of pairs), all in task 8 (V45). Turning MSAA off changes outcomes, so we kept
  it and treat Spark results statistically (D5). The Spark golden set of 5 decision points, chosen outside tasks 3
  and 8, replays exactly in 10 of 10 fresh processes (V52).
- **The L4 replays whole episodes exactly.** Each of tranche B's 320 re-runs repeated its screened episode: 320
  compared, 0 failed (`vla-router/phase1b/reports/compare.json` in the L4 data). The check requires the runs table,
  every step and the event log to be identical bit for bit, apart from the re-run's own job id and the recording-mode
  fields. Caveat (amendment 74): the first comparison stopped the step on the job id, which differs by design; the
  check was changed to skip that one column, and the 8 re-runs finished by then were compared again and passed.
- **π0.5 on the Spark depends on batch position.** At 2 to 6 rows the GPU's bfloat16 matrix kernel rounds
  alternate row groups differently, so a request's output depends on its row. Executed actions differ by at most
  0.0029 (V50). No setting removes it, so on the Spark π0.5 serves one request at a time through a gate, and every
  gated result matched its alone result bit for bit, 1,272 of 1,272 (V51, D9).
- **Deciders silently stop escalating without a time limit.** Every decider takes the remaining time as an input.
  With the limit off the harness reports it as infinite, the deciders return NaN and never escalate
  (`docs/results-2026-11-29.md`, design findings). So the learned deciders have no "without limit" score.
- **A connection race in the evaluation client** caused two disconnects in live round 1; 4 episodes were rerun
  with the same seeds, and the client was fixed (`spark-eval` `f018d64`). The harness is unchanged.
- **A server bug.** π0.5's server returned HTTP 422 on every call; found on the Spark, fixed on `harness-v1`
  (V48).
- **Live inputs equal training inputs.** In the dry run the decider's live inputs matched the training builder's
  on recorded points with a maximum difference of 0.0 in every column, for all four variants (V54).

## 5. Results

All runs below are on the DGX Spark with harness v1.0, paired over the same 500 (task, initial state) pairs with
the evaluation seeds, and scored with the live time limit unless a column says otherwise. Differences are in
success proportion, with 95% paired bootstrap intervals. The numbers are copied from
[docs/results-2026-11-29.md](docs/results-2026-11-29.md), which copies them from the analysis outputs on the Spark.

**Status labels.** *Registered:* amendment 78, or the follow-up draft `docs/amendment-followup-draft.md`, fixed
before the run it governs. *Exploratory:* decided after results were seen, with no correction for multiple
comparisons. One caveat on "registered": the follow-up draft was written by Oscar after amendment 78's results were
unblinded, and its runs R1 to R4 were made before Miguel reviewed it. That and three other decisions made without
his sign-off are listed at the top of the results document.

### 5.1 Offline: the pre-registered 2 x 2 on Phase 1 labels (registered, amendment 78)

The registered result: lines 24 to 26 of `benefit.txt` in the sealed analysis folder on the Spark
(`$SPARK_WORK/vlar-data/sealed/benefit/`; file SHA-256
`f488bc06e15efc76637510fcbc4d8c41b2b2919864312a3d18dcf28349d98fe7`), unchanged:

```text
PRIMARY: xvla_given_memory, gain_at_10: -0.0069 [-0.0159, -0.0003]
VERDICT: reversed (supported: the 95% interval lies above zero; reversed: below zero; not shown: zero inside the interval, or no interval)
every other number is secondary, with no correction for multiple comparisons; intervals reported: 64
```

`xvla_given_memory` is `cascader_hist` minus `router_hist`, and `gain_at_10` is the gain at a 10% escalation rate.

Beside it, as the amendment draft requires (exploratory): retraining with 10 training-seed sets gives a primary
with mean +0.0009 and standard deviation 0.0035, and the registered -0.0069 is the lowest of the ten: -0.0069,
+0.0035, +0.0047, +0.0041, +0.0040, -0.0006, -0.0003, +0.0006, +0.0004, -0.0006 (`docs/notes/2x2-learning-curve.md`,
section 3). The
registered interval holds the trained models fixed, so it does not include this spread. We report the verdict as
logged and do not read it as evidence that X-VLA's information hurts.

Per variant, with 95% intervals (registered; read from `benefit.txt` in the sealed analysis folder on the Spark (`$SPARK_WORK/vlar-data/sealed/benefit/`)):

| Variant | Gain at 10% | Gain at 20% | Gain at chosen λ | Escalation rate at λ | Failure AUROC |
| --- | --- | --- | --- | --- | --- |
| `router` | -0.0034 [-0.0162, +0.0068] | -0.0007 [-0.0141, +0.0116] | -0.0024 [-0.0172, +0.0111] | 0.357 [0.320, 0.394] | 0.620 [0.554, 0.747] |
| `router_hist` | +0.0043 [+0.0009, +0.0083] | -0.0039 [-0.0175, +0.0077] | +0.0021 [-0.0112, +0.0137] | 0.332 [0.297, 0.365] | 0.609 [0.539, 0.744] |
| `cascader_nospread` | +0.0041 [-0.0020, +0.0108] | -0.0006 [-0.0139, +0.0114] | +0.0043 [-0.0069, +0.0138] | 0.232 [0.204, 0.261] | 0.609 [0.542, 0.747] |
| `cascader_hist` | -0.0026 [-0.0117, +0.0048] | +0.0000 [-0.0133, +0.0121] | +0.0044 [-0.0088, +0.0160] | 0.313 [0.274, 0.354] | 0.646 [0.575, 0.772] |

The same gains minus random escalation at the same rate (registered, same file):

| Variant | Excess at 10% | Excess at 20% | Excess at chosen λ |
| --- | --- | --- | --- |
| `router` | -0.0060 [-0.0161, +0.0034] | -0.0059 [-0.0161, +0.0040] | -0.0122 [-0.0210, -0.0034] |
| `router_hist` | +0.0016 [-0.0018, +0.0055] | -0.0092 [-0.0187, +0.0008] | -0.0094 [-0.0189, -0.0013] |
| `cascader_nospread` | +0.0015 [-0.0037, +0.0073] | -0.0058 [-0.0161, +0.0040] | -0.0037 [-0.0102, +0.0015] |
| `cascader_hist` | -0.0052 [-0.0124, +0.0014] | -0.0052 [-0.0152, +0.0046] | -0.0066 [-0.0161, +0.0019] |

No variant's excess over random is above zero at any of the three operating points, and two are below it at the
chosen λ. That is the registered basis for "at chance".

The benefit AUROC is an exploratory figure, not part of the registered report: the weighted AUROC of the
escalation score for "b2 beat b1", mean over tasks, recomputed from the saved test predictions in
`docs/notes/2x2-second-opinion.md` §1.3. It is 0.497 (`router`), 0.498 (`router_hist`), 0.483 (`cascader_nospread`)
and 0.502 (`cascader_hist`). The note does not name the deciders; the order is confirmed from its script (`a3.py`,
which loops over the variants in this order), kept with the working notes outside the repository. Per task the
value swings from 0.17 to 0.87. The deciders do predict failure weakly (failure AUROC 0.61
to 0.65); they do not predict where a call helps.

Contrasts (registered, same file):

| Contrast | Gain at 10% | Gain at 20% | Gain at chosen λ | Escalation rate at λ |
| --- | --- | --- | --- | --- |
| **Primary: X-VLA information given memory** (`cascader_hist` - `router_hist`) | **-0.0069 [-0.0159, -0.0003], "reversed"** | +0.0040 [-0.0008, +0.0096] | +0.0022 [-0.0072, +0.0118] | -0.0185 [-0.0548, +0.0173] |
| Memory (`router_hist` - `router`) | +0.0076 [-0.0012, +0.0196] | -0.0032 [-0.0087, +0.0013] | +0.0046 [-0.0062, +0.0153] | -0.0253 [-0.0611, +0.0093] |
| X-VLA information without memory (`cascader_nospread` - `router`) | +0.0075 [-0.0014, +0.0198] | +0.0001 [-0.0034, +0.0036] | +0.0067 [-0.0007, +0.0165] | -0.1251 [-0.1581, -0.0889] |
| Interaction | -0.0144 [-0.0303, -0.0015] | +0.0038 [-0.0027, +0.0109] | -0.0044 [-0.0221, +0.0095] | +0.1066 [+0.0571, +0.1576] |

The report holds 64 intervals. Only the primary is confirmatory; the rest are secondary and uncorrected, as the
amendment states, so the few that exclude zero (for example `router_hist`'s gain at 10%, whose excess over random
includes zero) are not findings.

Exploratory checks (`docs/notes/`): the primary rests on about five heavily weighted test points in tasks 4 and 5,
and dropping one episode moves its interval across zero; the learning curve of the registered MLPs is flat from 272
to 1,037 training points; the labels are about 0.8 reliable.

### 5.2 Live round 1: the four learned deciders (registered, amendment 78)

Each decider at its validation-chosen λ, on its fold's held-out task, 500 episodes each.

| Method | Success of 500 | Minus X-VLA alone | Exact McNemar p | π0.5 share of steps | Time-limit endings |
| --- | --- | --- | --- | --- | --- |
| X-VLA alone | 408 | | | 0 | 0 |
| π0.5 alone, within the limit | 451 | | | 1 | 28 |
| π0.5 alone, no limit | 479 | | | 1 | none |
| `router` | 378 | -0.060 [-0.100, -0.024] | 0.007 | 0.312 | 95 |
| `router_hist` | 392 | -0.032 [-0.066, +0.000] | 0.12 | 0.291 | 94 |
| `cascader_nospread` | 398 | -0.020 [-0.048, +0.008] | 0.22 | 0.198 | 72 |
| `cascader_hist` | 379 | -0.058 [-0.094, -0.022] | 0.004 | 0.300 | 110 |

- No learned decider beat X-VLA alone; two were worse with intervals excluding zero.
- The losses are mostly time-limit endings, 72 to 110 per decider, above all on task 2.
- None of the task-level sign-flip tests is significant.
- π0.5 shares and time-limit endings are from the sealed runner's reports (`paired`, `baselines`, `exploratory`), relayed 2026-12-01. For π0.5 alone, 28 is the
  number of no-limit successes that the limit removes (479 to 451).

### 5.3 Scripted baselines (registered in the follow-up draft)

| Run | Rule | π0.5 share | Success within the limit | Success without the limit | Lost to the limit |
| --- | --- | --- | --- | --- | --- |
| R1 | privileged control: every call before step 170 in the 102 scenes where the L4 base rollout failed | 0.125 | 420 | 456 | 36 |
| R2 | random at R1's per-task rates | 0.125 | 442 | 446 | 4 |
| R3 | early-first, N calls per episode | 0.130 | 432 | 434 | 2 |
| R4 | random matched to `cascader_hist` | 0.298 | 416 | 449 | 33 |

Key comparisons, Holm-corrected over the family of three, pooled over 10 tasks:

| | Comparison | Difference | Holm p (McNemar) | Sign-flip p |
| --- | --- | --- | --- | --- |
| K1, the value of learning | `cascader_hist` minus R4 | **-0.074** [-0.112, -0.034] | 0.0009 | 0.055 |
| K2, timing | R3 minus R2 | -0.020 | 0.34 | 0.43 |
| K3, knowing where X-VLA fails | R1 minus R2 | **-0.044** [-0.076, -0.012] | 0.021 | 0.19 |

- **K1:** the learned cascader did worse than random escalation at its own usage. K1 covers `cascader_hist` only:
  it is the one decider with a matched random run, so it does not show that the other three lost to random. The
  task-level sign-flip test is not significant (p = 0.055).
- **K3:** R1 and R2 make the same number of calls. R1, which knows which scenes fail and calls early in them,
  loses 36 successes to the time limit; R2, which spreads the same calls at random, loses 4. Without the limit R1
  is ahead, 456 to 446.
- **Micro-randomized effect of one more call** (registered secondary, run x task pooling): -0.012, -0.001 and
  -0.014 by third of the episode. Every interval includes zero.

### 5.4 Random escalation against usage (exploratory)

| π0.5 share | 0 (X-VLA alone) | 0.05 (X1) | 0.125 (R2) | 0.20 (X2) | 0.30 (R4) | 1 (π0.5 alone) |
| --- | --- | --- | --- | --- | --- | --- |
| Success within the limit | 408 | 424 | 442 | 419 | 416 | 451 |
| Success without the limit | 408 | 425 | 446 | 437 | 449 | 479 |

- R2 minus X-VLA alone: +0.068 [+0.040, +0.098], McNemar p = 1.7e-5, sign-flip p = 0.031.
- R2 minus π0.5 alone within the limit: -0.018, p = 0.40.
- Episodes lost to the limit carry about 16 to 17 calls each; successes carry 1 to 8.
- The runs differ in more than usage: X1 is uniform, R2, X2 and R4 use per-task rates taken from three different
  sources. The row is a description, not a dose-response curve.

**Reading.** A few calls spread thinly help, and concentrated calls run episodes out of time. The learned deciders
concentrate calls the most.

### 5.5 DAgger (exploratory, outside the registered plan)

| Decider | Success | Minus its round 1 | Minus X-VLA alone | π0.5 share | Time-limit endings |
| --- | --- | --- | --- | --- | --- |
| `cascader_hist`, round 1 | 379 | | -0.058, p 0.004 | 0.300 | 110 |
| `cascader_hist`, small round (320 points) | 404 | +0.050 [+0.020, +0.080], p 0.003 | -0.008, p 0.76 | 0.278 | 86 |
| `cascader_hist`, full round (640 points), seed 0 | 428 | +0.098 [+0.066, +0.132], p 8e-8, sign-flip 0.051 | +0.040 [+0.010, +0.070], p 0.013, sign-flip 0.063 | 0.202 | 57 |
| `cascader_hist`, full round, seed 1 | 428 | +0.098, p 4.8e-7, sign-flip 0.033 | +0.040 [+0.008, +0.074], p 0.029, sign-flip 0.12 | 0.270 | 59 |
| `router_hist`, full round | 404 | +0.024, p 0.25 | -0.008, p 0.76 | 0.219 | 78 |
| X2: random at the seed-0 decider's per-task rates | 419 | | | 0.2015 | |

- **The gain replicates across two training seeds:** 428 both times, with 28 against 28 discordant episodes
  between them, although their per-task escalation volumes differ a lot.
- **Random at the same per-task volume does about as well:** the decider minus X2 is +0.018 [-0.012, +0.048],
  McNemar p = 0.32, sign-flip p = 0.53. Over 8 tasks it is 348 against 347; the difference is task 8 alone.
- **Offline, ranking did not improve:** across 5 training seeds, with and without the DAgger points, there is no
  consistent change in benefit ranking for either decider.
- **Reading:** retraining mostly stopped round 1's heavy, time-costly escalation on some tasks (task 2:
  time-limit cuts fell from 25 to 3 or 4). It is a change in how much to call, not better targeting.
- **Limits:** several live comparisons with no multiplicity correction; the task-level sign-flip test against
  X-VLA alone is not significant for either seed.

Source: `docs/notes/dagger-round.md` (from branch `dagger-round`) and the results document.

### 5.6 Against the bar, and what failed

| Bar (`docs/CONCEPT.md` §4) | Outcome |
| --- | --- |
| Within 3 points of π0.5 alone (451 within the limit, so at least 436) | No learned decider in the registered round: 378 to 398. Exploratory: random at 12.5% usage reaches 442; the full-round DAgger `cascader_hist` reaches 428. |
| At most half of the decisions escalated | Pooled over tasks, yes: the learned deciders' π0.5 share was 0.30 or less where it is reported (5.2, 5.5). Single tasks went far higher (task 1 after DAgger: 0.91 of executed steps, `docs/notes/dagger-round.md`). |
| Beats random escalation at the same usage | No. `cascader_hist` lost to it in round 1 (K1) and tied it after DAgger (X2). |

The learned deciders failed at two things (`docs/results-2026-11-29.md`):

- **Selection.** Their inputs carry no usable signal of where a π0.5 call helps (no gain over random, registered;
  benefit AUROC about 0.5, exploratory), and which episodes fail is mostly a property of the scene (exploratory).
- **Budgeting.** Labels that price one call in isolation, with X-VLA continuing after it, never see that repeated
  calls in one episode use up its time. The deciders called too often and concentrated their calls, which a
  per-episode time limit punishes. Every live improvement came from calling less (exploratory).

Timing within the episode mattered little once the number of calls was fixed (K2 null, flat micro-randomized
estimate). That holds for the early-first rule at one usage level, not in general.

**Future work.**

- Learn the escalation policy at the episode level with the time cost included, for example by off-policy
  evaluation and learning on the randomized runs already collected (X1, R2, R4, X2; the escalation probability is
  known at every decision point). The baseline to beat is thin random calls: 442 of 500 at 12.5% usage.
- Scene memory: recognising scenes where X-VLA failed before. It only applies to scenes seen before.
- Miguel's headroom result (exploratory): at failing points X-VLA's own fresh continuations rarely rescue the
  episode, and almost every point X-VLA can rescue, π0.5 can rescue too. Resampling the small model has little
  headroom.
- A rerun of round 1's deciders without the cut and with the remaining time clamped at zero, to see whether more
  time alone rescues their choices. Not run.

### 5.7 Phase 0 on two machines (verified)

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
inside a comparison that passes only narrowly against the reference (p = 0.065). We report it as unexplained. Task 8 is
one of the two tasks (with task 3) whose rendering is not bit-repeatable on the Spark's GPU (V45), which may or may
not be related.

## 6. How to reproduce

The working branches are merged into `main`. Where branches touched the same files, each result's code is its cited
commit below, not `main`; the commits that the amendment log cites are tagged.

| Branch | Commit | Contents |
| --- | --- | --- |
| `harness-v1` | `52af6d1` | Harness v1.0, operations, spec with its amendment log, L4 Phase 0 reference files |
| `spark-port` | `a879a83` | aarch64 images, Spark step runner, Phase 0 reproduction and its results |
| `spark-eval` | `f018d64` | Evaluation driver, live deciders, π0.5 gate, scripted baselines, Spark branch runner |
| `train-fixes` | `bde8c4a` | Training code with weights, the λ fallback and episode-level intervals |
| `cascader-2x2` | `77516ae` | The 2 x 2 variants, training seeds and the benefit analysis |
| `dagger-round` | `60b55d1` | The exploratory DAgger driver and its notes |
| `review-nov29` | this commit | Results summary, notes, this README and the poster outline |

**Needs.** Unit tests need only Python 3.10 or later. Everything with a simulator or a model needs the container
images, an NVIDIA GPU, the model weights from the Hugging Face Hub, and an account that has accepted the terms of
the gated `google/paligemma-3b-pt-224` tokenizer (V9, V14). Results on the Spark are statistical, not bit for bit
(D5).

Unit tests (`docs/STATUS.md`):

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]' && .venv/bin/python -m pytest
```

Check the published Phase 0 comparison without a GPU (`References/spark-phase0/README.md`):

```bash
grep -v '^#' ops/spark/spark-phase0.sha256 | shasum -a 256 -c
```

Then join `References/spark-phase0/runs/base-runs.csv` with `References/l4-phase0/runs/base-runs.csv` on `run_id`
and take the exact binomial test on the discordant pairs.

Build the aarch64 images and run the host checks and tests (`ops/spark/README.md`):

```bash
containers/aarch64/build.sh <commit>
ops/spark/run.sh 010 015 020 030 040 050 090
```

Reproduce Phase 0 on the Spark:

```bash
REPRO_PHASE=pi05_parity ops/spark/run.sh 620
REPRO_PHASE=base ops/spark/run.sh 620
```

Train and run the pre-registered analysis, as the registered run did (image `vlar-sim:9b8d076`, CPU-only
containers with no network):

```bash
python -m vlar_train --variants 2x2 --records <records view without the pilot phase> --label-map <phase1a, phase1b and phase1f labels.json> --inclusion <final-tier-inclusion.json> --deciders router,cascader_nospread,cascader_chunkspread,cascader_full,router_hist,cascader_hist --seeds 5 --folds 0-9 --out <train>
```

```bash
python -m vlar_train.benefit --out <train> --report <benefit>
```

The all-task collectors for DAgger come from the same entry point:
`python -m vlar_train --variants 2x2 --collectors <train> --records ... --label-map ... --inclusion ... --out <collectors>`.

A dry run on synthetic points, with no data: `python -m vlar_train --synthetic --variants 2x2 --out <folder>`.

Evaluate (`ops/spark/README.md`):

```bash
ops/spark/run.sh 650                          # smoke test: servers, gate, a few episodes per method
EVAL_METHOD=xvla_only ops/spark/run.sh 640    # X-VLA alone, 500 episodes
```

Live round 1 (from `spark-eval` at `f511961`): `ops/spark/run.sh 010 020` once, then for each fold f in 0 to 9 and
each decider d in `router`, `router_hist`, `cascader_nospread`, `cascader_hist`, with `VLAR_SPARK_ROOT` and
`VLAR_SPARK_VLAR_TRAIN` set:

```bash
EVAL_METHOD=decider EVAL_TAG=${d}_f${f} EVAL_SHARDS=8 EVAL_ARGS="--decider-dir <train>/fold${f}/${d} --tasks ${f} --inits 0-49 --min-members 5" ops/spark/run.sh 680
```

A failed invocation was rerun with the identical command. The scripted baselines R1 to R4, X1 and X2 are planned
with `ops/spark/evaluate.py` and run through step 690 (`docs/amendment-followup-draft.md`, item 2); their exact
job lists and parameters are in the Spark package (`baselines/eval/`: `*-jobs.jsonl`, `loop-*/jobs.tsv`, `params/`). The DAgger rounds are driven
by `ops/spark/dagger_round.sh ROUND STAGE...` (`docs/notes/dagger-round.md`).

**Data availability.** The full records are not public: some files name cloud resources, and the tokenizer cache comes
from a gated model with its own license. The Spark package can be viewed by anyone signed in with a CU Boulder account;
the L4 data is available to graders through a course-restricted Drive folder. The L4 labels and the Spark runs are
separate datasets, collected on different platforms.

- **Spark package** (evaluation, baseline and DAgger records, analysis outputs, and the best-epoch checkpoints of the four
  2 x 2 deciders; one 2.24 GB tar with its SHA-256):
  <https://drive.google.com/drive/folders/1fzzbTHBQEa36ICS0pYx9J5sqbWPPMIOI>. Other checkpoints on request.
- **L4 Phase 1 data** (parts 1 and 2: labels, records and images, about 12 GB, with SHA256SUMS): in Miguel's folder.
  Available from Miguel on request (section 8). Snapshots and containers (parts 3 and 4) on request.
- **Model weights:** from the Hugging Face Hub at the pinned versions.
- **`base-runs.csv`:** the Spark package includes a copy of `References/l4-phase0/runs/base-runs.csv`, which comes from the
  L4 dataset and defines R1's scenes. SHA-256
  `7c152690711ea6463061cc88fb63faf0ea003a9e64f6f499abd67a66c026e5b9`. `References/spark-phase0/runs/base-runs.csv` is a
  different file with the same name.

The small per-episode result files for Phase 0 on both machines are in `References/`.

## 7. Limits

- One benchmark suite, in simulation, with 10 tasks. Held-out-task results rest on 10 folds, and the task-level
  sign-flip test, which treats tasks as the units, is significant for few of the comparisons above.
- The time limit drives the live results. It is a modelled quantity: 2.0 times X-VLA's 90th-percentile completion
  time, on latencies measured once on the L4, with a network model whose parameters are assumptions (spec §5). A
  different limit would move every "within the limit" number; the "without the limit" columns show how far.
- Labels measure one π0.5 call against X-VLA continuing alone, not against repeated calls. This turned out to be
  the central weakness (section 5.6).
- Labels come from the L4 and evaluation from the Spark. The two agree statistically on Phase 0 (V49), and that
  is the only bridge between them.
- The 2 x 2 feature list was chosen over several passes on one dataset and one label; the disclosure is in
  amendment 78 (drafted in `docs/amendment-2x2-draft.md`, item (4)).
- The follow-up amendment is a draft that Miguel had not reviewed when its runs were made, and DAgger, X1 and X2
  are exploratory. About 180 exploratory model fits were made on the unblinded labels (`docs/notes/`).
- The 15-point gap rule was relaxed after the measurement (D2).
- Spark results are statistical: about 3% of X-VLA episodes change outcome on a rerun (V45).

## 8. Not finalized at submission

| Item | State |
| --- | --- |
| Link to the L4 data folder | Available from Miguel on request |

## Documents

- [docs/results-2026-11-29.md](docs/results-2026-11-29.md): every result, its status, and the decisions made
  without Miguel's sign-off.
- [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md): every claim up to Nov 26 with its label and evidence.
- [docs/CONCEPT.md](docs/CONCEPT.md): the concept document as submitted on Oct 13 (it describes the earlier
  SmolVLA design).
- [docs/amendment-2x2-draft.md](docs/amendment-2x2-draft.md): the draft of the pre-registered analysis, logged as
  amendment 78. [docs/amendment-followup-draft.md](docs/amendment-followup-draft.md): the baselines R1 to R4.
- [docs/notes/](docs/notes/): the working notes cited above. Exploratory analyses of the 2 x 2
  (`2x2-second-opinion.md`, `2x2-learning-plan.md`, `2x2-learning-curve.md`, `dagger-alternatives-review.md`);
  design studies (`cascader-signal-study.md`, `cascader-intent-screen.md`); platform findings
  (`pi05-batch4-diagnosis.md`, `msaa-determinism-second-opinion.md`); `dryrun-writeup.md`; and `dagger-round.md`
  (from branch `dagger-round`).
- [docs/cascader-design.md](docs/cascader-design.md), [docs/label-split-review.md](docs/label-split-review.md):
  design reasoning.
- [poster/poster-final.pdf](poster/poster-final.pdf): the poster as printed (36 x 24 in). The other files in `poster/`
  are earlier versions.
- [docs/poster-outline.md](docs/poster-outline.md): the poster skeleton and the list of figures.
- `docs/SPEC.md`, `docs/STATUS.md`, `docs/PILOT-REPORT-2026-11-25.md` (from branch `harness-v1`): the design, its
  amendment log and the pilot.

## Conventions

- Every claim in the documents is labelled verified, stated in a source, assumed or unknown; every result is
  labelled registered or exploratory.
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
