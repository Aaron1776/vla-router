# Cascader design: options and decisions

Draft for Oscar, 2026-11-23. Planning only: no code exists for any of this. Nothing here is approved or agreed with Miguel.

Sources read: branch `origin/harness-v1` as fetched on 2026-11-23 (`docs/SPEC.md`, `docs/STATUS.md`, `docs/HARNESS.md`, `src/vlar_ops/datacard-v1.md`, `src/vlar_harness/{measure,episode,api,labels}.py`, `src/vlar_harness/servers/xvla_server.py`, `src/vlar_harness/configs/harness-v1.yaml`, `src/vlar_ops/configs/collection-v1.yaml`, `References/progress.jsonl`), and on `main` `docs/CONCEPT.md` and `docs/ASSUMPTIONS.md`. File and line references below are to those versions.

## How claims are labelled

- **[V]** verified: I ran something in this session and saw the result. The only things run were read-only: reading files, one count over `References/progress.jsonl`, and fetching arXiv abstract pages.
- **[S]** stated in a source: the file and line, or the paper, is named. "Read in code" means I read it and did not run it.
- **[A]** assumption: my reasoning or a placeholder number. Arithmetic carries the weakest label of its inputs.
- **[U]** unknown: must be measured.

## Summary: the five things that matter most

1. **The drafted headline (`cascader_full`) is likely unaffordable under the clock.** With the config's placeholder latencies it takes about 4 times the simulated time of X-VLA alone, and the time limit is at most 2 times X-VLA's 90th-percentile time [A, arithmetic in section 1.2]. The real latencies are unknown until Phase 0 step 2 [U]. I recommend making the headline a cascader that costs the same as the router (profile `cascader_nospread`) and treating sampled spread as an ablation that must pass a cost gate.
2. **X-VLA's sampler produces a free uncertainty signal that the harness discards.** Each of the 10 flow-matching iterations outputs a complete action prediction (`xvla_server.py:269-279`, read in code [S]). The path from the first prediction to the last costs no extra model time. It is not returned or recorded today. Recording it needs a server change before the freeze.
3. **Live `observe()` returns only summaries.** Offline, the dataset keeps raw samples, so I can invent new signals later; live, a cascader gets 10 proposal actions, 5 free-signal numbers and 4 + 3 spread and drift numbers (`api.py:66-106` [S]). Any new signal I derive after the freeze could be trained but not run. Asking Miguel to expose the raw material in `observe()` fixes this at zero simulated cost.
4. **Base rollouts give a free label on every decision point.** A base rollout is seed 1 of "continue" at each of its points (`SPEC.md:124` [S]), about 15,700 points in 500 episodes [V, count over the reference run, which should be close to the base rollouts]. So the main stop-rule check (does any cascader signal predict X-VLA failure?) can run the day base rollouts land, before any branch exists.
5. **The router versus cascader gap will probably be inside the noise on success rate.** With 500 paired episodes and 10% discordant pairs, the 95% interval on the difference is about plus or minus 2.8 points [A]. Plan the write-up around cost (π0.5 usage, simulated time) and the offline signal analysis, not around a success-rate win.

Sections 4 and 8 hold what needs action today.

## 1. What the cascader should decide from

### 1.1 What a cascader can know that a router cannot

The router sees the scene (two pooled 1,024-value feature vectors), the robot state, remaining budget, remaining time and steps elapsed (`SPEC.md:87-89` [S]). A cascader's extra information is of three kinds, and it helps to keep them apart:

- **What X-VLA plans to do** (the proposal). Free: the chunk already exists.
- **How X-VLA's last plan went** (execution history: did the arm reach its targets, did the gripper hold something). Free: it is in the simulator's proprioception.
- **How sure X-VLA is** (disagreement between samples, disagreement between the old plan and a fresh one, behaviour of the sampler). Costs model calls, except for the sampler-path signals in 1.4.

A point in favour of the cascader on held-out tasks [A]: its signals are a few task-agnostic scalars, while the router's main input is 2,048 feature values that also encode which task it is. With 8 training tasks, low-dimensional signals may transfer to the ninth better than features do. This is a hypothesis to test, not a result.

A point against, from the literature [S]: SAFE (Gu et al., arXiv:2506.09937) reports a failure detector learned from a VLA's internal features, evaluated on unseen tasks. That is the router's recipe. Diff-DAgger (Lee et al., arXiv:2410.14868) states that sample disagreement is mistaken for uncertainty at multimodal decision points (for example, which object first), and uses the training objective as the uncertainty instead. So spread may be a weak signal and features a strong one. I read abstracts only; I did not check either paper's experiments.

### 1.2 What each profile costs in simulated time

Clock rules (`SPEC.md:65-73`, `harness-v1.yaml:155-160` [S]): a step costs 0.05 s; `/act` costs its latency; decision overhead is charged at every decision point while budget remains. Latencies in the config are placeholders, two of them explicit upper bounds (`harness-v1.yaml:126-129` [S]): `/act` a = 0.42 s, `/features` f = 0.42 s (upper bound), `/sample` K=5 s = 2.10 s (upper bound).

Cost of one 30-step X-VLA chunk with no escalation:

| Profile | Formula | Placeholders [A] | Ratio to `none` | Illustration: f = 0.15, s = 0.84 [A] | Ratio |
| --- | --- | --- | --- | --- | --- |
| `none` | 1.5 + a | 1.92 s | 1.00 | 1.92 s | 1.00 |
| `router`, `cascader_nospread` | 1.5 + a + 2f | 2.76 s | 1.44 | 2.22 s | 1.16 |
| `cascader_chunkspread` | 1.5 + s + 2f | 4.44 s | 2.31 | 2.64 s | 1.38 |
| `cascader_full` | 1.5 + 3s | 7.80 s | 4.06 | 4.02 s | 2.09 |

The illustration column is my guess at plausible real values (an encoder-only pass at about a third of `/act`, a batch of 5 at twice a batch of 1). It is not a measurement.

Why this matters: the time limit per task is X-VLA's 90th-percentile successful time under `none`, times a margin m from {1.25, 1.5, 1.75, 2.0} (`SPEC.md:83` [S]). An episode of that 90th-percentile length with zero escalations fits only if the profile's ratio is at most m. For `cascader_full` that requires s <= 0.64 m - 0.5: 0.30 s at m = 1.25, 0.46 s at m = 1.5, 0.78 s at m = 2.0 [A, from a = 0.42]. A batch of 5 samples is unlikely to be faster than about one `/act` (0.42 s) [A], so at m <= 1.5 the drafted headline cannot finish X-VLA's longer successful episodes even if it never escalates, and every escalation adds about 0.4 s more [A, from `SPEC.md:83` "about 1.6 times"]. Labels are scored under each decider's own profile (`SPEC.md:126` [S]), so the same cost also lowers every `cascader_full` training label.

Unknown [U]: the real a, f, s and m. Cheapest check: the Phase 0 step 2 latency output and the step 6 margin. Decision gate in section 3.

### 1.3 The draft's inputs, evaluated

| Input | Why it could predict X-VLA failure | Weakness | Simulated cost | Recorded? |
| --- | --- | --- | --- | --- |
| **Proposal** (next 10 actions, chunk position, previous segment by π0.5) | The plan shows intent: a stalled or tiny motion, a gripper close far from anything, a reach away from the scene. | 70 raw numbers in absolute coordinates are task and scene specific; a small network will not learn geometry from about 3,000 labels. Better as engineered features (1.4, item C). Only 10 of the up to 30 queued actions are given. | 0 | Yes: `points.proposal` (datacard line 154). Live: `Proposal.actions` (`api.py:66-69`). The full chunk is recoverable offline from `chunk_samples_raw[0]`, not live. |
| **Tracking error** (measured pose versus target over the previous 10 steps) | The arm cannot reach where X-VLA sends it: contact, obstruction, a joint limit. | Targets are absolute poses, so a fast free-space move also shows a large error (controller lag). Needs normalising by commanded step size [A]. Undefined after a π0.5 segment. | 0 | Yes: raw `prev_*` columns and `track_*` (datacard 171-179). |
| **Gripper mismatch** (commanded closed and fully shut; commanded closed and partly open) | Fully shut on a close command means nothing is in the hand: missed grasp or dropped object. This is the most physically direct failure signal in the draft. | Only the previous 10 steps; a drop 40 steps ago is forgotten unless the decider keeps its own history. Thresholds uncalibrated (`harness-v1.yaml:133-136`). | 0 | Raw yes (`prev_gripper_qpos`, `prev_actions`); fractions computed offline or in `observe()` (amendment 35). |
| **Chunk-time spread** (K=5 samples of the executed request) | A flow policy's samples disagree more when the state is unfamiliar. | May instead mark harmless multimodality (Diff-DAgger's point). X-VLA's spread has never been measured by us [U]: V11 in `ASSUMPTIONS.md` covers SmolVLA and π0.5 only. Reused at +10 and +20 steps it describes an open-loop plan made earlier. K=5 gives a noisy standard deviation. | s - a per chunk point | Yes: raw `chunk_samples_raw` and four summaries (datacard 158-163). |
| **Fresh spread** (K=5 from the measured pose at mid points) | Same as above, for the current state. | Same, plus cost. | s per mid point (two of every three points) | Yes: `probe_raw`, summaries (datacard 159, 164-167). |
| **Drift** (queued actions versus the mean of fresh samples) | If X-VLA, asked again from where the arm really is, would do something else, the queued plan is stale. Close to the temporal action consistency idea in Agia et al. (arXiv:2410.04640) [S, abstract]. | Chunk-time requests send the "quirk" pose and probes send the measured pose (`SPEC.md:39` [S]), so some drift exists even when nothing is wrong [A]. Needs only one fresh sample, not five. | s per mid point as drafted | Yes: `drift_*` (datacard 168-170). |

My read: the two free signals and drift are the draft's best ideas. Sampled spread is the most expensive input and the one with the weakest prior.

### 1.4 Alternatives

**A. Sampler-path signals (free, not recorded: needs a harness change).** X-VLA's sampler runs 10 iterations; iteration i takes a mix of the initial noise and the previous prediction and outputs a full predicted action chunk (`xvla_server.py:269-279` [S, read in code]). Only the last is returned. Three signals fall out of the intermediate predictions:

- *Distance from first to final prediction.* The first iteration sees pure noise, so a well-trained model's best output there is close to the average action for this observation [A: standard for a model trained with a squared-error objective; I have not checked X-VLA's training loss]. The final sample minus that average, squared, is on average the total variance of the action distribution. So one sample gives a noisy estimate of the same quantity K-sample spread estimates, at zero extra cost.
- *Late-iteration change* (prediction 10 versus 9 or 8): whether the sampler had settled.
- *Path length* across iterations.

Cost: 0 s. Recorded: no. Check that it is worth having: on pilot data, correlate first-to-final distance with the recorded K=5 spread; if the rank correlation is below about 0.3 it is not a spread proxy [A threshold].

**B. Spread after j iterations (offline cost ablation, needs A's recording for all K samples).** Running the K-1 extra samples for only j of 10 iterations is a deployable procedure whose denoising cost is about j/10 of the full extra cost [A]. With intermediates stored for every sample, spread at j = 2, 3, 5 can be computed offline. Note j = 1 is expected to show almost no spread, for the reason given in A. Live use would need a new clock profile; I suggest offline only.

**C. Plan-geometry and history features (free, recorded).** From the full chunk and the `steps` table: path length and net displacement of the plan; number of gripper flips in the plan; whether the plan is nearly stationary (hovering); end-effector progress over the last 30 to 60 steps (stall); count of open/close cycles so far; time since the gripper last held something. Also the jump at a chunk boundary: `first_target_dist_m` is already logged in every `xvla_act` event (`episode.py:363-365` [S]), and the distance from the previous chunk's last target to the new chunk's first target is computable from stored data. Reason to expect signal: stalls, regrasps and plan jumps are how long-horizon failures look [A]. Live, these need the decider to keep its own per-episode memory and need the raw previous segment and full queue from `observe()` (section 4, item 2).

**D. Fewer samples (offline, recorded).** Spread from 2 or 3 of the 5 recorded samples. Costing it needs `/sample` latency at K = 2 and 3, which Phase 0 step 2 does not measure (`SPEC.md:161` measures K = 5 only [S]).

**E. Single-sample drift (offline, recorded).** Drift against one fresh sample (`probe_raw[0]`) instead of the mean of five. Deployed cost would be about one `/act` at a mid point in place of the `/features` call. No profile charges that today (`harness-v1.yaml:150-152` lists only three terms [S]), so live use needs a new profile; offline analysis is free.

**F. Pay for a probe only when the free signals are ambiguous (a cascade inside the cascader).** This is the cost-aware design the instructor's feedback points at, and it is what Dekoninck et al. (arXiv:2410.10347) formalise for language models [S, abstract]. The harness charges overhead by profile at every offered point (`episode.py:252-259`, `clock` profiles [S]), so a per-point choice needs engine, event-log and clock changes in code that is hard to get right. I would not ask for it this late. It can be evaluated offline as an estimate.

**Considered and dropped:** a self-consistency loss (re-noise the final action, ask the model to predict it again), as in Diff-DAgger. It needs a new endpoint and extra passes, and A gives a related quantity for free.

### 1.5 Recommended input set

| Tier | Inputs | Profile it runs under |
| --- | --- | --- |
| Headline | Common inputs; engineered plan-geometry and history features (C); tracking error normalised; gripper mismatch with memory; boundary jump; sampler-path signals (A) if Miguel records them | `cascader_nospread` (same overhead as the router) |
| Ablation, live only if the cost gate passes | Headline plus chunk-time spread | `cascader_chunkspread` |
| Offline only | Fresh spread, drift (five-sample and single-sample), spread at fewer samples or iterations | none live |

## 2. Model and training

### 2.1 Targets and decision rule

The draft: four outputs (success probability after continue, one call, three calls, maximum escalation), escalate when p_one - p_continue > λ (`SPEC.md:132` [S]).

Concerns:

- **Label noise.** Each label is successes out of 3 seeds (`labels.py:110-114` [S]). A difference of two such labels has a standard deviation of about 0.4 when the true probabilities are near 0.5 [A, sqrt(2 x 0.25 / 3)]. Seeds are not paired across branches, so nothing cancels.
- **One call may rarely matter.** Branch 2 is 10 steps of π0.5, then X-VLA to the end. If X-VLA is failing for a reason that persists, 10 steps will not fix it; the real contrast is "max" versus "continue" [A]. If so, a rule built on p_one - p_continue is thresholding noise. Unknown [U]; cheapest check is the pilot's branch labels: mean of (b2 - b1) and (b4 - b1) over points from failed base episodes.
- **Handoffs can hurt.** After π0.5, X-VLA restarts from the measured pose. If that disrupts it, b2 < b1 at points where X-VLA was fine [U]. Same check, on points from successful base episodes.

Options for the rule, all trainable from the same labels:

1. Draft rule: p_one - p_continue > λ.
2. Risk and rescue: escalate when p_max - p_continue > λ. Uses the highest-contrast labels. Applied repeatedly it keeps escalating while the state stays risky, which is what the DAgger round then corrects for.
3. Choose the contrast (one, three or max) on the validation task with the same offline estimator as λ.

Recommendation: keep the four heads exactly as drafted, so both deciders share targets; propose option 3 to Miguel as a change that applies to both deciders. Whatever the rule, it must be the same family for router and cascader or the comparison is of rules, not of inputs.

### 2.2 Architecture

Expected data: roughly 3,000 to 4,500 labelled points if 10 to 15% of about 30,000 points are branched (`SPEC.md:172` [S, an estimate there]), so 2,400 to 3,600 in a fold's 8 training tasks, from at most 400 base episodes with very uneven failure counts per task: 14, 14, 6, 4, 16, 8, 15, 10, 7, 1 failures at 520 steps in the reference run [V, counted from `References/progress.jsonl`]. Task 9 has one failure, so as a test task it says almost nothing about failure detection.

Two models, both cheap:

- **Signals-only model.** Gradient-boosted trees or logistic regression on 30 to 60 engineered scalars plus budget, time and steps. No encoder features. Trains in seconds, hard to overfit, and its feature importances are the per-signal story for the report. It is also the fallback if the network overfits.
- **Same-family network** (for comparability with the router, `SPEC.md:132` "sharing one architecture family and differing only in input width" [S]). Whatever Miguel's router is, plus the signal scalars joined after the features have been squeezed to a small width (32 to 64), so that 2,048 feature values do not drown 40 signals. If Miguel's router has no such bottleneck, ask for one in the shared family; it helps both.

Which is the headline is decision 3 in section 8. I lean to the same-family network as headline and the signals-only model as a reported diagnostic, because "identical except for inputs" is the cleanest claim.

### 2.3 Loss and few-label measures

- **Loss:** per head, binomial log-likelihood with the label's seed count as weight (equivalent to one cross-entropy term per seed). Mask heads whose branch was not run (branch 3 may be dropped, `SPEC.md:174`).
- **Free extra labels:** every base decision point has a one-seed "continue" outcome (summary item 4). Add them to the p_continue head at weight 1 seed. About 12,500 extra training points per fold [A, 8/10 of 15,700]. Offer the same to the router.
- **Sampling for branches:** points from successful base episodes mostly have b1 near 1, so their contrasts carry little information [A]. Propose oversampling points from failed base and exploration episodes (for example half the branch budget), recording each point's inclusion probability so training and evaluation can reweight. The sampling plan is in `collection-v1.yaml:29-31`, which is not part of the frozen harness [S, its line 2].
- **Regularisation:** small width, weight decay, dropout on the feature path, early stopping on the validation task as specified, and an average over 5 random initialisations (seconds each).
- **Normalisation that transfers:** scale each signal by training-task statistics only. For the test task, optionally normalise a signal by its own values earlier in the same episode. Never fit anything (scalers, PCA) on the test task's points, including its unlabelled ones.
- **Calibration:** Platt or isotonic on the validation task, since the rule thresholds a probability difference.

### 2.4 Choosing the threshold

The spec chooses λ offline on one validation task: lowest escalation rate achieving 95% of the maximum estimated gain (`SPEC.md:134` [S]). Two issues to raise with Miguel, since any fix must apply to both deciders:

- One validation task is a noisy basis; its neighbour as test task may behave differently. An inner leave-one-task-out over the 9 non-test tasks is more stable and costs only CPU minutes for models this small [A].
- The instructor asked for a cost objective first. Stating the rule as "escalate when the predicted gain exceeds λ, where λ is the price of one π0.5 call in success probability" makes λ the cost knob, and sweeping it gives the success-versus-usage curve directly. The spec's optional two extra λ values (`SPEC.md:152`) then become the main figure, not an extra.

## 3. Which variants to run

Offline, every variant costs CPU minutes on the same dataset, so run them all. The scarce resources are live GPU episodes (500 per variant per stage) and calendar days.

| Priority | Variant | Live evaluation? | Why |
| --- | --- | --- | --- |
| 1 | Cheap cascader (section 1.5 headline), `cascader_nospread` profile | Yes, after DAgger; before DAgger if the reserve allows | Equal overhead to the router: the cleanest answer to "does seeing the plan help?" |
| 2 | Plus chunk-time spread, `cascader_chunkspread` | Only if the cost gate passes | Tests whether sampled confidence is worth its price |
| 3 | `cascader_full` (the draft's headline) | No, unless the gate passes with room to spare | Likely to lose on the clock alone (1.2); report its offline signal quality against its cost |
| 4 | Offline-only studies: K = 2, 3; single-sample drift; spread at j iterations; adaptive probing estimate | No | Cost-accuracy curve for the report |

**Cost gate** (apply when Phase 0 step 2 and step 6 numbers exist): run a spread variant live only if its no-escalation chunk-cycle ratio from 1.2, computed with measured latencies, is at most 0.9 m [A threshold, leaving 10% of the limit for escalations].

Consequence for DAgger: the spec has the "headline cascader" drive the odd initial states under `cascader_full` (`SPEC.md:140` [S]). If the headline changes, that profile changes too. This is a collection setting, to agree with Miguel.

**Cut order if time runs short:** (1) `cascader_full` live; (2) pre-DAgger live evaluations; (3) `cascader_chunkspread` live; (4) extra λ points; (5) the DAgger round itself, reporting pre-DAgger deciders as final. Never cut: the offline signal analysis and the equal-cost cascader versus router comparison.

## 4. Data requirements to settle with Miguel before the freeze

Ordered by urgency. Items 1 and 2 change harness code, so they must land before the freeze; if the π0.5 batch-invariance fix forces an image rebuild anyway, they can ride along with it [A].

| # | Request | Why | Simulated cost | Other cost |
| --- | --- | --- | --- | --- |
| 1 | **Return and record X-VLA's per-iteration predictions** from `/act` and `/sample` (`xvla_server.py` `denoise`), in new `points` columns | Free uncertainty signals (1.4 A, B). Cannot be recovered later. | 0 | 24 kB per sample (10 x 30 x 20 float32) [A]. All K samples at about 47,000 points: about 5.6 GB. Cheaper forms: only iterations 1 and 9 for all samples, about 1.1 GB; or all 10 for the executed chunk only, about 0.4 GB [A]. Server code change, so the batch-invariance and reference-equality tests re-run. Returning extra tensors should not change computed actions [A]; the tests confirm it. |
| 2 | **Expose raw material in live `observe()`** for cascader profiles: the full remaining queue (not only 10 actions), the raw executed chunk, the previous segment's per-step records, `first_target_dist_m`, the K raw samples where the profile draws them, and item 1's predictions | Today `DeciderInputs` carries summaries only (`api.py:66-106`, `episode.py:497-507` [S]). Without this, a signal designed after the freeze can be trained offline but cannot run in DAgger or evaluation. | 0 | A few fields in `api.py` and `episode.observe`; one test that the live values equal the recorded ones. No change to what the robot does. |
| 3 | **Extra latency measurements in Phase 0 step 2:** `/sample` at K = 2 and 3; the server's own encode and denoise timing split for `/act` and `/sample` (the responses already carry `timing_s`, `xvla_server.py:330, 355, 370` [S]) | Prices the offline-only variants (1.4 B, D, E) | 0 | Minutes of GPU while the VM is up. No code change if recorded as notes, since no live profile uses them. |
| 4 | **Keep `probes: all` for the base rollouts** (`harness-v1.yaml:207-211`) | Base points carry the free "continue" label; probes at every one of them make the offline spread and drift analysis possible on about 15,700 points instead of the branched few | 0 (scripted runs are scored offline) | GPU time in Phase 0 step 5. It is the current default; the request is not to switch to `sampled` there. |
| 5 | **Branch sampling plan:** oversample failed-episode points and record inclusion probabilities (2.3) | More informative labels for both deciders | 0 | Planner change in `vlar_ops`, outside the frozen harness. Needed before Phase 1, not before the freeze. |
| 6 | **Agree the DAgger cascader profile** (section 3) | Collection runs under it | 0 | A collection setting. Needed before Phase 3. |

Checked and not needed: per-step end-effector and gripper history (in the `steps` table, datacard 105-115); raw samples (stored); the executed chunk (sample 0 of `chunk_samples_raw`, `episode.py:420` [S]). A different K is not requested: K = 5 is tied to the server geometry (`harness-v1.yaml:116-117`), and smaller K can be subsampled offline.

Not requested, on purpose: adaptive probing in the engine (1.4 F) and new live clock profiles. Both touch the clock and event log close to the freeze.

## 5. How success is judged

### 5.1 Offline metrics (no GPU)

- **M1, each signal alone.** AUROC and average precision for "continue fails" at the decision-point level, on held-out tasks. Two controls are essential: (a) *time confound*: successes end at a median of 246 steps and 90% by 384 [V, reference run], so any point past about step 390 is in a failing episode and steps elapsed alone will score well; report M1 within step bins, or only for points before the task's 90th-percentile success step; (b) *clustering*: up to 52 points share one episode outcome, so intervals come from resampling whole episodes.
- **M2, added value over the router's inputs.** Held-out log-loss and AUROC of p_continue for a model with router inputs versus the same model plus cascader inputs, paired by fold. This is the router versus cascader question in its cheapest form.
- **M3, decision quality at matched usage.** Rank points by each decider's score; at each escalation rate, the mean labelled gain (b2 - b1, and b4 - b1) over the points it would escalate. Compare cascader, router, random, and an oracle that ranks by the labels themselves.

### 5.2 Live metrics

As `SPEC.md:146-154`: success, π0.5 step share, requests and failures, simulated time, end reasons, paired differences on identical scenes and seeds. Add the share of failures that are time-limit cuts per decider, since that is where a costly cascader loses.

### 5.3 Baselines

From the spec: X-VLA alone, π0.5 alone, fixed schedule, random at matched usage, the router. I would add two that need no new GPU work: a **single-signal rule** (escalate when the best single signal crosses a threshold; the "hand-written cascade" cell of the concept document's 2 x 2, `CONCEPT.md` line 13) and the **label oracle** as an upper bound in M3.

### 5.4 What counts as success

- Strong: at equal overhead, the cascader beats the router in paired evaluation on success at equal or lower π0.5 usage, interval excluding zero.
- Realistic [A]: success within noise of the router (plus or minus about 2.8 points) with measurably lower π0.5 usage or better M2 and M3; or a clear negative with the cost-accuracy analysis explaining why.
- The concept document's own bar still applies to the best decider: within 3 points of π0.5 alone, escalating at most half the decisions, beating random at the same rate (`CONCEPT.md` line 63 [S]).

### 5.5 Stop rules

1. **Signal stop** (run when base rollouts land): if no cascader-only signal reaches AUROC 0.65 within the time-matched bins on held-out tasks (the concept document's number, `CONCEPT.md` line 68), and M2 shows no improvement over router inputs whose episode-resampled interval excludes zero, stop building learned cascader variants beyond the equal-cost one and report the negative.
2. **Cost stop:** the gate in section 3.
3. **Label stop** (run on pilot branches): if mean (b4 - b1) on failed-episode points is not clearly above zero, escalation as designed cannot help either decider. That is a project-level problem to bring to Miguel and the instructor at once.

## 6. Day-by-day schedule

Assumes the deadline is 7 to 10 days from Monday 2026-11-23 [A]; US Thanksgiving is Thursday 2026-11-26. Real data arrives at three gates outside my control: G1 base rollouts (Phase 0 step 5), G2 pilot branches, G3 Phase 1 labels. Everything marked "now" needs no real data.

| Day | Cascader work | Depends on |
| --- | --- | --- |
| D0 Mon 11-23 | Decide section 8 items 1 to 3. Talk to Miguel about section 4 items 1 to 4 today. Agree the decider package location and the shared training protocol (folds, loss, rule family, λ procedure). | Nothing |
| D1 Tue 11-24 | Now: signal library as pure functions over the datacard's columns (geometry, history, normalised tracking, gripper memory, boundary jump, sampler-path, K-subsampled spread, single-sample drift), with unit tests on hand-made arrays. A synthetic dataset generator that writes the datacard's `points`, `steps`, `events`, `runs` schema. | Possibly installing Parquet tooling locally (ask first) |
| D2 Wed 11-25 | Now: evaluation code for M1 to M3 with episode-level resampling and time bins; fold logic; binomial loss with masks; rule and λ selection; the signals-only model end to end on synthetic data. | D1 |
| D3 Thu 11-26 | Now: live wrapper that maps `DeciderInputs` to a choice with per-episode memory, tested against a mock client; inference-time check (under 5 ms, `SPEC.md:73`). Light day. | Section 4 item 2 settled |
| D4 Fri 11-27 | **G1.** Run M1 and M2 on base rollouts using the free "continue" labels. Apply stop rule 1. Apply the cost gate with measured latencies. Write one page of findings for Miguel. | G1; Phase 0 steps 2 and 6 |
| D5 Sat 11-28 | **G2.** Check label contrasts on pilot branches (stop rule 3, handoff harm). Fix the rule family with Miguel. Same-family network on pilot data. | G2 |
| D6 Sun 11-29 | **G3.** Train all folds, all offline variants. M3. Freeze the cascader config for DAgger. | G3 |
| D7 Mon 11-30 | DAgger rollouts and branches run (shared, GPU). Meanwhile: offline cost-accuracy studies (priority 4), figures. | Miguel's pipeline |
| D8 Tue 12-01 | Retrain with DAgger labels; hand checkpoints over for the single shared evaluation run. | DAgger labels |
| D9 Wed 12-02 | Paired analysis, report text and figures. | Evaluation results |

If G1 slips past D5, drop DAgger (cut 5) and evaluate the first-round deciders. If only 7 days exist, D7 to D9 compress into two days and cuts 1 to 4 apply.

What I can do today without waiting for anything: D0's conversation, and D1 to D3 against synthetic data. If you want pilot-like data from the harness's fake models on the Mac, that needs the simulator environment installed locally, which I would ask about first.

## 7. Risks and open questions

| # | Risk or question | Label | Cheapest check |
| --- | --- | --- | --- |
| 1 | Sampled-spread variants are too slow for the time limit | [A] strong prior | Phase 0 step 2 latencies and step 6 margin into the table in 1.2 |
| 2 | X-VLA's samples barely differ, or differ for benign reasons | [U] | Distribution of `chunk_spread_*` in the first base episodes; M1 |
| 3 | One π0.5 call rarely changes the outcome; the b2 - b1 target is noise | [U] | Pilot: mean b2 - b1 and b4 - b1 on failed-episode points |
| 4 | Returning to X-VLA after π0.5 hurts | [U] | Pilot: b2 - b1 on successful-episode points |
| 5 | Signals look predictive only because late points are failing points | [A] | Time-binned M1 (5.1) |
| 6 | The network memorises the 8 training tasks through the features | [A] | Signals-only versus with-features, on the validation task |
| 7 | The freeze happens before items 1 and 2 of section 4 land | Schedule | Ask Miguel today; item 2 alone is worth having |
| 8 | Sampler-path signals are uninformative because X-VLA's first-iteration output is not near the average action | [U] | Correlation with K=5 spread on pilot data |
| 9 | The quirk pose creates drift unrelated to failure | [A] | Compare drift at the first mid point of chunks in successful versus failed episodes; inspect its floor |
| 10 | The π0.5 batch-invariance failure delays every gate | [S] task brief; cause [U] | Miguel's debugging; not cascader work, but it moves G1 |
| 11 | Too few failures per test task for stable per-task numbers (task 9 has one) | [V] counts | Report pooled across folds with episode resampling; per task only descriptively |
| 12 | Router and cascader differ by less than the evaluation can resolve | [A] | Accept; lead with cost and offline results |
| 13 | Gripper thresholds are miscalibrated, corrupting the best free signal | [U] | Histogram of finger width on close commands in base rollouts: expect two clear modes |
| 14 | Porting to the DGX Spark | Not needed for the cascader: training is CPU-only and the final evaluation must run on one machine | None |
| 15 | Is the deadline 7 or 10 days out? | [U] | You know this; it decides whether DAgger survives |

## References

All eight IDs were opened on arxiv.org on 2026-11-23 and exist under these titles [V]. I read abstracts only.

- Zheng et al. X-VLA: Soft-Prompted Transformer as Scalable Cross-Embodiment Vision-Language-Action Model. arXiv:2510.10274.
- Gu et al. SAFE: Multitask Failure Detection for Vision-Language-Action Models. arXiv:2506.09937.
- Agia et al. Unpacking Failure Modes of Generative Policies: Runtime Monitoring of Consistency and Progress. arXiv:2410.04640.
- Xu et al. Can We Detect Failures Without Failure Data? Uncertainty-Aware Runtime Failure Detection for Imitation Learning Policies. arXiv:2503.08558.
- Lee et al. Diff-DAgger: Uncertainty Estimation with Diffusion Policy for Robotic Manipulation. arXiv:2410.14868.
- Liu et al. Bidirectional Decoding: Improving Action Chunking via Guided Test-Time Sampling. arXiv:2408.17355.
- Dekoninck et al. A Unified Approach to Routing and Cascading for LLMs. arXiv:2410.10347.
- Chen et al. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. arXiv:2305.05176.

## 8. Decisions you need to make

1. **Headline variant.** Equal-cost cascader under `cascader_nospread` (my recommendation), or keep the draft's `cascader_full` pending measured latencies?
2. **What to ask Miguel for before the freeze.** Section 4 items 1 to 4. Minimum I would not give up: item 2 (raw material in `observe()`). Item 1 in its 1.1 GB form if storage is a concern.
3. **Headline model.** Same-family network with signals joined late (recommended), or the signals-only model?
4. **Decision rule and threshold, jointly with Miguel.** Keep p_one - p_continue, or let validation choose the contrast (recommended)? One validation task, or inner leave-one-task-out (recommended)?
5. **Branch sampling.** Propose oversampling failed-episode points with recorded inclusion probabilities, or keep uniform sampling?
6. **DAgger.** Which cascader profile drives the odd initial states, and is DAgger the first thing to drop if G1 slips past D5?
7. **Stop-rule numbers.** Accept AUROC 0.65 within time bins plus the M2 test, and the 0.9 m cost gate, or set different thresholds?
8. **Local tooling.** May I install Parquet and modelling libraries on the Mac for D1 to D3, and do you want fake-model pilot data from the harness's simulator environment (a larger install)?
