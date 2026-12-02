# Cascader input signals: offline study on the Spark's 500 X-VLA base rollouts (2026-11-25)

> Copied from the working notes on 2026-12-01 for the submission. Machine paths are written as `$SPARK_WORK/...` (the Spark's working folder); nothing else was changed.

Labels: [run] verified by running it; [src] stated in a named source; [code] read in code; [assume] my choice or
assumption; [unknown].

**Caveat.** These are Spark-platform records (the Phase 0 reproduction, 4x MSAA). I used them only to choose the
design. Training will use Miguel's L4 labels. CPU only, no GPU, no new episodes, no installs, no records modified.

## Verdict
Over the router's inputs, the cheap signals raise held-out step-stratified AUROC from 0.628 to 0.701 (+0.072
[+0.037, +0.107]). Within task and step the gain is +0.057 [+0.029, +0.089], and a small tree model confirms it
(+0.047 [+0.011, +0.081]). Almost all of the gain comes from motion history over the last 30 to 60 steps (a stall
predicts failure) and from the free signals in `observe()`, tracking error above all.

The proposal's engineered summaries, the chunk jump and both K=5 spreads add nothing measurable once those are
present. The headline cascader should get motion history, the free signals with normalised tracking error, and
optionally gripper history, and no spread.

## Data and setup
- **Records [run]:** 500 base episodes, 97 failing (403 succeed). 15,671 decision points, 5,044 of them in failing
  episodes. 14,278 points fall before step 387, 3,783 of them failing. The budget is constant at 260 in every point,
  so it carries no information here.
- **Label [assume, as briefed]:** the episode ends in failure (runs `success` false; 520-step limit).
  - Sensitivity [run]: I also scored the label under `cascader_nospread` with the frozen time limits (harness
    `clock.score`) and dropped the 367 points already past the limit. The failing-episode count stays at 97, and the
    key result is unchanged (below).
- **`time_remaining_s` [run, code]:** I computed it with the harness's own `Clock`, using charges from the frozen
  calibration (`References/l4-phase0/calibration/calibration.redacted.yaml` on `harness-v1`: act 0.702 s,
  features 0.141 s, sample-K 1.549 s, the per-task limits), under the router profile. The router and
  `cascader_nospread` pay the same overhead (config `profiles`), so the value is the same for both.
- **Gripper thresholds [src]:** shut 0.003 m, open 0.0715 m (the same frozen calibration). Fractions come from
  `measure.gripper_fractions`.
- **Checks [run]:**
  - `robot_state[3:9]` is the first two columns of the rotation matrix, column by column (maximum difference
    0.0 against `prev_ee_ori_mat`).
  - In base rollouts `prev_actions` equals the previous point's `proposal` exactly. So every history feature below
    is built only from things a live decider sees at each point: robot state, proposal, free signals and steps.
- **AUROC:** "higher means failure"; below 0.5 means lower values go with failure.
  - Views: all points; step < 387; step-stratified (pairs only at the same step); task-and-step-stratified.
  - Intervals are 95% percentiles of a 1,000-resample episode-level bootstrap. The AUROC routine matches a
    brute-force pair count exactly [run].
- **Models [run]:**
  - Leave-one-task-out: test task i, validation task i+1, train on the other 8, split by whole task.
  - L2 logistic regression. Inputs: PCA of each pooled feature vector (fitted on the training tasks), with k
    chosen from {16, 64} and the penalty from {0.1, 0.01, 0.001} on validation log-loss.
  - Inputs are winsorised at the training 0.5/99.5 percentiles, then standardised.
  - Second model: a numpy histogram gradient-boosted tree (depth 3, learning rate 0.05, early stopping on the
    validation task, PCA-16).
  - Router inputs: PCA features, `robot_state`, steps, `time_remaining_s`, point kind.
  - Comparisons use the pooled out-of-fold predictions and are paired by episode in the bootstrap.
  - The bootstrap resamples test episodes only, not model fitting [assume: so it understates model variance].
- **Code and outputs:** `$SPARK_WORK/vlar-data/cascader-signals/` on the Spark: `extract.py`, `analyze.py`,
  `points_features.npz`, `oof_predictions.npz`, `results_main.json` (every number below, and more).

## Key result: added value over the router's inputs [run]
Held-out AUROC [95% CI]; the last column is mean log-loss (lower is better).

| model | all points | step < 387 | step-stratified | task and step | log-loss |
|---|---|---|---|---|---|
| steps elapsed alone | 0.730 | 0.649 | 0.500 | 0.500 | |
| R: router inputs, logistic | 0.750 [0.72, 0.78] | 0.693 [0.65, 0.73] | 0.628 [0.58, 0.67] | 0.656 [0.61, 0.70] | 0.571 |
| R + free signals | 0.790 | 0.736 | 0.663 [0.62, 0.70] | 0.684 | 0.495 |
| R + motion history | 0.794 | 0.738 | 0.658 [0.61, 0.70] | 0.683 | 0.486 |
| **RC: R + all cascader_nospread signals** | **0.830 [0.80, 0.86]** | **0.781 [0.74, 0.81]** | **0.701 [0.65, 0.74]** | **0.713 [0.67, 0.75]** | **0.429** |
| RC + K=5 chunk spread | 0.830 | 0.781 | 0.701 | 0.714 | 0.429 |
| RC + chunk spread + fresh spread + drift | 0.831 | 0.783 | 0.704 [0.66, 0.75] | 0.718 | 0.426 |
| GB_R: router inputs, tree model | 0.792 [0.77, 0.82] | 0.732 | 0.658 [0.61, 0.70] | 0.626 | 0.484 |
| GB_RC: tree model, R + cascader signals | 0.827 [0.80, 0.85] | 0.777 | 0.705 [0.66, 0.75] | 0.670 | 0.433 |

Paired differences (later model minus earlier), 95% episode-bootstrap CI:

| comparison | all points | step < 387 | step-stratified | task and step | log-loss |
|---|---|---|---|---|---|
| R to RC (logistic) | +0.080 [+0.057, +0.103] | +0.088 [+0.060, +0.115] | +0.072 [+0.037, +0.107] | +0.057 [+0.029, +0.089] | -0.142 [-0.173, -0.112] |
| GB_R to GB_RC (tree) | +0.035 [+0.014, +0.054] | +0.045 [+0.017, +0.072] | +0.047 [+0.011, +0.081] | +0.044 [+0.018, +0.072] | -0.050 [-0.069, -0.031] |
| RC to RC + chunk spread | -0.000 | -0.000 | +0.000 [-0.001, +0.001] | +0.001 [-0.002, +0.004] | -0.000 |
| RC to RC + fresh spread and drift | +0.001 | +0.002 | +0.004 [+0.001, +0.006] | +0.006 [+0.001, +0.010] | -0.002 |
| GB_RC to GB_RC + chunk spread | -0.002 | -0.002 | -0.004 [-0.006, -0.002] | -0.000 | +0.003 |
| time-limit label, points past the limit excluded: R to RC | +0.085 [+0.063, +0.107] | +0.091 [+0.067, +0.116] | +0.078 [+0.047, +0.109] | +0.052 [+0.025, +0.081] | -0.142 [-0.172, -0.112] |

- **Per fold (within each test task) [run]:**
  - RC beats R on AUROC in 10 of 10 folds; in task 6 the margin is only 0.002. RC has the lower log-loss in 8 of 10.
  - GB_RC beats GB_R on AUROC in 10 of 10 and on log-loss in 7 of 10.
  - Per-fold AUROC is within task but not step-stratified.
- **Log-loss caveat [run]:** the router logistic is poorly calibrated on some held-out tasks (log-loss 1.12 on
  task 2). Read the tree model's -0.050 as the conservative log-loss gain.
- **Bar:** the concept document's bar is AUROC 0.65 [src: briefing]. Step-stratified, the router alone sits at
  0.628, below it. RC sits at 0.701, with its lower bound at 0.65.

## Which signals carry the gain [run]
Group ablations (logistic, step-stratified AUROC change, 95% CI):

| group (contents) | add to R | drop from RC | drop from RC, log-loss |
|---|---|---|---|
| motion history: displacement, path, straightness, rotation and finger-width change over 30 and 60 steps | +0.030 [+0.007, +0.052] | -0.027 [-0.043, -0.011] | +0.039 |
| free signals: tracking error (raw and normalised by commanded step), commanded step, two gripper fractions | +0.035 [+0.016, +0.054] | -0.012 [-0.019, -0.006] | +0.010 |
| gripper history: close onsets, cycles, failed closes, drops, regrasps, ever held, steps since held | -0.003 [-0.026, +0.021] | -0.010 [-0.023, +0.004] | +0.021 |
| raw proposal relative to the current pose (50 values) | +0.022 [+0.014, +0.029] | -0.003 [-0.005, -0.001] | -0.000 |
| plan geometry (11 summaries of the next 10 actions) | -0.003 [-0.019, +0.013] | -0.001 [-0.004, +0.002] | +0.003 |
| chunk jump (previous chunk's last target to new chunk's first) | -0.015 [-0.029, -0.000] | +0.001 [-0.006, +0.008] | -0.002 |

Single signals: their own AUROC (step-stratified, and within task and step), the gain when each one is added alone
to the router (router hyperparameters fixed per fold), its extra simulated time, and whether it is live.

| signal | own AUROC, step-strat. | own AUROC, task and step | added to R, step-strat. | extra sim. time | live in `observe()`? |
|---|---|---|---|---|---|
| path30 (path length, last 30 steps) | 0.407 [0.38, 0.43] | 0.376 | +0.021 [+0.009, +0.034] | 0 | no; kept from robot_state |
| disp30 (net displacement, last 30 steps) | 0.404 [0.38, 0.42] | 0.399 | +0.019 [+0.010, +0.028] | 0 | no; kept from robot_state |
| track_pos_norm (tracking error / commanded step) | 0.525 [0.51, 0.54] | 0.529 | +0.018 [+0.013, +0.024] | 0 | derived: `track_pos_err` plus previous proposal |
| rotchg30 (rotation change, last 30 steps) | 0.400 [0.38, 0.43] | 0.496 | +0.018 [+0.012, +0.025] | 0 | no; kept from robot_state |
| disp60 | 0.396 [0.37, 0.42] | 0.404 | +0.016 [+0.006, +0.026] | 0 | no; kept |
| rotchg60 | 0.377 [0.34, 0.41] | 0.488 | +0.014 [+0.008, +0.021] | 0 | no; kept |
| path60 | 0.405 [0.37, 0.44] | 0.347 | +0.011 [-0.002, +0.026] | 0 | no; kept |
| steps_since_held | 0.525 | 0.545 | +0.007 [+0.003, +0.010] | 0 | no; kept from free signals |
| grip_shut_frac | 0.546 [0.53, 0.56] | 0.542 | +0.005 [+0.002, +0.008] | 0 | yes (FreeSignals) |
| track_rot_norm | 0.508 | 0.516 | +0.005 [+0.002, +0.009] | 0 | derived |
| grip_partial_frac | 0.455 [0.44, 0.47] | 0.424 | +0.004 [+0.000, +0.008] | 0 | yes (FreeSignals) |
| failed_closes / drops / close_onsets | 0.615 / 0.614 / 0.616 | 0.607 / 0.605 / 0.567 | +0.004 / +0.005 / +0.004 (all CIs include 0) | 0 | no; kept from proposals and free signals |
| track_pos_err (raw) | 0.479 | 0.462 | +0.003 [+0.001, +0.005] | 0 | yes |
| track_rot_err (raw) | 0.440 [0.42, 0.46] | 0.514 | -0.001 [-0.004, +0.001] | 0 | yes |
| jump_pos_last / jump_rot_max | 0.511 / 0.454 | 0.498 / 0.581 | +0.002 / -0.008 | 0 | no; kept from proposals |
| plan_straight / plan_path / plan_grip_flips | 0.422 / 0.453 / 0.542 | 0.451 / 0.441 / 0.528 | +0.001 / +0.001 / +0.000 | 0 | derived from proposal |
| plan_stationary (path < 1 cm) [assume threshold] | 0.501 | 0.500 | +0.000 | 0 | derived; almost never true |
| K=5 chunk spread, pos std mean | 0.563 [0.54, 0.59] | 0.553 | -0.000 [-0.002, +0.001] | +0.847 s per chunk point | only `cascader_chunkspread` |
| K=5 chunk spread, grip disagreement | 0.502 | 0.501 | +0.000 | +0.847 s per chunk point | only `cascader_chunkspread` |
| fresh spread, pos std mean | 0.535 | 0.518 | -0.000 | +1.549 s per mid point | only `cascader_full` |
| drift, pos dist mean | 0.573 [0.55, 0.59] | 0.564 | +0.008 [+0.005, +0.011] | +1.549 s per mid point | only `cascader_full` |
| router model, out of fold | 0.628 [0.58, 0.67] | 0.656 [0.61, 0.70] | reference | features 0.141 s per mid point (paid by both) | router inputs |

- **Simulated time [src: harness config `profiles` plus frozen calibration]:** extra over the router is 0 for
  every free, history, plan and proposal signal. The router and `cascader_nospread` both pay `/features` at mid
  points.
- **Single-signal ceiling:** no raw single signal reaches 0.65 step-stratified. The strongest are the gripper
  history counts (0.61 to 0.62) and the motion stall features (0.60 to 0.62 read with the sign flipped). The full
  table, with all 53 signals in all four views, is in `results_main.json` (`single`, `comps`).
- **Earlier finding confirmed:** the K=5 chunk spread is weak at 0.56 step-stratified, in line with the earlier
  180-episode test's 0.53 to 0.55 (`perstep-denoising-signal.md`). It adds nothing over the router or over RC.

## Ranked list: what to give the headline cascader
1. **Motion history over the last 30 and 60 steps:** path length, net displacement, rotation change, straightness.
   This is the largest share of the gain: dropping it costs 0.027, and the 30-step versions are the top single
   additions. A stalled arm predicts failure at the same step and within task.
2. **Free signals, with normalised tracking error:** `track_pos_err` divided by the commanded step size (from the
   previous proposal and the previous robot state), plus the two gripper fractions. Dropping the group costs 0.012.
   The raw tracking errors alone add little; normalising is what helps.
3. **Gripper history (optional, cheap):** failed closes, drops, steps since held. These are strong alone (0.61) but
   mostly redundant given 1 and 2 (+0.010 [-0.004, +0.023]); they lower log-loss (+0.021 when dropped).
4. **Keep the raw proposal input** (it defines the cascader and is free). Its 50 relative values add +0.022 over the
   router alone but only +0.003 on top of 1 to 3. Engineered plan geometry and chunk jump add nothing: leave them out.
5. **No spread.** The K=5 chunk spread adds 0.000 at 0.847 s per chunk point. Fresh spread and drift add +0.004 at
   1.549 s per mid point. Neither is worth its cost; this supports keeping the spread variants as ablations only.

## Findings that affect the design
- **Most of the gain is memory, not the proposal [run].** Motion history uses only `robot_state` from earlier
  points, and the router also sees `robot_state` at every point. A router allowed to keep state across the episode
  could get the largest share of this gain. With the inputs as defined, the router-versus-cascader contrast measures
  memory plus free signals much more than seeing X-VLA's proposal. Whether the router may keep history is a design
  decision for Oscar and Miguel [unknown which is intended].
- **Failure is not benefit [assume].** The label is "continue fails". A stalled arm may be past the point where one
  π0.5 call helps. Whether these signals predict the b2-minus-b1 benefit can only be checked on the Phase 1 labels.

## Limits
- One rollout per episode on the Spark platform; Spark-specific MSAA noise.
- Positives cluster by episode: 97 failing episodes carry all 5,044 positive points. The bootstrap accounts for
  that clustering, but not for refitting the models.
- Validation is a single task per fold, and the hyperparameter grid is small.
- I defined the history features before seeing any results. The AUROC direction is not chosen per signal; values
  below 0.5 are reported as they are.
- The 1 cm stationary threshold is my assumption; the plan was almost never that short.
