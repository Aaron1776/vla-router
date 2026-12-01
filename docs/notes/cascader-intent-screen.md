# Intent-feature screen, 2 x 2 variants and history-hook parity (2026-11-25)

> Copied from the working notes on 2026-12-01 for the submission. Machine paths are written as `$SPARK_WORK/...` (the Spark's working folder); nothing else was changed.

Labels: **[run]** I ran it in this session. **[code]** read in code. **[src]** stated in a named source. **[assume]** my choice or reasoning. **[unknown]**.

**Caveat.** The screen uses the Spark's 500 base rollouts (Phase 0 reproduction, 4x MSAA) and the label "the episode fails". It chooses features; it reports nothing about the benefit of a π0.5 call. No Phase 1 label was read.

## Where things are

- **Code:** local branch `cascader-2x2`, one commit `0eafe5b` on top of `train-fixes` (`bde8c4a`). Not pushed. Scratch worktree; the commit lives in the main repository's `.git`. Changed: `src/vlar_train/variants.py` (new), `src/vlar_train/run.py` (option `--variants 2x2`), `tests/test_train.py` (7 tests).
- **Spark outputs:** `$SPARK_WORK/vlar-data/cascader-intent/` (new folder): scripts (`intent.py`, `intent2.py`, `intent3.py`, `parity_offline.py`, `parity_live.py`, `run.sh`, `640-history-parity.sh`), results (`results_intent*.json`, `parity_offline.json`, `parity-live/parity_live.json`, `parity-live-run1/`), logs, and `pkg/vlar_train` (a copy of the branch's package).
- **Records untouched [run]:** base records and the signal study's folder were mounted read-only.
- **Spark checkout `vla-router-spark`:** clean again [run]. The step runner only finds steps inside the checkout, so `ops/spark/steps/640-history-parity.sh` sat there as an untracked file during the two live runs and was removed afterwards. Left behind by the runner: two `640-history-parity` lines in `var/phase0/history.jsonl`, `logs/640-history-parity.log`, and `logs/results/<image commit>/platform.json` rewritten by those runs (it lists the untracked step under `repo_dirty_paths`; the next step run rewrites it).

## 1. Screen of the six intent features [run]

Protocol as in `cascader-signal-study.md`: leave-one-task-out logistic models on PCA features, step-stratified AUROC, 1,000-resample episode bootstrap. R = router inputs; RH = R + motion history; CH0 = RH + proposal + free signals (with normalised tracking) + the study's gripper history.

| Feature (scalars) | Own AUROC, step-strat. | Added to R | Added to RH (group) | Added to CH0 (group) |
| --- | --- | --- | --- | --- |
| I1 end-of-segment residual (2) | 0.49, 0.45 | +0.004, -0.001 | +0.000 [-0.004, +0.005] | +0.001 |
| I2 progress ratio (4) | 0.43 to 0.45 | +0.008 to +0.014 | **+0.009 [+0.003, +0.014]** | -0.000 |
| I3 commanded motion and shortfall (4) | 0.43 to 0.51 | +0.002 to +0.010 | **+0.010 [+0.006, +0.014]** | -0.002 |
| I4 vertical residual (2) | 0.45 to 0.46 | +0.003, +0.004 | **+0.009 [+0.004, +0.014]** | -0.001 |
| I5 plan repetition (1) | 0.40 | +0.004 | +0.004 [-0.001, +0.010] | -0.001 |
| I6 reversal (1) | 0.45 | +0.000 | +0.001 [-0.000, +0.002] | -0.000 |
| All six | | +0.029 [+0.006, +0.053] | +0.013 [+0.001, +0.025] | -0.001 [-0.007, +0.004] |

- **Decision [assume]:** keep I2, I3, I4; drop I1, I5, I6. The bar, "adds to the router with memory, interval excluding zero", was not written down before the run; I am stating it after seeing the table.
- **None of the six adds anything on top of the inputs the cascader already has.** They overlap with the normalised tracking error and the proposal. I keep I2 to I4 because they are cheap and are hypotheses about benefit, which this label cannot test.

## 2. Are the gripper signals router-visible? [run]

Partly. More than I assumed for the two free-signal fractions; less for the gripper history.

- "Shut fraction above zero" from the finger width at the point: AUROC 0.951; from the smaller width of this and the previous point: 0.995. But 126 of 673 such points have open fingers at the point itself (a shut during the segment that the endpoint does not show).
- "Partly open fraction above zero" from the endpoint width: AUROC 0.969; 275 of 6,994 missed, 200 false.
- A linear fit from four router-visible quantities explains 0.80 and 0.84 of the two fractions' variance.
- In models: router-visible finger memory adds +0.008 [-0.003, +0.019] to router + motion (within task and step +0.010 [+0.001, +0.019]). On top of that, the two fractions plus the commanded-gripper history add a further +0.011 [-0.000, +0.023] in AUROC and -0.027 [-0.039, -0.014] in log-loss. So the command still carries information the widths do not, mostly through the history of closes.

Consequence: finger-width memory goes on the memory side of the 2 x 2 (the router variant gets it); the commanded-gripper history goes on the X-VLA side.

## 3. The decomposition on the failure label [run]

With the gripper split as above (M = router + motion + finger memory):

| Step | Step-stratified AUROC change | Within task and step | Log-loss change |
| --- | --- | --- | --- |
| R to M: memory | +0.038 [+0.011, +0.064] | +0.038 [+0.018, +0.059] | -0.104 |
| M to MX: proposal, tracking, chunk position | +0.018 [+0.006, +0.031] | +0.007 [-0.001, +0.016] | -0.022 |
| MX to MXg: gripper fractions and commanded-gripper history | +0.018 [+0.003, +0.034] | +0.007 [-0.010, +0.026] | -0.021 |
| MX to MX + I2 to I4 | +0.002 [-0.001, +0.006] | +0.002 | -0.003 |

The 2 x 2 **exactly as registered on the branch** (features computed by the branch's code):

| Variant | All points | Step < 387 | Step-stratified | Task and step | Log-loss |
| --- | --- | --- | --- | --- | --- |
| router | 0.750 | 0.693 | 0.628 [0.579, 0.674] | 0.656 | 0.571 |
| router_hist | 0.802 | 0.749 | 0.669 [0.621, 0.712] | 0.684 | 0.476 |
| cascader (spec inputs) | 0.773 | 0.720 | 0.658 [0.610, 0.701] | 0.670 | 0.528 |
| cascader_hist | 0.831 | 0.782 | 0.699 [0.650, 0.742] | 0.712 | 0.426 |

| Contrast | Step-stratified | Task and step | Log-loss |
| --- | --- | --- | --- |
| Memory: router to router_hist | +0.041 [+0.021, +0.060] | +0.028 [+0.011, +0.045] | -0.095 [-0.119, -0.073] |
| X-VLA information, no memory: router to cascader | +0.029 [+0.020, +0.039] | +0.015 [+0.005, +0.024] | -0.043 [-0.053, -0.033] |
| **X-VLA information given memory: router_hist to cascader_hist** | **+0.030 [+0.006, +0.054]** | +0.028 [+0.007, +0.051] | -0.050 [-0.073, -0.027] |
| Interaction | +0.001 [-0.019, +0.020] | | |

- **Correction to my earlier note.** `cascader-differentiation.md` said the X-VLA-information effect was at most +0.012 to +0.035 and might vanish. On the failure label it is about +0.03 with or without memory, about the same size as memory, and the two add up. That is still the failure label, on the Spark platform, with small models.
- **What carries it:** dropping the commanded-gripper history from cascader_hist costs 0.013 [-0.002, +0.027] (log-loss +0.020 [+0.003, +0.037]). Dropping any one of plan phase, I2 to I4, normalised tracking or finger memory costs nothing measurable: they are redundant with each other here.
- The models are the study's logistic regressions, not the shared MLP. Whether the MLP uses a few dozen scalars beside 2,048 features is [unknown].

## 4. Final feature list (fixed; no Phase 1 label opened)

| Side | Feature | Width | Reads |
| --- | --- | --- | --- |
| Memory | `motion`: displacement, path, straightness, rotation change, finger-width change over 30 and 60 steps | 10 | common |
| Memory | `fingers`: width at the previous point, minimum width over 30 and 60 steps (no threshold) | 3 | common |
| X-VLA | `track_norm`: tracking error per commanded step, and the commanded step | 4 | proposal, free signals |
| X-VLA | `progress`: actual over commanded displacement, 10, 30, 60 steps; direction cosine | 4 | proposal, free signals |
| X-VLA | `stall`: commanded displacement and shortfall, 30 and 60 steps | 4 | proposal, free signals |
| X-VLA | `vertical`: commanded minus actual height, last segment and 30-step mean | 2 | proposal, free signals |
| X-VLA | `grip_events`: closes, opens, failed closes, drops, regrasps, ever held, steps since held | 7 | proposal, free signals |
| X-VLA, plan phase | `plan_phase`: gripper changes in the proposal, step of the first, share closed, share closed times finger width, commanded step, commanded height change | 6 | proposal, free signals |

Five intent features (cap six) and one plan-phase feature covering the three plan-phase ideas (gripper change, carrying, transit). `fingers` and `plan_phase` were not part of the first screen: `fingers` is a threshold-free form of what section 2 tested; `plan_phase` is unscreened by design.

Variants: `router_hist` = router + memory (2,075 inputs); `cascader_hist` = cascader_nospread + memory + X-VLA features (2,179 inputs). Router 2,062 and cascader_nospread 2,139 as before [run, unit test].

## 5. Checks of the code [run]

- **Unit tests** (Mac, without `tests/reference`): 460 passed, 2 skipped, the same 67 errors as on `train-fixes` (three ops test files needing pytest 8). `tests/test_train.py`: 43 passed (36 before). New tests: registration changes no spec decider; every feature by hand on a straight-line episode, a blocked versus a hesitating arm, a grasp plan, a failed close and a drop; neutral values after a π0.5 segment and across a budget gap; offline equals live on hand-built `observe()` results, router view included; `data.build` adds the columns from the parent's earlier points; the four variants train on the same rows; the entry point's dry run.
- **Synthetic dry run:** `python -m vlar_train --synthetic --variants 2x2`, 10 folds, 4 variants, 15 s on the Mac. Synthetic history columns are random (shapes only).
- **Offline parity on real records:** all 15,671 points of the 500 base episodes walked through the hook; `motion`, `track_norm`, `progress`, `stall`, `vertical`, `grip_events` equal the arrays analysed above (largest difference 2e-14; `track_norm` and `grip_events` bit-identical). `fingers` and `plan_phase` have no reference array.
- **Live parity through the real `observe()`:** step `640-history-parity` under `ops/spark/run.sh`, image `vlar-sim:9b8d076`, frozen calibration file, both model servers, one simulator process (so each π0.5 request is alone in its batch). Four episodes: task 0 always local; tasks 4, 8 and 6 with 5, 6 and 6 scripted escalations. 119 decision points, 17 right after a π0.5 segment, 21 with tracking invalid. At every point the history columns and the views built live equal those rebuilt from the recorded points table read back from Parquet, for the cascader_nospread view and the router view: 0 mismatches. Run twice (118 and 119 points; task 8's episode took 390 and 397 steps, the Spark's known non-exact replay). About 14 minutes of GPU each. Servers stopped, no GPU process left.
- **Not covered:** an abandoned escalation (none occurred). After one, X-VLA drives a fresh chunk, not the proposal the decider saw, and `observe()` does not say so; the features treat that segment as proposed. Rare by the network model's settings [src: SPEC §5; not measured here].

## 6. Mistake to know about

My second analysis pass first ran with unlimited math threads in ten processes and drove the Spark's load average to about 143 for roughly three minutes before I noticed and stopped it. No other container was running at the time [run: `docker ps`], but any other work on the machine in that window was slowed. The wrapper now sets the thread limits.

## 7. Open

- Router-memory question and the pre-registration amendment: with Miguel. The feature list above is ready to paste into it.
- `cascader-2x2` needs review, and `train-fixes` under it, before merging anywhere.
- The benefit label is the real test. Section 3 says nothing about it.
