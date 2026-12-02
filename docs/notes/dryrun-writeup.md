# End-to-end pipeline dry run on the Spark (2026-11-26): write-up

> Copied from the working notes on 2026-12-01 for the submission. Machine paths are written as `$SPARK_WORK/...` (the Spark's working folder); nothing else was changed.

DRY RUN. Nothing here is a result. Labels: [run] verified by running, [code] read in code, [assume], [unknown].

## Outcome
All four stages ran end to end on the Spark, on records in Miguel's dataset layout made from the Spark's own base
snapshots. One real integration bug was found and fixed (live deciders could not load the history variants). The
training code, the benefit analysis and the loader needed no change.

## Where things are
- Code: local branch `spark-dryrun`, 4 commits on `spark-eval` `cc619d6`. Not pushed. Mac worktree in the dry-run
  session's scratchpad (may vanish on reboot; the commits are in the repo's `.git`), Spark worktree
  `$SPARK_WORK/projects/vla-router-dryrun`.
  - `6e87b70` `ops/spark/branches.py` (plan, run, assemble), step `660`, `tests/test_spark_branches.py`
  - `7966dea` `ops/spark/live.py` fix, `ops/spark/live_check.py`, step `670`, `tests/test_spark_live.py`
  - `53eb306` a test assertion fix
  - `7c5b75d` `live_check`: remaining time from `vlar_harness.labels.remaining_time_s`
  - Nothing under `src/` changed. Tests [run]: 11 pass in `vlar-sim:9b8d076` with `vlar_train` 2e1083b mounted.
- Data: `$SPARK_WORK/vlar-data/spark/var/dryrun-20261126/` on the Spark: `plan/`, `branches/`, `parent-check/`,
  `dataset/` (README first line says DRY RUN), `train/` (with `benefit.json`, `benefit.txt`), `live/`, `smoke/`,
  `train-fold0/`. `vlar_train` export: `$SPARK_WORK/vlar-data/vlar_train-2e1083b/`.

## What ran [run]
1. Mini labels (step 660, 1155 s): 40 points (4 per task: 3 failed parents, 1 success; `stratified_selection`, the
   Tranche A scheme), 200 branch jobs (b1 s2, s3; b2 s1 to s3) plus 40 off-plan parent checks, 8 shards, frozen
   calibration b80124b2, every pi0.5 call through the gate (120 calls, 0 overlapping at the backend, 0 non-200).
   0 failed jobs. Failed parents: b1 3/60, b2 30/90. Successful parents: b1 19/20, b2 29/30.
2. Training (38 s, CPU): `python -m vlar_train --variants 2x2`, folds 0 to 9, 40 of 40 points loaded, profile check
   passed (router and cascader_nospread identical labels, exclusions, remaining time), history columns built, 40
   result folders with checkpoints and `test_predictions.npz`, widths 2062 / 2075 / 2139 / 2179, losses finite.
   Every lambda came from the cross-fitted fallback (under 10 validation positives); 1 of 40 is never-escalate.
3. Benefit (1 s): `python -m vlar_train.benefit`, exit 0, all 10 tasks used, PRIMARY line printed.
4. Live (step 670, 2958 s): folds 0 and 5 on their test tasks, inits 0 to 3, router_hist and cascader_hist driving,
   router and cascader_nospread built on the side; each set run with record off (`evaluate.py`) and record full
   (`live_check.py`). 32 episodes, 364 gated pi0.5 calls, 0 overlaps, 0 non-200.
   - Live input columns equal the recorded points rows exactly (max abs difference 0.0 in every column, in the
     remaining time and in x) for all four variants: 186 points per router variant, 186 per cascader variant,
     Across both sets 174 observed points follow a pi0.5 segment: 170 in task 0 (85 per set) and 4 in task 5
     (set R). Points rows = observed points in every episode.
   - Record full and record off made identical decisions (choice and both probabilities) in all 16 episode pairs,
     with identical outcomes, steps and pi0.5 steps.

## What broke, and the fix
1. **Live deciders could not load `router_hist` or `cascader_hist`** [code, then run]. `live.py` looked the decider
   up in `vlar_train.deciders.COLUMNS`, where the two history variants exist only after
   `vlar_train.variants.install()`. Fixed in `7966dea`: `ensure_decider` installs the variants when needed; the
   dummy decider's width uses the registered history widths (it counted every history column as 1); `load` refuses
   a checkpoint whose input count is not the variant's. Without this, the first live run of a 2 x 2 history
   variant would have stopped with a KeyError.
2. **No way to run branch jobs on the Spark** (expected, not a bug): Miguel's worker and queue refuse a Spark run
   (freeze, image and golden checks) [code, per the Spark-port session]. `branches.py` and step 660 fill the gap
   with his planner and `collect.Runner` unchanged.

## Findings that need no code change now
- The frozen calibration b80124b2 restores and branches snapshots recorded under aa38aac7 without complaint [run].
- For base parents the planner never plans b1 seed 1 (the parent is that seed), so a point is 2 b1 + 3 b2 jobs;
  b1's label includes the parent's outcome. A branch run always gets a new rollout seed [code], so the parent check
  (b1 with seed index 1) is statistical: 35 of 40 agreed with the parent's outcome.
- Label scoring matches the raw outcomes except where it should not: 1 point excluded (clock already past the limit
  at the point), and 2 b2 successes of `base/t5/i39/dp07` count as failures because they finish at 39.7 s and
  42.0 s against task 5's 30.2 s limit [run].
- A record-full decider episode took about 4 to 6 minutes under 4-way load, against about 1 to 2 minutes with
  record off [run]. A DAgger round recorded in full should be budgeted with that in mind.
- At this size the fold-0 deciders escalate at most points on task 0 (20 to 26 escalations per episode) and two of
  four episodes there end at the time limit. Meaningless as a result; it does show the live time limit and the
  budget path being exercised.

## To change before or with the real labels
1. Merge or cherry-pick the `live.py` fix (`7966dea`) into whatever branch runs the live evaluation. Required for
   any history variant.
2. `benefit.json` contains bare `NaN` tokens where the failure AUROC is undefined (32 in this run). Python reads
   them; strict JSON parsers reject them. Proposed fix in `vlar_train.benefit`: write null. Not changed here.
3. The real labels will have three things this run did not exercise: Tranche B (exploration parents, shared run
   ids, `selection` by episode), more than one label map (A, B, F: multi-label-map loading is still open in the
   train-fixes note), and b4 if the final tier is b4. The loader path for those is untested on real records.
4. `PointSet.y` has no profile `none` (still open, for analysis 63 (3d)).
5. Stale comments: `live.py`'s docstring and step 650 name older `vlar_train` commits (bde8c4a, 0eafe5b).
6. `branches.py assemble` copies the base parts when the base and output folders are separate bind mounts (hard
   links fail across mounts). Harmless here; irrelevant for Miguel's data, which arrives in the layout already.
7. With the real data, point `--records` at a folder in the dataset layout
   (`records/<table>/<phase>/<job_id>.parquet`), never at the staging folders, and pass the frozen calibration
   through `VLAR_CALIBRATION`; in a `--user` container HOME is `/tmp`, so use absolute paths.

## Not covered by this dry run
- The DAgger loop itself (train on all tasks, relabel) and checkpoint metadata beyond what `live.py` reads.
- Tasks other than 0 and 5 in the live check; tasks 3 and 8 are where rendering is not bit-repeatable, so the
  record-full against record-off decision comparison may differ there without that being a bug.
- Any statement about quality: 40 points, 4 per test task.
