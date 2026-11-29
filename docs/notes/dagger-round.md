# DAgger round on the Spark (exploratory)

Exploratory, outside the pre-registered plan (the draft follow-up amendment says DAgger is not run). Code: branch
`dagger-round` (from `spark-eval` f018d64). On the Spark: a separate clone of this branch, its own Spark root
(`dagger/spark-root` under the data folder), work under `var/phase0/dagger/<round>/`, collection and evaluation
outputs under `var/phase0/eval/`. Driver: `ops/spark/dagger_round.sh ROUND STAGE...` (tmux session `vlar-dagger`).
The design is in the docstring of `ops/spark/dagger.py`. Dated entries below were written as the work went.

Labels: [V] verified by running, [S] from a source, [A] assumption, [U] unknown.

## Design choices (with reasons)

- **Collector, not the fold deciders.** §9: the collectors are trained on all 10 tasks (median stopping epoch, median
  λ); they already exist from round 1 (`sealed/collectors`, cascader_hist stop epoch 2, λ 0.0347) [V]. Copied
  read-only into the DAgger root.
- **Collection**: `evaluate.py --method decider --namespace dagger --record full`, through the evaluation loop
  (step 690). DAgger seed namespace 3,000,000 [S collection-v1.yaml], never `eval`. Record full from the start (S6),
  live time limit on. At each measured point: snapshot, images, points row before the decision, as the harness's
  `Runner` does for base rollouts.
- **Halves** (§9, amendment 78 (7)): cascader_hist on odd initial states (small: 25 per task, 250 episodes);
  router_hist on even ones (the full round adds these 250). The full round reuses the small round's cascader_hist
  half and its labels.
- **Sampling** (stage 2): amendment 57's stratified draw (§7 as Phase 1 ran it), by point, strata (collector, task,
  parent live outcome), 32 per task, 2/3 from failed parents, π = n/N recorded in every label entry. Seed 20261129.
  Tested to equal `stratified_selection` on the same points.
- **Branches**: b1 and b2, 3 seeds each; a DAgger parent is not a b1 seed (6 jobs per point). Step 695 (= 660 with
  the collection as parents).
- **Retraining**: `vlar_train` at 77516ae, `--variants 2x2 --seeds 5 --folds 0-9`, Phase 1 maps + inclusion file as
  round 1, plus the DAgger label maps, on a hard-linked records view (round 1's `records-view` + the DAgger
  dataset). "Without": the same command on round 1's own inputs, i.e. a re-run of round 1's training.
- **Which version is evaluated (stated before any result):** the version **with** the DAgger points. Reason: the
  version without them is round 1's training re-run on the same inputs with the same seeds; if the offline check
  confirms it reproduces round 1 exactly, its live evaluation already exists (round 1), and a second 500 episodes
  would only measure rendering noise (MSAA, tasks 3 and 8). If it does not reproduce, I report that before
  evaluating anything.
- **Analysis**: live paired against round 1's same decider and X-VLA alone within the limit (exact McNemar, 2,000
  within-task bootstraps, exact task sign-flip; 10 tasks, 8 without 4 and 8, 4 and 8 apart); offline, the
  registered `benefit.py` metrics on the registered held-out Phase 1 rows, retrained minus round 1 with the
  registered resample seeds, plus the DAgger test-task points alone (descriptive).

## GPU-hour estimates (before the smoke test)

Inputs [V on the Spark]: 500 record-full X-VLA base episodes took 8.3 h at 8 shards; round 1 live cascader_hist took
about 1,313 s per 50-episode fold (step 680, with server start-up); step 660 ran 200 branch jobs in 19 min.

| stage | small | full (added to small) |
| --- | --- | --- |
| 1 collection (record full, decider, π0.5) | ~4-5 h (250 ep.) [A] | ~4-5 h (250 ep.) |
| 2 sampling | minutes, CPU | minutes |
| 3 branch labels (320 pts x 6 jobs) | ~2.5 h [A] | ~2.5 h |
| 4 retraining (both ways) | ~5 min CPU [A] | ~10 min |
| 5 evaluation (500 per decider) | ~3.5 h | ~7 h (both deciders, retrained) |
| total | ~10-11 h | ~14 h more |

The smoke test replaces these with measured per-episode and per-job times.

## Smoke test and checks so far (2026-11-29)

- Setup 20 s; collection 4 record-full cascader_hist episodes (tasks 0-1, inits 1 and 3), 747 s with server
  start-up; all 4 succeeded, 25-26 measured points each, 80-110 π0.5 steps, ~390-430 s per episode at 4 in
  parallel [V]. Stopped for baseline X1 after stage 1 (stage 2 had a driver PYTHONPATH bug, fixed in 2e50226).
- Sampling (CPU): 102 measured points, 4 drawn (π = 2/51, no failed parents in the smoke), 24 branch jobs, no
  parent seeds [V].
- Reproduction (CPU, 126 s): cascader_hist retrained on round 1's inputs equals sealed/train in all 10 folds: λ,
  every member's stopping epoch, test rows, and predictions to max |difference| 0.0 [V]. So "without the Spark
  points" is round 1's decider; the small evaluation goes to the "with" version, as declared.
- Waiting: branch labels, training with DAgger points, evaluation, analysis (smoke) after X1.

## Smoke complete (12:17Z) and small round started (12:18Z)

Smoke stage times [V]: setup 20 s, collect 747 s (4 ep.), sample 1 s, label 433 s (24 jobs), train 138 s, eval 485 s
(4 ep.), analyse <1 s. Fixes: 2e50226 (PYTHONPATH), eab8561 (idle check), 43c0fca (view copies root-owned files).
Live analysis self-check on round 1 reproduces sealed/analysis/paired.txt (379 vs 408, p 0.003462, sign-flip 0.2891).
Caution for reading the offline result: 4 extra DAgger points moved gain at 10% by +0.0040 [+0.0005, +0.0079];
the registered interval holds models fixed and does not include training variance (cf. the learning-curve note's
seed replicates, SD 0.0035 for the primary contrast).

## Small round: stages 1-4 (2026-11-29)

- Collection 12:18-16:42Z (15,856 s): 250 cascader_hist episodes, odd inits, DAgger seeds, record full, live limit;
  223/250 succeeded, all 27 failures time-limit cuts; 6,627 points; π0.5 25.0% of steps; 0 transport retries [V].
- Sampling 9 s: 320 points (21 failed + 11 successful parents per task; tasks 2, 3, 9 had no failed parent: 32
  successful) [V]. Labels 16:42-18:30Z (6,457 s): 1,920/1,920 jobs; raw b2 - b1 >= 1/3 at 37 of 320 (11.6%; failed
  parents 26/147, successful 11/173) vs Phase 1 base 21.7%, exploration 12.6% (learning-curve note) [V].
- Retraining 284 s: 1,710 points; "without" reproduces round 1 exactly again [V].
- Offline (registered rows, exploratory), with minus round 1: gain at 10% +0.0053 [+0.0002, +0.0110] (models held
  fixed); failure AUROC +0.043 [-0.003, +0.091].
- Seed replicates (dagger_seeds.py, bases 1-4, with vs without on the same seeds), gain at 10%: +0.0008, -0.0037,
  -0.0027, -0.0018 (with base 0's +0.0053: mean -0.0004, sign flips) -> no benefit-ranking change beyond seed noise.
  Failure AUROC: +0.009, +0.017, +0.003, +0.026 (all 5 positive, mean +0.020) -> DAgger points improve failure
  prediction slightly and consistently, not where a call helps [V for the numbers, A for the reading].
- Evaluation of the "with" version started 18:35Z.

## Small round: evaluation and live analysis (2026-11-29)

Evaluation 18:35:04-21:22:31Z (10,047 s), 500 episodes, 0 transport retries; analysis 2 s [V]. Small round total
12:18-21:22Z (~9.1 h GPU).
Live, paired (exploratory): post 404 vs round 1 379, +0.050 [+0.020, +0.080], McNemar p 0.0026, sign-flip 0.0195;
8 tasks +0.060 (p 0.0018); tasks 4 and 8 +0.010 (p 1). Post vs X-VLA within limit: 404 vs 408, -0.008 [-0.044,
+0.026], p 0.757. Usage post vs round 1: π0.5 share 0.278 vs 0.300, time-limit endings 86 vs 110. Gains mostly
tasks 0 and 6 (+8 each), where escalation fell (0.44->0.23, 0.25->0.08) and cuts fell [V].
Reading [A]: fewer costly escalations rather than better targeting; one training seed only, offline seed noise is
as large as the effect; no live seed replicate. Full version (~14 h) and a live seed-replicate alternative
(~5.6 h) offered; neither started without Oscar's go.

## Full round: what gets evaluated (written 2026-11-29 ~23:50Z, before any full-round result)

Both deciders, `router_hist` and `cascader_hist`, are evaluated live in the version trained **with** the DAgger
points: Phase 1 plus all 640 DAgger points (small round's 320 from cascader_hist on odd inits, the full round's
320 from router_hist on even inits), 10 folds, registered procedure. Each fold on its own test task, all 50 inits,
eval seeds, live limit: 500 episodes per decider.
Why: the version without the DAgger points is round 1's training re-run on the same inputs and seeds, and was shown
to reproduce round 1 exactly for cascader_hist; the full round's train stage checks the same for router_hist. Where
it reproduces, its live result is round 1's (already run). If router_hist's does not reproduce, I report that
before its evaluation counts.
Comparison: each decider against its own round 1 live result and X-VLA alone within the limit, as in the small
round. Also (descriptive) the full-round cascader_hist against the small-round cascader_hist.
