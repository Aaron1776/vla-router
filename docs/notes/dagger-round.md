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

## Full round (2026-11-29/30)

Stage times [V]: collection (router_hist, even inits) 23:46-04:18Z, 16,321 s; sampling 9 s; labels 04:18-06:08Z,
6,601 s; training 376 s; evaluation 06:14-11:07Z, 17,541 s (1,000 episodes, 0 transport retries); analysis 3 s.
About 11.3 h of GPU. Collection: 221/250 succeeded, all 29 failures time-limit cuts, 6,525 points, π0.5 32.0% of
steps. Raw labels: 40 of 320 points with b2 - b1 >= 1/3 (failed parents 35/189, successful 5/131).
Training: 2,030 points (1,390 Phase 1 + 640 DAgger). Both "without" versions reproduce round 1 exactly in all
10 folds [V], so the "with" versions were evaluated, as declared before any result.

Offline seed checks (with minus without, same seeds, registered held-out rows, seed bases 0-4) [V]:
- router_hist gain at 10%: -0.0036, +0.0015, -0.0008, -0.0047, +0.0014; at 20%: +0.0081, +0.0043, +0.0055,
  -0.0010, +0.0038; failure AUROC flips sign.
- cascader_hist gain at 10%: +0.0048, +0.0031, -0.0009, +0.0006, -0.0018; at 20%: +0.0012, +0.0018, +0.0041,
  -0.0015, +0.0006; failure AUROC flips sign.
No consistent offline change in benefit ranking; router_hist at 20% leans positive (4 of 5), exploratory.

Live, paired on the same 500 eval-seed pairs (exploratory, one training seed per decider) [V]:
- cascader_hist after DAgger vs round 1: 428 vs 379, +0.098 [+0.066, +0.132], McNemar p 8.4e-8, sign-flip
  p 0.051; 8 tasks +0.098; tasks 4 and 8 +0.100 (p 0.006).
- cascader_hist after DAgger vs X-VLA within limit: 428 vs 408, +0.040 [+0.010, +0.070], discordant 40/20,
  McNemar p 0.013, sign-flip p 0.0625.
- router_hist after DAgger vs round 1: 404 vs 392, +0.024 [-0.012, +0.062], p 0.25; vs X-VLA: 404 vs 408,
  -0.008, p 0.76.
- Usage: cascader_hist π0.5 share 0.202 (round 1 0.300), time-limit endings 57 (110); router_hist 0.219 (0.291),
  78 (94).
- Per task, cascader_hist full vs round 1 (successes / cuts / π0.5 share): t0 37/2/.18 vs 32/8/.44; t1 39/11/.91 vs
  46/4/.43; t2 46/4/.28 vs 25/25/.56; t3 47/3/.00 vs 46/4/.05; t4 34/16/0 vs 34/16/0 (never escalates in both);
  t5 47/3/.23 vs 43/7/.05; t6 37/13/.03 vs 30/20/.25; t7 46/4/.36 vs 43/7/.42; t8 46/0/.07 vs 36/13/.40;
  t9 49/1/.14 vs 44/6/.33.

Reading [A]:
- The live gain comes with less π0.5 use and far fewer time-limit cuts, concentrated in a few tasks (2, 8, 9, 0),
  with one task worse (1, where the fold escalates 91% of steps). λ moves strongly between versions (fold 6
  0.051 -> 0.215).
- Offline, the same retraining shows no consistent change in benefit ranking across training seeds. So the live
  gain most plausibly comes from changed escalation volume per task (λ and calibration), not better targeting.
  That is a hypothesis; a live seed replicate would test it, and none was run.
- Three exploratory live evaluations were run (small cascader_hist, full router_hist, full cascader_hist), with
  several comparisons each and no multiplicity correction. The one result above X-VLA alone (p 0.013 McNemar;
  task sign-flip 0.0625) should be reported as exploratory, single-seed, and outside the pre-registered plan.

## X2 baseline and the training-seed replicate (2026-11-30, exploratory)

Procedure check [V]: the seed script at base 0 reproduces the full round's `train_with` (the 428 decider) and round
1 exactly in all 10 folds, so the base-1 decider is the registered procedure with only the training seed changed.

X2 (the port session's run: random escalation matched per task to the base-0 cascader_hist's live rates; scored here
with `score_eval.py` under its own profile; 500 episodes, 419 within the limit, π0.5 share 0.2015, 0 disagreements
with the run rows) against the base-0 DAgger cascader_hist, paired [V]:
- 428 vs 419, +0.018 [-0.012, +0.048], discordant 37/28, McNemar p 0.32, sign-flip p 0.53; 8 tasks +0.003 (p 1);
  tasks 4 and 8 +0.080 [+0.020, +0.150], p 0.039 (all task 8).
- Round 1 cascader_hist vs X2: 379 vs 419, -0.080 [-0.116, -0.044], p 7.9e-5.

Seed replicate (base 1), live 18:56:31-21:39:54Z (9,803 s), 500 episodes, 0 transport retries [V]:
- base 1 vs base 0: 428 vs 428, +0.000 [-0.030, +0.028], discordant 28/28, p 1.
- base 1 vs X-VLA within the limit: 428 vs 408, +0.040 [+0.008, +0.074], discordant 48/28, McNemar p 0.029,
  sign-flip p 0.12 (base 0: +0.040, p 0.013, sign-flip 0.0625).
- base 1 vs round 1: 428 vs 379, +0.098 [+0.064, +0.132], discordant 72/23, p 4.8e-7, sign-flip p 0.033.
- Usage, base 1 vs base 0: π0.5 share 0.270 vs 0.202, time-limit endings 59 vs 57. Per task (successes / cuts /
  π0.5 share / λ): t0 40/2/.35/.005 vs 37/2/.18/.014; t1 41/9/.92/-.047 vs 39/11/.91/-.007; t2 47/3/.16/.026 vs
  46/4/.28/.009; t3 47/3/0/.107 vs 47/3/0/.126; t4 38/12/.38/.048 vs 34/16/0/never; t5 44/6/.01/.057 vs
  47/3/.23/.011; t6 36/14/.07/.162 vs 37/13/.03/.215; t7 46/4/.32/.074 vs 46/4/.36/.027; t8 43/2/.14/.039 vs
  46/0/.07/.071; t9 46/4/.40/.034 vs 49/1/.14/.039.

Reading [A]:
- The 428 replicates under a second training seed (same total, discordant pairs balanced), although per-task
  escalation volumes differ a lot between the two seeds (fold 4 escalates in one and not the other). The DAgger
  retraining's live gain over round 1 (+0.098 both seeds) and over X-VLA alone (+0.040 both seeds; McNemar
  p 0.013 and 0.029, task sign-flip p 0.06 and 0.12) is therefore not a single-seed accident.
- What it is not: better targeting. Random escalation at the base-0 decider's per-task rates (X2) reaches 419,
  within +0.018 of it, and offline the benefit ranking does not improve. The most economical account is that the
  retrained deciders escalate less, and in particular stop the heavy escalation that round 1's folds did on tasks
  where π0.5 time cost cut episodes (round 1 task 2: 25 cuts, π0.5 share 0.56; after DAgger 3-4 cuts).
- Limits: exploratory and outside the pre-registered plan; several live comparisons with no multiplicity
  correction; the task-level sign-flip test, which treats tasks as the units, is not significant for either seed
  against X-VLA.
