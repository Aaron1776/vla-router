# Label collection on two machines: review of the split plan (2026-11-24)

Analysis only. Nothing was run on a GPU, no tracked file was changed, nothing was committed or sent.

## How claims are labelled

- **[V]** verified by a read-only command I ran (git fetch, git show, grep, local arithmetic).
- **[S: file:line]** stated in a source. `H:` means the file on `origin/harness-v1` at commit `2107a04` (fetched
  2026-11-24). `notes:` means the shared notes folder.
- **[A]** assumption or estimate of mine. **[U]** unknown.

## Three facts that change the question

1. **Label collection is paused, not about to start.** The pilot's stop rule fired: 0 of 59 failed-parent points
   are positive under `cascader_full`, the rule says stop before Phase 1 and re-plan, the VM is terminated, and the
   re-plan is pending [S: H:docs/PILOT-REPORT-2026-11-25.md:9-20; H:docs/HANDOFF.md:11-42]. This conflicts with
   "Miguel is about to start". Which is current is [U]: ask him first.
2. **Labels are the binding shortage.** At measured prices the label money buys about 131 points per task, or 154
   with the DAgger round dropped; the projections that would pass under the `router` profile need 194 or 227
   [S: H:docs/PILOT-REPORT-2026-11-25.md:40-44, 77-80]. Free Spark capacity addresses exactly this.
3. **L4 snapshots probably do not restore on the Spark.** The harness's `restore` refused VM snapshots on the Mac
   "because the compiled model differs" [S: H:docs/HANDOFF.md:1005]; the check is the model digest in
   `H:src/vlar_harness/sim/state.py:229-230`. Whether the Spark (Linux, aarch64) matches the L4 is [U]; I expect
   not [A].

## Recommendation

**Do not split by task. Keep the L4 plan whole on all 10 tasks and make the Spark purely additive, on all 10 tasks.**

1. **L4 (unchanged role):** all parents that later phases depend on (the existing 500 base rollouts, exploration,
   DAgger rollouts, evaluation trunks), its budgeted branch labels spread over all 10 tasks, and all evaluation.
   If the Spark delivers nothing, the project is exactly where it is today.
2. **Spark (additive):** extra labelled decision points on every task, kept in a separate dataset tree, tagged
   with the platform, never claimed to replay. Which parents it labels depends on one 10-minute check with no GPU
   (risk 1 below):
   - **Variant A, if an L4 snapshot restores on the Spark:** the Spark runs branch jobs on L4-made snapshots.
     Points are assigned to machines at random within each (task, parent outcome) stratum. This contradicts your
     rule "no snapshot restored on another machine", on purpose: it turns the machine into a randomized factor
     that can be estimated, and needs no Spark parents.
   - **Variant B, if it does not (more likely):** the Spark makes its own base family for all 10 tasks and all 50
     initial states with the same seeds as the L4's, then labels points from its own parents, chosen with a
     different sampling seed. Whole families per machine, as you proposed, but crossed with task.
3. **Gate before any Spark label counts:** in B, the Spark's 500 base episodes paired against the L4's 500, the
   same exact McNemar comparison Miguel used for parity (398 against 405, p = 0.47 [S: H:docs/HANDOFF.md:973-976]);
   in A, a paired re-run of the pilot's 1,221 L4 branch runs. Either detects a shift of about 3 to 5 points; your
   20 to 30 episode overlap detects only about 19 or more [V, arithmetic; A for the 14% discordant share, taken
   from the L4-against-reference comparison].
4. **Report the headline twice:** deciders trained with and without the Spark points. Training is small and runs
   locally [S: H:docs/SPEC.md:134], so this costs hours and makes the Spark data impossible to hide behind.
5. **Go or no-go by date:** if the Spark is not collecting gated labels by the end of day 4 from today, drop it.

Why not by task, in one line: it puts 7 of 10 tasks, and about 80% of the failed parents that produce the positive
labels, on an unfinished port with no fallback, and makes any machine effect indistinguishable from a task effect.

## 1. Is splitting by task sound?

**Confounding.** With tasks 2, 3, 8 on the L4 and the rest on the Spark, under the folds of
`H:src/vlar_train/folds.py:14-15` [V, computed]:

| folds | test task made on | validation task made on | L4 tasks among the 8 training tasks |
|---|---|---|---|
| 0, 4, 5, 6, 9 | Spark | Spark | 3 |
| 1, 7 | Spark | L4 | 2 |
| 3, 8 | L4 | Spark | 2 |
| 2 | L4 | L4 | 1 |

- Evaluation is live on the L4 for every fold [S: H:docs/SPEC.md:146], so test labels never enter results. The
  router-against-cascader comparison is paired within a fold on identical data, so a machine effect cannot favour
  one decider to first order [A]. It can lower both, and it can differ if the cascader's extra inputs (samples,
  spread) are more machine-sensitive than the router's features [U].
- What is lost: every training fold is 62% to 88% Spark data, 7 of 10 folds pick their threshold and stopping epoch
  on Spark labels, and no analysis can separate "machine" from "tasks 2, 3, 8". An overlap check is the only
  evidence, and at 20 to 30 episodes it is weak.
- The split is not random. Tasks 2, 3, 8 hold 20 of the L4's 102 failed base episodes
  [S: H:docs/HANDOFF.md:975-976; V, arithmetic]. Failed parents are where positives come from (pooled rate 0.22
  against 0.04 for successful parents under `router` [S: H:docs/PILOT-REPORT-2026-11-25.md:14, 43]). So about 80%
  of the label signal would come from the unverified machine.
- Critical path: fold training needs 8 tasks. If the Spark slips or fails its gate, 7 tasks have no labels and the
  L4 budget was spent on 3.
- Fix: cross machine with task. Nothing repairs a by-task split after the fact.

**Alternatives compared.**

| split | machine vs task | needs cross-machine restore | Spark on critical path | main cost |
|---|---|---|---|---|
| by task (your proposal) | fully confounded | no | yes | above |
| by initial state, whole families | crossed | no | partly: half the states of every task | the L4's existing base rollouts for the Spark's states go unused, or ids collide (question 2) |
| **B: Spark's own base family, all tasks, extra points** | crossed | no | **no** | about 6 to 9 Spark hours for the base family [A, question 3] |
| **A: random points of L4 parents** | crossed and randomized | yes | **no** | snapshot transfer; a harness check must pass |
| extra branch seeds on L4 points | crossed | yes | no | buys less than points (question 5) |
| Spark only for later rounds (DAgger labels) | crossed | yes (DAgger parents are L4 runs) | no | only possible under A; arrives latest |

Recommended: A if the restore check passes, otherwise B. Both keep whole families per machine in the sense that
matters (no label mixes machines inside one branch run), and both keep your "one shared configuration" and
"evaluation on one machine" points, which are right.

## 2. What breaks in Miguel's code with two platforms

No record carries a platform today: `provenance.py`, `config.py`, `dataset.py`, `manifest.py`, `vm_worker.py` and
the datacard contain no platform, machine or architecture field [V, grep]. The image digests are the only proxy.
The `runs` table schema is fixed [S: H:src/vlar_ops/manifest.py:214-215], and the provenance header is harness
code inside the frozen source digest [S: H:src/vlar_harness/provenance.py:97-104, 167], so a platform tag has to
go into the result marker's `meta`, written by ops code [S: H:src/vlar_ops/vm_worker.py:286-289], and be joined to
rows through `job_id`.

What stops a Spark worker or a merged dataset, in order:

| # | check | where | effect on the Spark |
|---|---|---|---|
| 1 | frozen images | `vm_worker.image_check` [S: H:src/vlar_ops/vm_worker.py:145-156, 254]; `freezesupp.check_running` [S: H:src/vlar_ops/freezesupp.py:107-116] | aarch64 images have other digests: the worker refuses to start |
| 2 | golden-set pass for this boot | [S: H:src/vlar_ops/vm_worker.py:257-262]; bit-for-bit compare [S: H:src/vlar_ops/golden.py:106-122] | the L4's golden trajectories will not match on another GPU [A, near certain]; no pass, no worker |
| 3 | manifest: one set of image digests, equal to the frozen ones | [S: H:src/vlar_ops/manifest.py:52, 158-159, 180-182] | a merged tree is refused |
| 4 | manifest: every frozen-harness record has a golden pass | [S: H:src/vlar_ops/manifest.py:305-308] | Spark records refused without one |
| 5 | server geometry and deterministic flags | [S: H:src/vlar_ops/vm_worker.py:93-100, 112-132] | servers must run the L4's geometry, batch 4 and 20 sample rows [S: H:docs/HANDOFF.md:1040]; the Spark was measured at batch 1 only [S: notes:spark-port-stage1.md:28] |
| 6 | snapshot restore: compiled-model digest | [S: H:src/vlar_harness/sim/state.py:229-230] | decides variant A or B |
| 7 | ids | episode ids `base/t{t}/i{i}` [S: H:src/vlar_ops/plan.py:111]; job ids hash subject, kind, seed [S: H:src/vlar_ops/plan.py:30-31] | a Spark base family has the same ids as the L4's: it must live in its own tree, with ids prefixed at load time |

What does not break: the source, config and calibration digests are file hashes, so identical files pass
`verify_freeze` on any machine [S: H:src/vlar_harness/provenance.py:49-54, 155-187]. The simulated clock and time
limits come from the calibration file, not from the Spark's real speed [S: H:docs/SPEC.md:63-65], so one shared
calibration file is correct. A local queue and local storage already exist [S: H:src/vlar_ops/storage.py:40, 176;
H:src/vlar_ops/queue.py:48-49], so the Spark needs no bucket access and no step runner to run `vlar-ops worker`.

**Minimal change (about 1 day of coding plus tests [A]), all ops or training code, no harness change:**

- Checks 1 and 2: a Spark-side ops patch that accepts a named second image set and the Spark's own golden set.
  In variant B the existing `golden select` works unchanged on Spark base runs [S: H:src/vlar_ops/golden.py:46-58].
  About 3 to 5 hours [A]. Ops changes after the freeze are allowed as provenance if the data digest is unchanged
  [S: H:docs/SPEC.md:350-352]; that these functions are outside the data digest is [A].
- Platform tag in marker `meta`: about 1 hour [A].
- Checks 3 and 4: no change. Keep the Spark tree separate and build its manifest without `--freeze`, which only
  warns [S: H:src/vlar_ops/manifest.py:142-144, 177-179]. The two trees meet only in training.
- Training loader: read two roots, prefix ids, carry a platform column, weights per the combined selection. About
  2 to 4 hours [A]; `vlar_train` is not frozen harness code [S: H:docs/SPEC.md:350-352, consumption code].
- Variant B only: the setup count per episode (risk 4). Miguel already owes this code before Phase 1
  [S: H:docs/SPEC.md:389, part 2].

**Nice to have (about 2 to 3 days [A]):** a freeze record with per-platform image sets and golden sets; a manifest
that applies its barriers per platform and merges into one `dataset-v1`; a datacard section; platform assignment
inside `branchplan.py`, which changes the branch data digest [S: H:src/vlar_ops/branchplan.py:1-3]; for variant A,
Spark points with no parent seed (hard-coded today, [S: H:src/vlar_ops/branchplan.py:196]).

## 3. Is the repeat test enough to assign tasks?

No, and no affordable test would be.

- Per task the evidence is 3 states, 2 independent pairs each. Zero divergences in 6 pairs leaves a 95% upper
  bound of 39% per pair; pooled over the 9 tasks other than task 8 (0 of 54) it is 5.4% [V, arithmetic on
  S: notes:msaa-determinism-second-opinion.md:148-153].
- Flicker is a renderer property, not a task property: differing image digests already appeared in tasks 2 and 3
  without an action change [S: notes:msaa-determinism-second-opinion.md:159-161]. A task is only "clean so far".
- Not covered: π0.5 segments, branches, measurement calls on [S: same file:171]. π0.5 can flip a far-ahead gripper
  value from a 2^-20 change in one pixel on a knife-edge request [S: H:docs/HARNESS.md:522-523]; whether a
  one-level flicker survives the resize to 224 px is [U].
- The task 8 episodes were set up in fresh processes [S: same notes file:144-145]. Task 8's stove position depends
  on how many episodes of the task the simulator had loaded, by up to 9.1 mm [S: H:docs/HARNESS.md:935-937]. So
  those runs were probably not Miguel's scenes for the same initial states [A].

**Cheapest check that would support a task assignment** (if you still want one):

| part | runs | Spark GPU time, one worker [A] |
|---|---|---|
| all 50 states of all 10 tasks, base style, record off, 2 fresh-process runs each | 1,000 | about 3.4 h (312 mean steps [S: H:docs/HANDOFF.md:1030] at 0.039 s per step [S: notes:spark-port-stage1.md:30, 245 steps in 9.6 s]) |
| 5 states per task re-run with record full, to get snapshots | 50 | about 0.7 h |
| from 5 points per task: b2 and b4, each run twice | 200 | about 0.9 h |

About 5 hours on one worker, perhaps 2 with four [A]. Zero divergences in a task's 50 pairs bounds its rate at 5.8%;
1% would need 300 pairs per task [V, arithmetic]. Even a passing task can still diverge in production, so its
golden check can fail at random and amendment 56's screened re-runs would stop on the first difference
[S: H:docs/SPEC.md:374, part 4].

**Better use of the same hours:** stop asking "which tasks are exact" and ask "are Spark labels exchangeable with
L4 labels". That is the gate in the recommendation. Stock MSAA noise then counts as one more source of rollout
randomness: it removes replayability on the Spark, not label validity [A]. That is consistent with your rejecting
MSAA-off and the jittered modes, which change the images more than the flicker does.

## 4. Timing

- Phase 1 at the L4's budget is about 28 VM hours, and all labels about 43 [A, derived: $13.40 and $20.11 at
  $0.0121 per 92.6 VM-seconds, S: H:docs/PILOT-REPORT-2026-11-25.md:77-80; H:docs/SPEC.md:385]. "About a day" is
  consistent, once the re-plan is settled.
- The Spark's advantage is smaller than the headline numbers suggest. Full-record rollouts are bound by X-VLA
  `/sample`, at least 92% of GPU work on the L4 [S: H:docs/HANDOFF.md:1040-1043]. X-VLA costs 0.28 s per sample row
  on the L4 [S: same] and about 0.24 s on the Spark [A, from 1.214 s for K = 5, S: notes:spark-port-stage1.md:29].
  The 7x simulator speed applies to about 5% of the time [S: H:docs/HANDOFF.md:1036-1039]. Only π0.5 is clearly
  faster (0.31 s against 0.80 s). Expect 1 to 1.5 L4-equivalents on branch labels [A]; throughput at the L4's
  batch geometry on the GB10 is [U].
- Even so: one Spark day is roughly 950 to 1,350 labelled points [A: 64 to 89 s per point of 8 runs], against
  about 1,310 to 1,540 points that all the L4 label money buys [S: H:docs/PILOT-REPORT-2026-11-25.md:79]. Two
  gated Spark days would about double the label set.
- **Latest useful point.** Spark points of the Phase 1 kind can join any retraining, because training is cheap.
  The last retraining is the one before the evaluation block, which runs after the DAgger round
  [S: H:docs/SPEC.md:385, part 1]. Counting back from the deadline D [A]: report 1 day, evaluation block 1.5 to 2
  days (about $15 of VM [S: H:docs/SPEC.md:385, part 4]), so Spark labels close at about D minus 4. With D at 7 to
  10 days, the Spark must be collecting by day 2 to 5. A 2 to 4 day stage 2 fits only the longer horizon.
- So: worth it only as an additive share with a hard cut-off, and only with a reduced stage 2. Since Spark data
  will not claim exact replay, the port needs: servers at the L4 geometry, the ops patch of question 2, a local
  queue, and the gate. The batch-invariance tests on the GB10 become evidence to collect in an hour, not a
  blocker [A]. My estimate for this reduced port is 1.5 to 2 days [A].

## 5. Label scale and what extra capacity buys

- Pool: about 31.5 decision points per base episode, so about 15,700 in 500 episodes [S: H:docs/HANDOFF.md:1030;
  notes:cascader-design-handover.md:10], and the same again from exploration.
- Plan at measured prices: about 131 points per task with the DAgger round, 154 without
  [S: H:docs/PILOT-REPORT-2026-11-25.md:77-80], so about 1,310 to 1,540 points over Phase 1 and DAgger, roughly 4%
  to 5% of the pool [V, arithmetic]. With b3 dropped and 3 seeds, a base point is 8 branch runs (the parent is
  seed 1 of b1) and an exploration point 9 [S: H:src/vlar_ops/branchplan.py:196-213; H:docs/SPEC.md:375, part 2]:
  about 10,500 to 13,900 runs [V, arithmetic].
- Noise from 3 seeds: a label takes values 0, 1/3, 2/3, 1 [S: H:src/vlar_harness/labels.py:110-114]. At a point
  with no true gain and success probability 0.5, the estimated gain p2 minus p1 has a standard deviation of 0.41
  and reaches the "positive" threshold of 1/3 with probability 0.34; at a failed base parent, where b1's first
  seed is fixed at failure, 0.50 [V, exact binomial arithmetic]. Counts of positives are therefore inflated by
  noise wherever outcomes are uncertain. Six seeds give 0.29, ten give 0.22 [V].
- **Spend extra capacity on points first.** Training on fractional labels is unbiased at any seed count, and both
  the between-point and within-point error fall with more points [A, standard argument]. Unused snapshots are
  free. More points is also what the stop-rule thresholds count (20 positives per task, 100 per training fold
  [S: H:docs/SPEC.md:376]).
- **Then a small seed study:** about 100 points at 10 seeds (about 2,700 more runs, a few Spark hours [A]). It
  measures within-point variance and tells you how many of the pilot's "positives" are noise. That is worth more
  than raising every point to 4 or 5 seeds.
- Third: b3, dropped from Phase 1 for cost, on the Spark's points if your cascader uses the three-call head.

## 6. Risks and their cheapest checks

| # | risk | cheapest check |
|---|---|---|
| 1 | L4 snapshots do not restore on the Spark (decides A or B) | Miguel sends one snapshot per task; on the Spark, CPU only, compare `static_model_digest` of a fresh simulator with the snapshot's `model_static_digest`. Minutes, no GPU, no servers |
| 2 | Spark labels are shifted against the L4's | the gate: B, 500 paired base episodes, exact McNemar; A, the pilot's 1,221 runs repeated. Then compare branch success rates by stratum with the pilot table [S: H:docs/PILOT-REPORT-2026-11-25.md:27-30] |
| 3 | the Spark share delays or sinks the project | additive design; go or no-go at day 4; the L4 plan never waits for the Spark |
| 4 | scenes differ in tasks 3, 8, 9 through the setup count | Miguel exports the setup count of every base episode of those tasks (recoverable from the first snapshot [S: H:docs/HARNESS.md:944-946]); the Spark replays it; compare fixture positions before any GPU work |
| 5 | Spark golden check fails at random from flicker; the L4's set includes a task 8 point [S: H:docs/HANDOFF.md:922-923] | run the Spark's golden set 20 times once and record the pass rate; choose a retry rule before collecting, and write it down |
| 6 | results on the GB10 depend on batch-mates | run the existing batch-invariance tests on the GB10 at batch 4 and 20 rows [S: H:docs/HARNESS.md, "Platform rule" table]; about an hour [A]. A failure adds noise, not bias [A], but must be stated |
| 7 | records merged without a machine tag, or ids collide | separate tree, `platform` in every marker, ids prefixed at load; test: the loader refuses a row without a platform |
| 8 | near-duplicate points in B (same seeds on both machines give similar early trajectories [A]) | a different sampling seed on the Spark; bootstrap by (task, initial state) across machines |
| 9 | pre-DAgger and post-DAgger deciders see different amounts of Spark data, mixing two effects | fix one cut-off rule now (decision 4 below) |
| 10 | a Spark effect hides in the headline | train with and without Spark points; report both |
| 11 | transfer cost and access for snapshots or the calibration files | ask Miguel for sizes first; the bucket held 24.7 GB on 2026-11-24 [S: H:docs/HANDOFF.md:130]; egress price [U] |

## Questions for Miguel

1. Is Phase 1 about to start or paused for the re-plan? What did the re-plan decide: the stop rule's profile, b4,
   the DAgger round, exploration against base parents?
2. Would you accept Spark-made labels as a separate, tagged, non-replayable tree that joins only in training, with
   the headline reported with and without them?
3. Can you send one L4 snapshot per task, for the restore check of risk 1?
4. Can you share the frozen calibration files, the freeze record and its supplement, the ops source archives, the
   pilot's branch plan and its per-run outcomes?
5. For variant B: the setup count of every base episode of tasks 3, 8 and 9, and the rule you will propose for
   fresh-start runs.
6. Will an ops-only patch on the Spark (second image set, own golden set, platform in the marker) fit amendment 49,
   or do you want it as a logged amendment?
7. When is the last retraining before the evaluation block, so the Spark's cut-off can be set against it?
8. Does the other billing account's evaluation block depend on anything the Spark would change?

## Decisions you need to make

1. By task, or additive and crossed with task (recommended).
2. Whether "no snapshot restored on another machine" is a hard rule. If yes, variant B is the only option and the
   restore check is unnecessary.
3. Whether Spark data may be non-replayable (stock MSAA, flicker counted as rollout noise). If not, no task on the
   Spark qualifies with stock MSAA and the split should be dropped.
4. Which Spark points the pre-DAgger deciders may see: only those finished before Phase 2 training, or all of them
   through a retrain before the evaluation block.
5. The cut-off: the day by which the Spark must be collecting gated labels (suggested: end of day 4), and the gate's
   pass rule, written down before the gate runs.
6. Whether to spend port time on the reduced stage 2 now, or wait for Miguel's answers to questions 1 to 3 (they
   can change the answer within a day).
7. Extra Spark capacity after the gate: more points first, then the seed study, then b3 (recommended order).
