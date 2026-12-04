# π0.5 batch-4 invariance failure on the DGX Spark: diagnosis (2026-11-25)

> Copied from the working notes on 2026-12-01 for the submission. Machine paths are written as `$SPARK_WORK/...` (the Spark's working folder); nothing else was changed.

Labels: [run] verified by running on the Spark; [code] read in code; [src] stated in a source (named); [assume];
[unknown]. Nothing in the repo was changed and nothing was committed. Scripts and outputs are on the Spark in
`$SPARK_WORK/vlar-data/pi05-batch4-debug/` (probe1.py, probe2.py, probe2b.py, probe3.py, run.sh, out/).

GPU sharing: the GPU was idle when checked; the Phase 0 reproduction (step 620, π0.5 parity) started about 30
seconds before the first probe and ran throughout [run]. Bit comparisons are unaffected; every timing below is
contended and needs a clean re-measure.

## Cause

At `max_batch` 4 a request's π0.5 output depends on its **row position** in the batch, not on its batch-mates.
The source is cuBLAS's half-precision matrix multiply on the GB10: for small row counts it uses a kernel that
computes alternate groups of rows with different rounding. It is deterministic, not a harness bug, and not
cross-row leakage.

Evidence:
1. Position, not companions [run]. A batch of n identical copies of one request gives n different output rows at
   n = 2, 3, 4, 5, 6 and identical rows at n = 1, 7, 8, 12, 16 (requests a and b of the step 210 test; every repeat
   bit-identical). In five mixed batches at n = 4, every row is bit-identical to the same request at the same
   position in a batch of copies of itself; at n = 8 every row equals position 0. The step 210 log fits: every
   passing check has the request at position 0, every failing one at position 1 or 2 [src: step 210 log].
2. Inputs identical [run]. With hooks on every module (4,087 entries, Miguel's tracer extended to compare rows), the
   1,370 entries before the first difference all have identical rows: the three images, noise, tokens, masks,
   prefix embeddings, all 36 cached key/value tensors, the whole vision tower (993) and language model (237).
3. First difference [run]. The action expert's `layers.5.self_attn.k_proj`, a bias-free Linear, bfloat16, input
   `[4, 50, 1024]` (200 rows), output 256: identical input rows, one row off by one bfloat16 unit (7.6e-6). Four
   more `k_proj`/`v_proj` flips follow, then the differences spread through attention and 10 denoising steps. At
   n = 8, 0 of 4,087 entries differ.
4. The multiply alone, no model [run]. `F.linear` on M rows that repeat, with the checkpoint's own `k_proj` weights
   and random inputs: rows differ at M = 120 to 320 (n = 3 to 6), never at M = 350 to 800 (n = 7 to 16). With all
   rows identical at M = 200, the rows that differ are 8-23, 40-55, 72-87 and so on (stripes); at M = 400, none in
   300 trials. The expert's MLP down projection (4096 to 1024) is affected at n = 2 to 3. Union: n = 2 to 6, exactly
   the full-model result. `q_proj`, `o_proj`, MLP up: clean at n = 1 to 16. Language-model shapes (968 rows per
   request): clean at n = 1 to 8.
5. Half precision only [run]. float16 shows the same; every expert shape in float32 is clean with TF32 on and off;
   the whole model in float32 gives identical rows at n = 4 on 30 of 30 requests. X-VLA runs in float32 [code:
   `xvla_server.py`], which fits its passing at the same geometry.
6. Documented behaviour [src: NVIDIA cuBLAS 13.5 documentation, sections 2.1.4 and 3.1.5]. cuBLAS only guarantees
   the same bits for the same call on the same architecture; by default matmul results "may depend on the problem
   shape". Why the L4 passes at 4: other architecture, other kernel choice [assume; the L4 pass itself is src:
   HARNESS.md and the task brief].

## Is it acceptable? (20 real decision points, 2 per task, the amendment 37 set; 10 random-image requests) [run]

| Quantity (un-normalised actions) | Real points | Random |
| --- | --- | --- |
| n = 4, largest gap between any two positions, executed actions (first 10) | median 0.0018, max 0.0029 | max 0.0046 |
| same, all 50 actions | median 0.0029, p90 0.0036, max 0.075 | max 0.0046 |
| n = 4 position 0 vs batch of one, executed (amendment 37 limit 0.05) | max 0.0027 | max 0.011 |
| n = 4 any position vs batch of one, all 50 within 0.05 (amendment 37: 90%) | 19 of 20 | 10 of 10 |
| bfloat16 batch of one vs float32 (TF32 off), executed | median 0.0025, max 0.0045 | max 0.018 |
| bfloat16 n = 4 worst position vs float32, executed | median 0.0032, max 0.0054 | max 0.018 |
| gripper sign changes between positions | 0 of 20 | 0 of 10 |
| rows identical at n = 7 and at n = 8 | 20 of 20 | 10 of 10 |

- The position effect on executed actions is about 17 times under amendment 37's 0.05 and smaller than π0.5's own
  bfloat16-vs-float32 gap.
- The one outlier (task 2, reset point): a gripper value at step 49 of 50 (never executed) differs by 0.075 between
  positions. There the batch of one itself is 1.7 away from float32 and from every padded result, so the point is on
  a knife edge of the kind amendment 37 describes [run; src: SPEC amendment 37].
- Amendment 37's own check (padded vs batch of one) passes at n = 4 from every position.

## Options

1. **Deterministic settings: none found** [run]. No effect: `allow_bf16_reduced_precision_reduction=False`, the
   fp16 flag, TF32 off, deterministic mode off. The cuBLASLt backend and `CUBLAS_WORKSPACE_CONFIG=:16:8` only move
   the range (150 rows clean, 200 to 300 still affected); cuBLASLt costs about 2.3x on the op. NVIDIA's experimental
   batch-invariance mode is not in the image's cuBLAS 13.1.0.3 (string absent from both libraries) [run] and is
   documented for compute capability 10.x only [src: same documentation]; the GB10 reports 12.1 [run].
2. **Another geometry (7, 8, 12 or 16 are position-clean)** [run: 32 requests at 7 and 8, 2 at 12 and 16; step 050
   passed at 8, src: stage 2 note]. Blocked ops-side: the worker refuses unless both servers report the calibrated
   `max_batch` [code: `vm_worker.expected_servers`], and the geometry is write-once (amendment 35). Needs from Miguel:
   a SPEC amendment plus a Spark evaluation calibration (8/40) accepted outside the frozen lineage. No latency
   recalibration (the clock charges unpadded calls, amendment 25). Cost: a lone request pays for 8 rows (3.2 s
   against 1.6 s at 4, contended). cuBLAS gives no guarantee here, so 8 is clean by measurement only.
3. **Serialise π0.5 during evaluation (recommended).** A request alone in its batch is padded with copies of itself
   and read at position 0, so its result is bit-identical on every repeat and independent of timing [run]. No
   harness change, no calibration change. Needs an ops-side gate under `ops/spark/` that keeps one π0.5 `/act` in
   flight at a time (for example a small forwarding proxy with a lock; not built). Needs from Miguel: only a
   recorded platform exception, since the π0.5 row of step 210 still fails on the Spark as written. Cost: one
   4-row model call per request, 1.6 s median contended (0.87 s best), against 0.40 s per request when four share a
   batch and 0.58 s for an unpadded single row. Rows scale almost linearly on the GB10 (0.58, 0.77, 1.6, 3.2 s for
   1, 2, 4, 8 rows, contended), so batching π0.5 buys little here anyway.
4. **Accept as numerical noise.** Defensible on size (table above), and the Spark already has statistical rather
   than exact replay because of MSAA [src: task brief, stage 1 note]. But evaluation results would then depend on
   request timing at the rounding level, with rare far-ahead knife-edge cases. Needs from Miguel: a SPEC amendment
   relaxing amendment 24's position clause to a tolerance on the Spark. No recalibration.

**Recommendation:** option 3, with the option 4 numbers as the stated bound if a request ever does share a batch.
Option 2 only if π0.5 throughput in evaluation turns out to matter, which is [unknown] until the escalation load
is known.

## Not done / open
- Timings are contended; re-measure 1, 4 and 8 rows with the GPU free.
- The L4 was not probed; whether it has striped kernels at other sizes is [unknown].
- Clean batch sizes rest on measurement with this image's cuBLAS 13.1.0.3 and driver 580.178.04; a library or
  driver change could move the ranges [assume].
- The serialising gate is a proposal; it has not been written or tested.

## Cost of option 3, measured on an idle GPU (2026-11-25, 17:14 to 19:26 UTC)

Setup [run]: prototype gate `gate/gate.py` (a forwarding proxy, Python standard library, outside the repo) in front
of my own server containers at the calibrated geometry (4/20, the unit files' commands, other names and ports).
Scripts and outputs: `$SPARK_WORK/vlar-data/pi05-batch4-debug/gate/` and `out/gatebench/` (summary.md, summary.json);
a one-episode smoke pass is in `out/gatebench-smoke/`. The run started only after the reproduction had ended, with
no other container and six GPU utilisation samples under 5%. The watch log lists "foreign" containers, but
`docker events` shows they were this run's own unnamed helper containers (latency client, replay); none during the
load phases. Nothing installed, no tracked file changed, no commit.

### 1. Latency at `max_batch` 4, π0.5 alone on the GPU [run]
`PI05Client.act` wall time on captured reset observations of the ten tasks (the recipe of `step2.capture` and
`step2.latency`), 30 calls per client after 5 warm-ups, closed loop.

| Path | Clients | Per-request median / p90 (s) | Per-batch (server) median / p90 (s) | Batches formed | Requests/s |
| --- | --- | --- | --- | --- | --- |
| direct | 1 (lone, padded with copies) | 0.854 / 0.861 | 0.824 / 0.828 | all of 1 | 1.17 |
| direct | 2 | 1.654 / 1.659 | 0.827 / 0.831 | all of 1 | 1.19 |
| direct | 3 | 1.662 / 1.667 | 0.831 / 0.836 | 1 and 2 | 1.78 |
| direct | 4 | 1.663 / 1.670 | 0.833 / 0.836 | 1 and 3 | 2.37 |
| direct | 8 | 1.677 / 1.688 | 0.839 / 0.843 | 4 (237 of 240) | 4.62 |
| proxy, pass mode | 1 | 0.899 / 0.902 | 0.828 / 0.830 | all of 1 | 1.11 |
| gate | 1 | 0.899 / 0.902 | 0.827 / 0.830 | all of 1 | 1.11 |
| gate | 4 | 3.406 / 3.416 | 0.828 / 0.830 | all of 1 | 1.15 |
| gate | 8 | 6.813 / 6.826 | 0.828 / 0.831 | all of 1 | 1.14 |

- A batch costs the same 0.83 s whether it holds 1, 2, 3 or 4 real requests (always 4 rows). Shared by four, that
  is 0.21 s of GPU time per request against 0.83 s alone.
- In a closed loop the batcher does not fill batches until clients outnumber the batch: 2 clients alternate in
  batches of 1, 4 clients form 1 + 3. A request waits for the batch in flight, so per-request latency is about two
  batch times as soon as there is more than one client.
- π0.5 capacity at saturation: 4.6 requests/s without the gate, 1.14 with it (4 times less).
- The prototype proxy itself adds 0.045 s per request (in both arms of the load test).

### 2. Evaluation-like load, 8 workers [run]
The harness's own `collect.Runner`, routed episodes, phase `explore` (escalate with probability p at each decision
point while the budget allows; p = 1.0 is "always while budget lasts"), profile `router`, record off, tasks 0 to 9,
private rollout seeds, the same 32 episodes in every setting (4 per worker; finished workers kept running unmeasured
filler episodes so every measured episode ran under full load). Both arms go through the proxy. Episodes per hour =
8 x 3600 / mean episode wall time (simulator builds excluded). Queue wait = response time minus the server's own
model and post-processing time for the request's batch.

| p | Steps under π0.5 | Gate | Episodes/h | Episode mean (s) | π0.5 calls/episode | Queue wait median / p90 (s) | Worker time waiting | Batch sizes seen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 10% | off | 314 | 91.7 | 2.9 | 0.04 / 1.38 | 1.2% | 100 x 1, 8 x 2 |
| 0.1 | 10% | on | 305 | 94.5 | 2.9 | 0.04 / 1.60 | 1.4% | all 1 |
| 0.3 | 31% | off | 203 | 141.6 | 9.1 | 0.60 / 1.97 | 5.2% | 239 x 1, 72 x 2, 27 x 3, 16 x 4 |
| 0.3 | 31% | on | 179 | 160.7 | 9.1 | 1.98 / 4.55 | 11.5% | all 1 |
| 1.0 | 90% | off | 158 | 182.5 | 24.4 | 0.99 / 2.00 | 14.1% | 95 x 1, 265 x 2, 327 x 3, 128 x 4 |
| 1.0 | 90% | on | 78 | 371.0 | 24.1 | 9.10 / 10.20 | 59.0% | all 1 |

Under this load a π0.5 batch takes about 1.9 s instead of 0.83 s, because X-VLA and rendering share the GPU.

### 3. Bit-for-bit check [run]
Every request of the three gated runs, re-sent alone afterwards (padded with copies of itself, position 0): 108 of
108, 353 of 353 and 811 of 811 bit-identical to what it got under load (1,272 of 1,272). "Alone" here means alone in
its batch at `max_batch` 4; against the unpadded reference path only amendment 37's tolerance applies. Without the
gate, first 300 requests of the p = 1.0 run: 136 identical, 164 different; identical were 36 of 36 from batches of 1,
46 of 92 from batches of 2, 44 of 132 from batches of 3, 10 of 40 from batches of 4 (the position-0 share each
time). Differences: executed actions at most 0.0038; all 50 actions median 0.0022, one far-ahead value 1.39.

### 4. Cost for one evaluation set of 500 episodes per method [run, extrapolated from 32 episodes per setting]

| Steps under π0.5 | Hours without gate | Hours with gate | Extra hours | Slowdown |
| --- | --- | --- | --- | --- |
| 10% (p = 0.1) | 1.59 | 1.64 | 0.05 | 1.03x |
| 31% (p = 0.3) | 2.46 | 2.79 | 0.33 | 1.14x |
| 90% (p = 1.0, budget never binding) | 3.17 | 6.44 | 3.27 | 2.03x |

**Verdict.** Serialising is close to free for methods that escalate sparingly (about 3 minutes extra per 500 episodes
at 10% of steps, inside the noise of 32 episodes) and modest at about 30% (20 minutes, 14% slower). It doubles the
wall time of a method that escalates at nearly every decision (3.3 extra hours per 500 episodes), because the gate
cuts π0.5 capacity fourfold and 59% of worker time becomes queueing. The gate does what it is for: every gated
result equals its alone result bit for bit, and without it over half of the results at p = 1.0 differ. Option 3
stays the recommendation; for π0.5-heavy baselines, budget the doubled time (or run fewer workers, which lowers the
queue but not the total π0.5 work).

Limits: 32 measured episodes per setting, one run each, so the 3% at p = 0.1 is not resolved from zero [run];
scripted episodes run without the live time limit and with profile `router`, so real evaluation episodes may be
shorter and cascader profiles add X-VLA load [assume]; the escalation rates of the real methods are [unknown];
the prototype proxy's 0.045 s per request is included in both arms.

Kept evidence [run]: the 2,550 spooled request payloads (`load-*/spool/*.req`, 2.5 GB) were deleted on 2026-11-25
with approval; `out/gatebench/` is now 37 MB. Still there: `summary.md`, `summary.json`, `bench.log`, both server
logs, `latency/` (results, logs, the ten captured requests), and per setting the gate log (`gate.jsonl`), per-episode
results, worker logs, run records, the replay results (`verify.json`, `verify.log`) and the result each request got
under load (`spool/*.act`). The replay itself can no longer be repeated on those exact requests; a new run would
regenerate them.
