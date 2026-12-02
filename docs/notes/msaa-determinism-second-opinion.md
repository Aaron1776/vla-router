# MSAA determinism on the Spark: second opinion and a working option (2026-11-23)

> Copied from the working notes on 2026-12-01 for the submission. Machine paths are written as `$SPARK_WORK/...` (the Spark's working folder); nothing else was changed.

Labels: [run] verified by running on the Spark (PyPI stack, EGL, driver 580.178.04, GL renderer "NVIDIA GB10/PCIe");
[code] read in code; [assume] assumption; [unknown].

Nothing in any repo was changed, nothing committed. Everything is in `$SPARK_WORK/vlar-data/msaa-determinism/` on the Spark:
scripts `exp1_diagnose.py` to `exp5_anchor.py`, helpers `common.py`, `glx.py`, runner `run.sh`, the test-only patch
`aa/sitecustomize.py`, logs and images in `out/`. No installs, no downloads.

## 1. Diagnosis: confirmed in part, corrected in part
Test state: test_render_used's task 2 episode at step 30, agentview at 256 px, 300 renders per variant.

- Reproduced [run]: 4x MSAA gives 2 distinct images; pixel (71,182) reads 54 in about 91% of renders, 55 in the rest.
- It is NOT the resolve step [run]. One render read back 300 times gives 1 image. Reading the 4 raw samples of every
  pixel (multisample blit into a texture, one texelFetch pass per sample): each distinct set of raw samples maps to
  exactly one resolved image, and the raw samples themselves vary. At the flickering pixel samples 1 to 3 read 54 in
  276 renders and 55 in 24; sample 0 always reads 54. Averaging the samples on the CPU flickers the same way.
- Coverage is stable [run]: a segmentation render (geom id per raw sample) is identical in 300 of 300 renders; all 4
  samples of the pixel belong to one geom (id 74). So the colour computed for a sample varies, not which surface
  owns it.
- Ruled out [run]: readback timing or sync (glFinish before and after the resolve: no change), dithering (GL_DITHER
  off: no change), pixel-pack alignment (set to 1 in my own readback: same images), the blit filter (GL_LINEAR gives
  the same image and the same flicker), framebuffer reuse and uninitialised buffers (repeated readbacks of one
  render are identical; mjr_render clears before drawing [code, from memory of MuJoCo's source, not re-read]),
  multiple contexts (one context per process here).
- Forcing per-sample shading (GL_SAMPLE_SHADING) makes it much worse: 10 to 17 distinct images, 33 to 57 varying
  pixels. With 0 samples, and with 4 plain renders at shifted positions, everything repeats. So the unstable part is
  colour computation while multisampling is on. Why the driver or GPU does this is [unknown].
- Full episode [run]: with 4x MSAA two processes running the same 520-step episode differ at 3 of 208 decision-point
  images; the simulator test row failed 5 tests in my run (6 in the first session's).

## 2. Options tested (all [run] unless marked)
Distance columns are against the GB10's own 4x MSAA image, mean over 10 tasks' initial frames x 4 views
(agentview and wrist camera at 256 and 360 px). No L4 image is stored in the repo, so distance to the L4's actual
reference images is [unknown] for every option, including the Spark's own 4x MSAA.

| option | repeats? | mean abs diff (0-255) | pixels off by >4 | pixels off by >16 | cost |
|---|---|---|---|---|---|
| 4x MSAA (default) | no | 0 | 0 | 0 | 0.31 ms per 256 px image |
| MSAA off | yes | 1.08 | 4.6% | 2.1% | 0.28 ms |
| 2 samples | yes at the one state tested | 1.16 (task 2 state, agentview 256) | 5.1% | 2.3% | 0.32 ms |
| 8 samples | no | | | | |
| driver env vars: __GL_THREADED_OPTIMIZATIONS=0, __GL_SYNC_TO_VBLANK=0, __GL_YIELD=NOTHING, __GL_LOG_MAX_ANISO=0, __GL_FSAA_MODE=0 | no (no effect) | | | | |
| __GL_THREADED_OPTIMIZATIONS=1 | no, and it corrupts the images (mean diff 5.8 to 26.7) | | | | |
| other EGL devices: device 1 fails to initialise; device 2 is Mesa llvmpipe (CPU), same as OSMesa | yes | 7.1 to 39 (task 2 state) | 11% to 62% | 8% to 46% | 87 ms per image |
| supersampling 2x2, 3x3, 4x4 with integer box filter (task 2 state) | yes | 0.42 to 1.52, 0.40 to 1.40, 0.32 to 1.23 | 0.9% to 6.8% | 0.2% to 2.0% | 6, 10, 15 ms at 256 px |
| **jitter4**: 4 plain renders, each shifted to one of the driver's four 4x sample positions, integer average | **yes** | **0.30** | **1.0%** | **0.03%** | 1.3 to 2.3 ms per image |
| jitter4 anchored to a centre render (threshold 4) | yes | 0.18 | 1.0% | 0.03% | 5 renders; adds a tunable threshold |

The driver's 4x sample positions, read with glGetMultisamplefv [run]: (0.375,0.125), (0.875,0.375), (0.125,0.625),
(0.625,0.875).

jitter4 is real 4-sample anti-aliasing on the same sample positions as the driver's 4x MSAA. It differs from MSAA
because MSAA computes colour once per pixel and jitter4 computes it at each sample; about 38% of pixels differ by 1
level, 4.3% by more than 1, max 49.

## 3. Validation of jitter4 [run]
Test-only patch `aa/sitecustomize.py`, active only with VLAR_DIAG_AA=jitter4: builds every MuJoCo render context
with 0 samples and replaces robosuite's offscreen render with the 4 shifted renders.
- Simulator test row (the L4's stage A list): 105 passed, 3 skipped, twice in a row. The skips need live model
  servers. (A first run showed 3 failures caused by my patch caching an image on the simulator object, which the
  snapshot test's object walk flagged; fixed in the patch, not a render problem.)
- 300 of 300 identical at the task 2 state in all 4 views; 100 of 100 for every task's initial frame in all 4 views.
- The 520-step episode with all cameras every step (2,080 images): one digest across 2 separate processes and
  across 4 processes running at the same time.
- Speed: every-step rendering 135 steps/s with 4x MSAA, 84 to 90 with jitter4; 54 to 59 each with 4 processes at
  once. Under the config's default (render only at decision points, every 10th step) the cost is about 7 ms per
  decision point against 0.37 s for one X-VLA call.
- Not tested: more than one state for the 300-render check beyond the frames and episodes above; depth output
  (the patch refuses it; the harness does not use depth [code]).

### With both model servers on the GPU [run]
Servers as in stage 1 (X-VLA 3.7 GB, pi0.5 9.3 GB on the GPU, max_batch 1, sample rows 5; pi0.5 through the stage 1
launcher workaround). Load: the harness's own `step2.load()` called from Python for 300 s (264 X-VLA and 389 pi0.5
calls completed; GPU utilisation 88% to 92%; still running when the last episode ended).
- Scripted 520-step episode, all cameras every step, under that load: solo and 4 at once, all 5 give the same
  digest as the runs without servers (0 of 208 decision-point images differ).
- Real-model episodes through the production episode factory, task 0 init 0, jitter4: `xvla_only` (520 steps, 52
  rendered steps) and `pi05_only` (249 steps, success, 24 rendered steps), once with idle servers and once under
  the load. Every action and every image digest is identical between the two runs; results equal.
- Speed, scripted episode with all 4 cameras every step (steps/s), 4x MSAA against jitter4:
  servers loaded but idle 138 / 87; under full load, solo 50 / 16 (two runs each); under full load, 4 at once
  43 to 44 / 13 to 14 each. So contention alone slows 4x MSAA 2.8 times, and jitter4 is 3.2 times slower than
  4x MSAA under load (1.6 times when idle). Per rendered step (4 images) under load that is about 63 ms against
  20 ms; with the default of rendering only every 10th step, about 43 ms extra per decision point.
  [assume, untested] the extra cost is the 4 render-and-readback round trips per image, each waiting for the GPU;
  rendering the 4 passes side by side and reading back once might recover most of it.
- In the same runs all 7 episodes with 4x MSAA gave 7 different image digests; all 7 with jitter4 gave one.
- Limits: one task, two modes, batch size 1, no routed episodes with handoffs or branches, no batching of
  simultaneous requests from several workers (that is the servers' batch-invariance question, separate from rendering).

### Tiled variant, jitter4t: 4 passes side by side, one readback [run]
Same patch file, VLAR_DIAG_AA=jitter4t: the 4 shifted renders go into a 2x2 grid of viewports in a 720 x 720
offscreen buffer (set when the context is built), one mjr_readPixels, same integer average.
- Repeatable: 100 of 100 on all 40 task/view initial frames; the 520-step episode gives one digest in 8 runs
  (2 without servers, 2 solo under load, 4 at once under load). Simulator test row: 105 passed, 3 skipped.
- Speed (steps/s, all 4 cameras every step), 4x MSAA / jitter4 / jitter4t: no servers 130 / 85 / 88 to 89;
  full load solo 50 / 16 / 42 to 44; full load 4 at once 43 to 44 / 13 to 14 / 34 each. So the single readback
  recovers most of the cost under load: about 15% slower than 4x MSAA solo, about 22% with 4 at once.
- Its images are NOT bit-identical to jitter4's. Measured pixel by pixel [run]:
  - 40 initial frames (10 tasks x 4 views): 39 images differ, in 783 of 3,902,720 pixels (0.020%), about 20 per
    image, at most 52. 716 pixels differ by 1 level, 7 by 2, 60 by 5 to 56.
  - One trajectory rendered by every mode (the scripted episode's 520 actions recorded once and replayed open
    loop; physics digest identical in all four replays), 208 decision-point images: 186 differ, in 2,974 of
    20,294,144 pixels (0.015%), 16 per differing image, at most 46. 2,920 pixels differ by 1 level, 29 by 2 to 4,
    17 by 5 to 16, 8 by more than 16 (max 45). Mean absolute difference over all values 0.00008.
  - Against 4x MSAA on that same trajectory the two modes are equally far: mean abs diff 0.20037 (jitter4) and
    0.20038 (jitter4t); 24.0% of pixels differ, 89% of those by 1 level; 637 and 644 pixels by more than 16.
  - Cause: the viewport offset, not the buffer size. jitter4b (jitter4 with the 720 x 720 buffer) is bit-identical
    to jitter4 on all 248 images. Why an offset viewport changes a few pixels is [unknown]; [assume] rounding in
    the viewport transform moves a few edge samples.
- Method note: comparing closed-loop episodes across render modes is meaningless with the test suite's fake
  models, because they hash the exact image bytes into actions (tests/reference/episode_driver.py lines 38-43
  [code]); one differing pixel changes the trajectory. A first comparison made that mistake and was discarded.
- Consequence: jitter4 and jitter4t are two different render modes. Pick one before any data is collected and
  record it in the config hash; their data must not mix.

### Harness bug found on the way [run + code]
`vlar-ops step2 load` fails at once on any platform: `UnboundLocalError: cannot access local variable 'load'` at
`src/vlar_ops/step2.py` line 390. In `run()`, the `updates` branch assigns a local lambda named `load`, which
makes `load` a local name for the whole function and hides the module's `load()` function. Not reported to Miguel.

## 4. Recommendation
Use jitter4 on the Spark as a named render option of the harness (for example `antialias: msaa4 | jitter4`),
included in the config hash and provenance so data cannot mix.
- Needs from Miguel: a SPEC amendment for the option; the hook moved into the harness (about 40 lines, same logic
  as the patch); the Phase 0 determinism tests and the parity gate re-run on the Spark; the golden set recorded on
  the Spark. Any Spark run needs the parity gate anyway, because the Spark's images are not the L4's even with the
  same 4x MSAA setting [assume: different GPU; untested].
- L4: nothing changes if only one machine's data counts. The L4 keeps msaa4, its default.
- Tolerant image comparison in the tests instead: the tests would pass but the cause would remain. A 1-level
  difference in one pixel is a different model input; whether it changes an action is [unknown, not tested], but if
  it does, the trajectory diverges, a base rollout is no longer the exact seed 1 of its continue branch, restored
  snapshots stop being byte-identical, and the golden-set check either fails at random or needs a tolerance that
  can hide real drift.
- Residual risk: the cause inside the driver is unknown, so jitter4's repeatability is shown by the runs above, not
  proven. The golden-set check stays the guard.

## 5. Does stock 4x MSAA noise change episode outcomes? (2026-11-24) [run]
Setup: stock rendering (4x MSAA, no patch), real X-VLA server (max_batch 1), base-rollout style episodes: routed
mode, the scripted `base` policy (always "local"), rollout seed 1000000 + 100 * task + init, scene seed 142 + init,
520-step limit, no time limit, default rendering (decision points only). One difference from Miguel's base
rollouts: measurement recording off (`record="off"`), to fit the time box; the harness's own tests require
measurements not to change the trajectory [code], not re-checked here. 30 episodes (tasks 0-9, initial states
0, 1, 2), each run 4 times (A, B, E, F), every run in its own fresh process. Scripts `epi_base.py`,
`base_compare.py`, `base_four.py`; data in `out/base/`.

| | pairs A vs B | pairs E vs F | all 4 runs per episode |
|---|---|---|---|
| bit-identical actions, pose and outcome | 28 of 30 | 29 of 30 | 28 of 30 episodes give one trajectory |
| diverged, same outcome | 1 (task 8 init 2: fail, fail) | 0 | 1 (task 8 init 2: 2 trajectories, all fail) |
| outcome changed | 1 (task 8 init 1: fail, success at 380) | 1 (task 8 init 1: success at 475, fail) | 1 (task 8 init 1: 4 trajectories; fail, 380, 475, fail) |
| successes | 23 and 24 of 30 | 24 and 23 of 30 | |

- Diverging pairs: first action difference at steps 31, 181 (A/B) and 91 (E/F); median of the three 91. In each
  case it is the step right after the first differing image (decision points 30, 180, 90). Largest action
  difference 2.0 (the gripper command flipping between -1 and 1). End-effector paths separate by more than 1 mm at
  steps 107, 245 and 170, and end up 78 to 395 mm apart.
- 4 more A/B pairs (task 2 inits 0, 1, 2; task 3 init 2) had a differing image digest at some decision point and
  still produced bit-identical actions. The digest covers all 4 camera images and X-VLA reads only the two 256 px
  ones, so this does not show X-VLA ignoring a flicker in its own inputs [unknown which image differed].
- Control, MSAA off (the stage 1 offsamples-0 test patch), 5 episodes run twice: task 8 inits 1 and 2, task 2
  inits 0 and 1, task 3 init 2. All 5 pairs bit-identical, no image differences. So the divergence above comes
  from MSAA.
- Side observation, 5 episodes only, not a statistic: with MSAA off the single-episode results differ from the
  4x MSAA ones (task 8 init 1 succeeds at 359, task 8 init 2 succeeds at 387 where all four MSAA runs failed;
  success steps 215, 255, 254 against 210, 265, 256 and 266).
- Reading: the noise is rare per episode but not harmless. Over 60 independent repeat pairs in the 4 runs' two
  pairings, 2 changed outcome, both the same episode; aggregate success moved by at most 1 in 30. All divergence
  sat in task 8, the task whose initial frame the first session found flickering.
- Limits: 3 initial states per task, X-VLA alone, no pi0.5 segments or branches, measurement calls off.

### 5b. Same test with measurement recording on, as Miguel's base rollouts [run]
`record="full"`: the episode makes its measurement calls at every offered decision point and a snapshot is taken
there, as `collect.py` does for base rollouts (17 to 52 measured points per episode). Otherwise identical to
section 5. 30 episodes, 2 runs each (A, B), fresh processes; 78 s per episode on average. Data in `out/base-full/`.

| | recording on, A vs B |
|---|---|
| bit-identical | 26 of 30 |
| diverged, same outcome | 3 (task 3 init 0: success at 239 vs 237; task 3 init 2: 264 vs 266; task 8 init 2: fail, fail) |
| outcome changed | 1 (task 8 init 1: success at 374 vs fail) |
| successes | 24 and 23 of 30 |
| same success step | 27 of 30 pairs |

- First action difference at steps 1, 31, 61, 61 (median 46), each the step after the first differing image
  (task 8 init 1 differed already in the initial frame). Largest action differences 2.0 (gripper flip) and 6.2.
  End-effector paths pass 1 mm apart at steps 88 to 172 and end 16 to 199 mm apart.
- One more pair (task 8 init 0) had a differing image digest at step 190 and identical actions.
- Control, MSAA off, recording on, the same 5 episodes twice: all 5 pairs bit-identical, with the same success
  steps as the recording-off control (215, 255, 254, 359, 387).
- Recording on against off: 55 of the 60 recording-on runs reproduce a recording-off trajectory bit for bit. The 5
  that do not all belong to the 4 episodes that diverged under MSAA in this pass. So measurement recording itself
  does not change the trajectory, as the harness intends; the differences are MSAA noise.
- Whether recording on raises the divergence rate (4 of 30 pairs against 2 and 1 of 30) cannot be told from these
  counts [unknown].
- All three passes together (90 repeat pairs): 83 bit-identical, 4 diverged with the same outcome, 3 changed
  outcome. All 3 outcome changes are task 8 init 1; divergence touched tasks 3 and 8 only. Successes per run
  stayed at 23 or 24 of 30 in all 6 runs.

### 5c. Recheck after the Spark's system update and reboot (2026-11-24) [run]
After the update: kernel 7.0.0-1025-nvidia, GPU driver unchanged at 580.178.04, GL string unchanged
("NVIDIA GB10/PCIe", 4.6.0 NVIDIA 580.178.04). The stage 1 image and venvs work unchanged (CPython 3.13.16,
MuJoCo 3.8.1, robosuite 1.4.0); the clone is clean. Same test as section 5 pass 1 (stock 4x MSAA, recording off,
30 episodes twice, fresh processes). Data in `out/post-update/`.

| | before, pass 1 | before, pass 2 | after the update |
|---|---|---|---|
| bit-identical pairs | 28 | 29 | 26 |
| diverged, same outcome | 1 | 0 | 3 (task 3 init 0: 237 vs 239; task 3 init 2: 264 vs 266; task 8 init 1: 381 vs 379) |
| outcome changed | 1 (task 8 init 1) | 1 (task 8 init 1) | 1 (task 8 init 2: fail vs success at 499) |
| successes per run, of 30 | 23, 24 | 24, 23 | 24, 25 |
| flicker at the frozen task 2 state | 20 to 41 of 300 renders in 13 batches, about 10% | | 8.7%, 9.9%, 10.0% in three checks of 1,500 renders |

- Task 8 init 1 did not flip outcome this time (both runs succeed, at 381 and 379) but still diverged, with two
  new trajectories; that episode has now given 8 different trajectories in 8 runs. Task 8 init 2 flipped instead;
  it had failed in all 6 earlier runs.
- 57 of the 60 post-update runs reproduce a pre-update trajectory bit for bit, including every episode that was
  stable before. The 3 that do not are new variants of the two unstable task 8 episodes. The task 3 trajectories
  seen now are the same two per episode already seen in the recording-on pass. All 60 initial-frame image
  digests match pre-update ones.
- Rendering itself is unchanged: in three checks the most common image at the frozen state is pixel-for-pixel
  the pre-update image, with the same single flickering pixel (54 or 55 at (71,182)).
- A first flicker check after the update reported an image different from the pre-update one (7.9% minority,
  same pixel values). [assume] that run's test state was itself a diverged one, since the state is reached by
  30 closed-loop steps with the image-hashing fake models; it saved no state digest, so this is not verified.
  The three later checks all had the same physics digest and matched.
- Reading: the update changed nothing measurable. Counts differ between passes by the amount the random flicker
  explains. Over all 4 passes, 120 repeat pairs: 109 bit-identical, 7 diverged with the same outcome, 4 changed
  outcome; divergence only in tasks 3 and 8.
