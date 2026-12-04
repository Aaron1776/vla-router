# Assumptions, unknowns and evidence

Every claim the project depends on lives here with one of four labels:

- **Verified:** we ran it ourselves. The evidence column gives the command and the result.
- **Stated in source:** a named source says so. We have not tested it.
- **Assumption:** we believe it and have not checked.
- **Unknown:** must be measured or checked.

An item moves to "Verified" only with evidence: the command run, its output, or a file and line.

Last updated: 2026-11-26.

IDs on this branch are numbered above those on Miguel's `harness-v1` branch (V1-V35, R1-R15, S1-S17, A1-A12, U1-U17 there), so the two files can be merged without clashes. Where both describe the same run (the Colab reference run), his V15-V18 and our V36-V41 overlap.

## Team decisions

| ID | Decision | Date |
| --- | --- | --- |
| D1 | The onboard (small) model is X-VLA with the LIBERO-Long LoRA adapter, `2toINF/X-VLA-libero-long-peft` on base `2toINF/X-VLA-Pt`, replacing SmolVLA. The SmolVLA rows below are kept as history; the concept document still describes SmolVLA. | 2026-11-09 |
| D2 | The measured π0.5 vs X-VLA gap on LIBERO-10 (13.2 points, V37) is accepted as enough to route. This supersedes the 15-point stop number in `docs/CONCEPT.md`. | 2026-11-09 |
| D3 | Split by stage: Miguel collects the training labels and trains on the Google Cloud L4 with harness v1.0 (frozen 2026-11-24); all evaluation (pre- and post-DAgger deciders and every baseline, same seeds) runs on Oscar's DGX Spark. Oscar has no cloud credits left, which the evaluation-funding assumption in Miguel's amendment 61 did not reflect (S23). | 2026-11-24 |
| D4 | No harness changes: labels are collected on v1.0 as frozen. Recording X-VLA's per-step denoising predictions is dropped (V47), and so are render-mode changes (D5). Raw live inputs for the cascader are deferred: build them as an ops-side adapter only if offline tests on the recorded data show history features help. | 2026-11-24 |
| D5 | The Spark keeps stock 4x MSAA rendering, accepting statistical rather than exact replay there (V44, V45). Turning MSAA off changes outcomes; the jittered and tiled deterministic render modes were rejected because their images differ from the reference run's. | 2026-11-24 |
| D6 | The DAgger round (SPEC §9) stays in scope. | 2026-11-24 |
| D8 | Router: Miguel owns its design (architecture, inputs, hyperparameters); Oscar runs its training on the Spark with the cascaders, using one shared training script, folds and λ procedure. Under Miguel's amendment 65 (S24), Oscar also runs the DAgger round and both evaluation rounds on the Spark. | 2026-11-25 |
| D10 | Pre-register the 2 x 2 of memory by X-VLA information (router, router + history, cascader, cascader + history) as an amendment (number assigned when Miguel logs it; 72 and 76 were taken by his own), with a fixed feature list, the benefit-curve metric, and the primary contrast `cascader_hist` minus `router_hist` at 10% escalation; analysis script `src/vlar_train/benefit.py` on `cascader-2x2` `2e1083b`. Awaiting Miguel's review (U29). | 2026-11-26 |
| D9 | For evaluation on the Spark, π0.5 requests are serialised by an ops-side gate (one `/act` in flight), so each is alone in its batch and exact (V50, V51). Asked Miguel to record a Spark platform exception for step 210's π0.5 row. | 2026-11-25 |
| D7 | Confirmed by Miguel's amendment 63 (2026-11-25), originally tentative: the headline cascader runs under the `cascader_nospread` profile, at the router's overhead, with the proposal, free signals and its own per-episode history features; `cascader_full` is offline analysis only (S21, V47). `docs/cascader-design.md` has the reasoning. Not yet confirmed with Miguel. | 2026-11-24 |

## Verified

| ID | Claim | Evidence |
| --- | --- | --- |
| V1 | The demo server node is aarch64, Ubuntu 24.04.5 LTS, with an NVIDIA GB10, driver 580.178.04, CUDA 13.0. | `uname -m`, `/etc/os-release`, `nvidia-smi` on the server node, 2026-10-10. |
| V2 | The server node has 121 GiB memory (118 GiB available when idle) and 3.4 TB free disk on one NVMe volume. | `free -h`, `df -h ~`, `lsblk`, 2026-10-10. |
| V3 | On the server node, `nvidia-smi` reports GPU memory usage as "Not Supported". Peak memory there must be measured another way. | `nvidia-smi` output, 2026-10-10. |
| V4 | The server node has Docker 29.6.2 and our user can reach the daemon without sudo. | `docker ps` returned an empty container list; `id` shows the `docker` group, 2026-10-10. |
| V5 | The server node has system Python 3.12.3 with no `torch`, and no `uv`, `conda`, `mamba` or `apptainer` on the login PATH. | `python3 --version`, `python3 -c "import torch"`, `command -v ...` in a login shell, 2026-10-10. |
| V6 | The server node has git 2.43.0. | `git --version`, 2026-10-10. |

### Server node: environment and model timing (2026-10-11)

| ID | Claim | Evidence |
| --- | --- | --- |
| V7 | A container on the server node can use the GPU. The existing `nvcr.io/nvidia/pytorch:25.11-py3` image has Python 3.12.3 and PyTorch 2.10.0a0 (CUDA 13.0, `sm_120` in its arch list), reports bfloat16 as supported, and computes a bfloat16 matmul correctly. Settles U6. | `docker run --rm --device nvidia.com/gpu=all <image> python -c ...` |
| V8 | LeRobot `v0.6.0` with extras `pi,smolvla,dataset` installs into a venv on top of that container without replacing PyTorch, and both policy classes import. Setup is in `envs/README.md`. | `pip install -c envs/spark-constraints.txt ...`, then imports. |
| V9 | `google/paligemma-3b-pt-224` (the tokenizer π0.5's preprocessor loads) is gated: an anonymous request returns HTTP 401, and our Hugging Face account is "not in the authorized list". | `curl` status code from the server node; Hub lookup with our account. |
| V14 | After accepting Google's terms on our account (2026-10-12), the PaliGemma tokenizer loads on the server node from the local cache with `HF_HUB_OFFLINE=1` and no credential on that machine. It tokenizes "put the black bowl on the plate" to 8 ids and decodes them back. Needs the five tokenizer files plus `config.json`. | `AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")` in the container; steps in `envs/README.md`. |
| V10 | Both models run on the server node and return finite 50-action chunks (shape `[1, 50, 7]`, 10 denoising steps). Settles the server-node half of U5 for the LeRobot path. | `scripts/time_models.py`, rows below. |
| V11 | Both models sample stochastically: two calls on one observation differ (mean absolute difference 0.06 to 0.08 in normalized action units for `lerobot/smolvla_libero` and π0.5). Settles A5 as far as "spread is nonzero"; whether it predicts failure is still unknown. | `resample_mean_abs_diff` in the timing rows. |
| V12 | `lerobot/smolvla_libero` takes LIBERO's two cameras and 8-D state. Its config lists a 6-D state and three cameras (left over from the base model), but its normalizer statistics are 8-D, its preprocessor renames `image`/`image2` to `camera1`/`camera2`, and the unused third camera is skipped because `empty_cameras` is 0. | Normalizer `.safetensors` header; `policy_preprocessor.json`; installed `modeling_smolvla.py` `prepare_images`. |
| V13 | The two SmolVLA LIBERO checkpoints are different sizes: `lerobot/smolvla_libero` has 450M parameters, `HuggingFaceVLA/smolvla_libero` has 605M. The π0.5 checkpoint has 4,143M parameters as loaded (PLAN.md says 3.6B). | `params_millions` in the timing rows. |

Timing on the server node (NVIDIA GB10), model call only: synthetic observations, placeholder token ids, batch size 1 unless noted, 100 calls after warmup, no preprocessing or network. Peak memory is PyTorch's `max_memory_allocated`.

| Model | Setting | Median ms | p95 ms | Peak GB |
| --- | --- | --- | --- | --- |
| SmolVLA `lerobot/smolvla_libero` | uncompiled | 82.1 | 83.0 | 0.97 |
| SmolVLA `lerobot/smolvla_libero` | uncompiled, batch 4 | 140.2 | 141.7 | 1.05 |
| SmolVLA `lerobot/smolvla_libero` | uncompiled, batch 8 | 236.4 | 238.1 | 1.16 |
| SmolVLA `lerobot/smolvla_libero` | `torch.compile` default mode | 41.8 | 42.1 | 0.97 |
| SmolVLA `lerobot/smolvla_libero` | `torch.compile` default mode, batch 8 | 162.9 | 164.5 | 1.20 |
| SmolVLA `HuggingFaceVLA/smolvla_libero` | uncompiled | 150.1 | 162.0 | 1.28 |
| π0.5 `lerobot/pi05_libero_finetuned` | uncompiled, bfloat16 | 248.9 | 250.7 | 9.52 |
| π0.5 `lerobot/pi05_libero_finetuned` | uncompiled, float32 | 410.8 | 413.2 | 16.90 |
| π0.5 `lerobot/pi05_libero_finetuned` | `torch.compile` default mode, bfloat16 | 176.6 | 178.4 | 9.49 |

End to end on the server node (2026-10-12): random uint8 camera frames and real text instructions through each checkpoint's own preprocessor (real tokenizer), the model and the postprocessor, as the evaluation harness does. Batch size 1, 100 calls, `scripts/time_models.py --pipeline full`.

| Model | Setting | Preprocess ms | Model ms | Total median ms | Total p95 ms | Real tokens |
| --- | --- | --- | --- | --- | --- | --- |
| SmolVLA `lerobot/smolvla_libero` | uncompiled | 11.4 | 93.8 | 106.9 | 135.9 | 13 to 22 |
| π0.5 `lerobot/pi05_libero_finetuned` | uncompiled, bfloat16 | 5.8 | 260.3 | 267.5 | 285.5 | 41 to 58 |
| SmolVLA `lerobot/smolvla_libero` | `torch.compile` default mode | 5.7 | 44.8 | 50.8 | 60.7 | 13 to 22 |
| π0.5 `lerobot/pi05_libero_finetuned` | `torch.compile` default mode, bfloat16 | 12.6 | 184.8 | 199.1 | 216.1 | 41 to 58 |

Caveat: an unrelated CPU workload was running on the server node during these runs (load average about 12, nothing else on the GPU). The model times are 4 to 14 percent above the idle model-only numbers below, so treat them as slightly pessimistic and rerun on an idle machine before quoting them as final. The first compiled call took 165 s for π0.5 and 108 s for SmolVLA.

Both return finite `[50, 7]` action chunks with values inside about plus or minus 1. Whether those actions solve tasks is untested (U1).

On this machine SmolVLA (`lerobot/smolvla_libero`) is 3.0x faster than π0.5 uncompiled and 4.2x faster compiled, which supports A10 here. The checkpoint's own `max-autotune` compile mode was not run. The first compiled call took 112 s for π0.5 and 125 s for SmolVLA (208 s more for a new batch size). Limits of these numbers: one machine; placeholder tokens; the server node is not the edge node, so the SmolVLA figures are not onboard latency.

### Reference run on an NVIDIA L4 (2026-11)

From the cell outputs of `Updates/libero_long_pi05_xvla_eval (1).ipynb`, each model in its authors' harness, 50 episodes per task. These are the parity targets and placeholder clock charges in `docs/SPEC.md` §2.

| ID | Claim | Evidence |
| --- | --- | --- |
| V15 | π0.5 (`lerobot/pi05_libero_finetuned`, LeRobot 0.6.1, `n_action_steps=10`, seed 1000, 520 steps) succeeds on 478/500 LIBERO-Long episodes (95.6%, 95% CI 93–97). | Notebook section 8 full run. |
| V16 | X-VLA-Pt + `2toINF/X-VLA-libero-long-peft` in the authors' client succeeds on 412/500 at 900 steps and 405/500 at 520 steps; successes used a median of 247 steps (90th percentile 387, longest 837). | Notebook sections 9 and 11. |
| V17 | Median latency: π0.5 435 ms per model call (9.5 GB peak allocated); X-VLA 420 ms per HTTP `/act` request, server process 4,038 MiB. | Notebook latency cell, 20 calls after 3 warm-ups; `nvidia-smi`. |
| V18 | Weight snapshots used: `pi05_libero_finetuned` 7152f13e…, `X-VLA-libero-long-peft` b6af8e31… (LoRA r=8, alpha 16), `X-VLA-Pt` c1c4a64a…; X-VLA code at 6c4ecfb8…. Full hashes are pinned in `src/vlar_harness/configs/harness-v1.yaml`. | Notebook download cells. |

### Harness adapters against the reference code (2026-11-20, local, CPU MuJoCo)

Details and consequences in `docs/HARNESS.md`. All comparisons are exact equality on one machine.

| ID | Claim | Evidence |
| --- | --- | --- |
| V19 | Both reference harnesses build and settle an episode identically except for camera size (X-VLA 256 px, LeRobot 360 px); our setup reproduces the X-VLA client's MuJoCo state and images, and 20 absolute-mode steps after it. | `tests/reference/test_sim_reference.py::test_episode_setup_and_absolute_control_match_xvla_client` |
| V20 | robosuite samples observations at physics substep 24 of 25 of each step, so a render after the step is not what the models see. | `test_observations_are_sampled_at_substep_24_of_25` |
| V21 | Our X-VLA adapter (the authors' `ClientModel` with `step()` split into query and pop) sends the same requests and executes the same actions as the authors' client, quirk included. | `test_xvla_query_pop_split_matches_client_step` |
| V22 | Our π0.5 observation equals LeRobot's own vectorised env built at 360 px, from reset through 25 delta-mode steps. | `test_pi05_observation_and_delta_control_match_lerobot_env` |
| V23 | The X-VLA server's split encode/denoise path equals the authors' `/act` handler bit for bit given the same noise (random-weight model, CPU). | `test_model_servers.py::test_xvla_act_matches_authors_handler` |
| S17 | The reference run used hf-libero 0.1.4 (LeRobot's extra allows `>=0.1.4,<0.2.0`; 0.1.5 appeared 2026-11-16, after the run) and `lerobot/libero-assets` at 0b3ea86b (its only commits are from 2025-11-03). | PyPI and Hub metadata |
| U13 | The π0.5 server equals `lerobot-eval`'s per-step processing with real weights. | `test_pi05_server_matches_lerobot_eval_step` on the VM (needs the gated tokenizer). |
| U14 | The X-VLA server with the real weights and LoRA on the L4 equals the authors' handler. | `test_model_servers.py -k xvla` on the VM with `VLAR_XVLA_MODEL_PATH`. |

### Snapshot restore and determinism (2026-11-20, local, CPU MuJoCo)

Details in `docs/HARNESS.md`, "Snapshots". Exact equality on one machine; the VM re-run (U15) is what counts.

| ID | Claim | Evidence |
| --- | --- | --- |
| V24 | Restoring a decision-point snapshot (through the file format) into the same env, an env that ran another episode with another env seed, or a never-reset env reproduces the rest of the episode exactly: every observation value at both camera sizes, MuJoCo's integration state, actions and success flags. | `tests/reference/test_snapshot_replay.py::test_restore_and_replay_reproduce_the_trajectory_exactly` (9 decision points x 3 targets) |
| V25 | Identical seeds reproduce identical runs in a reused env; measurement calls and snapshot capture do not change the executed trajectory. | `test_identical_seeds_reproduce_identical_runs_without_measurements_or_snapshots` |
| V26 | Each of these, if not restored, changes the replay: the solver warm start, fixture placement, the gripper's integrated command, the observation timers; a missing controller state changes both models' requests. The pre-amendment restore (set_init_state + re-render) is caught. | sensitivity tests in the same file |
| V27 | Fixture positions depend on `env.seed` (NumPy's global RNG at reset), not on the initial state: up to ~19 mm in tasks 2, 3, 5, 8, 9. The reference runs used different seeds (X-VLA 142+k, LeRobot 1000+k). | probe on all 10 tasks, 12 seeds each; `test_each_piece_of_state_matters[fixture_placement]` |
| U15 | V19-V26 hold on the L4 VM (Linux, EGL, CUDA). | VM re-run list in `docs/HARNESS.md` |

### Handoffs, run modes and the reference files (2026-11-21, local)

| ID | Claim | Evidence |
| --- | --- | --- |
| V28 | With the engine's handoff rules, forced handoffs in both directions show no arm jump (π0.5's first goal within one delta step; X-VLA sent the exact measured pose and its first target within 3 cm; every step in its model's controller mode); abandoned escalations charge no budget; 26 escalations fit the budget. Fake policies on the Mac. | `tests/reference/test_handoff.py` |
| V29 | Routed always-local is identical to `xvla_only`, which is identical to the authors' own rollout loop at the same scene seed. | `test_routed_always_local_is_exactly_xvla_only`, `test_xvla_only_matches_the_authors_client_loop` |
| V30 | The reference files in `References/` hold 500 episodes per model with π0.5 478/500, X-VLA 412/500 at 900 steps and 405/500 within 520; π0.5 scored 97/100 on initial states 0-9 (the parity subset). | `vlar-ops reference check`; `tests/test_reference_runs.py` |
| U16 | Handoff continuity holds with the real models (X-VLA's first target after π0.5 near the arm). | `test_model_handoff_continuity_on_the_vm` on the VM |

### Event log, clock, network, labels and time limits (2026-11-21, local; effort step 4)

| ID | Claim | Evidence |
| --- | --- | --- |
| V31 | The live clock under every profile equals the offline replay of the event log bit for bit, through network retries, abandoned escalations, both point kinds, a JSON round trip and restores from snapshots; the engine also checks this at the end of every episode. Once the budget is spent no profile pays decision overhead (SPEC amendment 15). | `tests/reference/test_clock_live.py::test_live_clocks_equal_offline_replay_for_every_profile`, `test_no_decision_overhead_once_the_budget_is_spent`; `Episode.verify_clocks` |
| V32 | The network model's draws match the spec: round-trip median 0.06 s, 2% above 0.3 s, attempt failures at `p_fail` plus timeouts (0.0521 with the placeholder latencies), abandonment at the attempt failure rate cubed. A retry gets fresh draws and can succeed; the same rollout seed reproduces the same failure pattern; draws do not depend on other requests. | `tests/test_network_clock.py` |
| V33 | Retries never change executed actions: π0.5 alone through a lossy network executes exactly the actions of a perfect network; with every attempt failing it stops after 20 attempts with end reason `network`. | `test_pi05_only_retries_change_only_the_clock`, `test_pi05_only_gives_up_after_20_attempts_with_end_reason_network` |
| V34 | A live time limit cuts at the same time and step that offline scoring of the uncut run gives, whether the crossing falls inside a run of steps, at a decision point's overhead or at a π0.5 request. | `test_live_time_limit_cuts_where_offline_scoring_says` |
| V35 | Branch runs reproduce across envs for the same seed index and differ for another; labels from real branch logs equal direct scoring under every profile. | `test_branches_reproduce_and_differ_by_seed_index`, `test_labels_from_real_branch_runs` |
| A12 | The π0.5 upload is about 20.3 KB of JPEG per request (two 224 px images at quality 90): a Mac estimate from LeRobot's flip and resize on 160 observations, with fake-policy arm motion. Phase 0 step 2 measures it on the server with the policy's own preprocessing. | `config: options.network.choices.default.upload_image_bytes` (status `placeholder`) |
| U17 | V31-V35 hold on the L4 VM. | VM re-run list in `docs/HARNESS.md` |

### Colab: π0.5 vs X-VLA on LIBERO-10 (run by Miguel, committed 2026-11-04)

Run by Miguel on Google Colab; not rerun on our machines. Evidence is the saved cell output in `Updates/libero_long_pi05_xvla_eval (1).ipynb` (commit `6376dbb`). The write-up is `Updates/π0.5 vs X-VLA on LIBERO-Long Findings and Measurements.pdf`. Software: LeRobot 0.6.1, torch 2.11.0+cu130, transformers 5.5.4 (X-VLA server in its own venv with transformers 4.51.3, peft 0.17.1), robosuite 1.4.0, MuJoCo 3.8.1, Python 3.13, EGL rendering.

| ID | Claim | Evidence |
| --- | --- | --- |
| V36 | LIBERO-10 runs: π0.5 (`lerobot/pi05_libero_finetuned`, LeRobot `lerobot-eval`, 520-step limit, 10 actions per call, seed 1000) succeeded in 478/500 episodes, 95.6% (95% CI 93 to 97). X-VLA + LoRA (authors' `deploy.py` server and `libero_client.py` at commit `6c4ecfb`, 900-step limit, 30 actions per call, absolute end-effector control) succeeded in 412/500, 82.4% (CI 79 to 85); 405/500, 81.0%, counting only successes within 520 steps. Both match their published numbers (96.0% LeRobot, 83.2% X-VLA authors). First LIBERO runs in the project. | Notebook cells 23, 37, 42. |
| V37 | Gap on LIBERO-10: 13.2 points at each model's own step limit, 14.6 points with both scored at 520 steps. The report gives a 95% CI of 9.4 to 17.0 points. X-VLA led on two tasks (8, two moka pots: 43 vs 41; 9, microwave: 49 vs 46); π0.5 led on the other eight. Partly settles U1. Caveat: the two models ran under different harnesses, step limits, chunk lengths, control modes, camera sizes (360 vs 256 px) and seeds, so this is not a same-protocol gap. | Notebook cell 42; report pages 5 and 9. |
| V38 | Time per call, 20 calls after 3 warmups: π0.5 median 435 ms (p90 439), model only, uncompiled, chunk `[1, 50, 7]`, 9.5 GB. X-VLA median 420 ms (p90 422), including image encoding and a local HTTP round trip, float32, chunk `[30, 20]`, 4.0 GB in `nvidia-smi` (4,038 MiB). Per call the two are nearly equal; X-VLA's advantage is that it executes 30 actions per call (14 ms of model time per robot step vs 44 ms). | Notebook cells 31, 32. |
| V39 | X-VLA's LoRA adapter: rank 8, alpha 16, on all linear layers, with the soft-prompt hub and action encoder/decoder fully trained; its recorded base model is `2toINF/X-VLA-Pt`. | Notebook cell 26. |
| V40 | X-VLA predicts 30 actions of 20 values each (padded absolute end-effector pose with a 6D rotation). π0.5 predicts 50 relative 7-D actions. The two action spaces differ. | Notebook cells 30, 31; report page 2. |
| V41 | Colab VM fixes needed: register NVIDIA's EGL driver (otherwise MuJoCo renders in software at 190.8 ms per simulator step against 27.2 ms), build `egl_probe` without build isolation, uninstall Colab's `diffusers` and `torchao`, and pass `--policy.compile_model=false` to avoid 8+ minutes of compiling per process. | Notebook cells 9, 11, 12; report page 8 (the two step times are from the report only). |

Discrepancy: the report says every run used an L4, but the saved output of notebook cell 4 prints `GPU: Tesla T4, 15360 MiB` (U18). Until settled, do not compare V38 with the server-node timings above.

### DGX Spark: Miguel's harness v1.0 stack (2026-11-23 to 2026-11-24)

Run on the Spark (the server node above) by Claude Code sessions on Oscar's behalf, in a container with a venv, outside the repo; no tracked files changed. Evidence is in the session notes `spark-port-stage1.md`, `msaa-determinism-second-opinion.md` (sections 5, 5b, 5c) and `perstep-denoising-signal.md`, with data under `~/work/vlar-data/` on the Spark. Software (the "PyPI stack"): CPython 3.13.16, torch 2.11.0+cu130, MuJoCo 3.8.1, robosuite 1.4.0, hf-libero 0.1.4, Miguel's branch at `f3a6733`/`b4c6beb` (same code).

| ID | Claim | Evidence |
| --- | --- | --- |
| V42 | Every pin in Miguel's two lockfiles installs at the same version on aarch64 (only the 5 source-only packages build from source, as on the L4). EGL rendering runs on the GPU (GL renderer "NVIDIA GB10/PCIe", 163-168 steps per second with all four cameras). A full X-VLA-only episode (task 0, success at step 245) and a full π0.5-only episode (success at step 256, 26 requests) succeed through the harness's servers; X-VLA vs the authors' handler (2 passed) and π0.5 vs lerobot-eval's processing (1 passed). Settles U19. | `spark-port-stage1.md` |
| V43 | Latency on the Spark, median of 30 calls at batch 1, deterministic mode, timed at the client over localhost: X-VLA `/act` 0.366 s, `/features` 0.101 s, `/sample` with K = 5 1.214 s; π0.5 `/act` 0.311 s. | `spark-port-stage1.md` |
| V44 | 4x MSAA rendering is not bit-repeatable on the GB10: one frozen task 2 state rendered 300 times gives two images differing by one level at one pixel, in about 9-10% of renders. With 0 samples all renders repeat; shadows, reflections, skybox and fog make no difference. MuJoCo data and model arrays are bit-identical between runs. This causes the 6 exact-replay test failures on the Spark (snapshot replay, render-only-what-is-used), which pass on the L4. | `msaa-determinism-second-opinion.md`; stage 1 render diagnosis |
| V45 | Outcome repeat test, stock 4x MSAA, X-VLA alone (routed always-local, base-rollout seeds), tasks 0-9 x initial states 0-2, each run twice in fresh processes, four passes (recording off twice, recording on once, recording off after the system update): of 120 pairs, 109 bit-identical, 7 diverged with the same outcome, 4 changed outcome (all task 8, initial states 1 and 2). Divergence only in tasks 3 and 8; successes 23-25 of 30 per run. MSAA off: every control pair bit-identical. Recording on and off give the same trajectories. Not covered: other initial states, π0.5 segments, branches. | `msaa-determinism-second-opinion.md` sections 5, 5b, 5c |
| V46 | The Spark system update of 2026-11-24 (kernel 7.0.0-1025-nvidia; GPU driver unchanged at 580.178.04) changed nothing measurable: 57 of 60 post-update runs reproduce a pre-update trajectory bit for bit (the other 3 are new variants of the two unstable task 8 episodes), and the flicker rate and image are unchanged. | `msaa-determinism-second-opinion.md` section 5c; `uname -r` and `nvidia-smi` on the Spark |
| V47 | X-VLA's per-iteration denoising predictions are a weak failure signal. 180 base-style episodes (initial states 3-20, all tasks, 33 failures), at chunk points, AUROC for "episode fails" compared only at the same step before step 387: best signal 0.61 (95% episode bootstrap 0.58-0.65, first vs final prediction of the gripper channel over the next 10 actions); K = 5 chunk spread 0.53-0.55; steps elapsed alone 0.74 without the step control. The test-only patch that returned the predictions left the executed actions bit-identical. Single signals only, no combinations or learned model. | `perstep-denoising-signal.md` |
| V49 | The Spark reproduces Miguel's L4 Phase 0 statistically, with his v1.0 harness code (source digest `845d6933`, equal to the freeze), his frozen calibration (restored, hashes match his pinned values), his seeds and his reconstructed setup counts, aarch64 images built from `9b8d076`. Pass criteria written before running. π0.5 parity, 100 episodes: Spark 90 vs L4 94 (exact McNemar p 0.289), vs the Colab reference 97 (p 0.065). X-VLA base, 500 episodes: Spark 403 vs L4 398 (p 0.625), vs reference 405 (p 0.878). Every task within 5 successes. Base took 8 h 20 min with 8 workers (372 s median per episode, against 151 s alone). Records under `~/work/vlar-data/spark/var/phase0/repro/` on the Spark; code at `fac4245` on the local `spark-port` branch. | Spark port session report, 2026-11-25 |
| V50 | π0.5 at `max_batch` 4 is not position-invariant on the GB10. cuBLAS's bf16 GEMM uses a small-matrix kernel at 2-6 rows that rounds alternate row groups differently; the first difference is in the action expert's `layers.5.self_attn.k_proj`, with identical inputs. A row's output depends on its position, not on its batch-mates. Deterministic, no cross-row leakage; 1, 7, 8, 12 and 16 rows are clean. On 20 real decision points, executed actions differ by at most 0.0029 between positions (amendment 37 allows 0.05), smaller than bf16's gap to fp32. No setting fixes it. X-VLA (float32) is unaffected. Settles Spark step 210's π0.5 failure. | `pi05-batch4-diagnosis.md` |
| V51 | Cost of serialising π0.5 (one `/act` in flight), 8 workers, idle GPU, 32 episodes per setting, extrapolated to 500 episodes: +0.05 h at 10% π0.5 steps (1.03x), +0.33 h at 31% (1.14x), +3.27 h at 90% (2.03x). Every gated result matched its alone result bit for bit (1,272 of 1,272). A π0.5 batch costs about 0.83 s whether it holds 1 or 4 real requests. | `pi05-batch4-diagnosis.md` |
| V52 | Spark golden set: 5 decision points from the Spark's own base reproduction, outside tasks 3 and 8 (base/t0/i10/dp12, t2/i2/dp15, t4/i32/dp05, t5/i16/dp17, t6/i9/dp33), replay exactly under Miguel's `golden.check` rule (every executed step and the outcome, bit for bit) in 10 of 10 fresh processes, with the model servers up across repeats. Code at `spark-port` `97b2be0`. | Spark port session, 2026-11-26 |
| V53 | X-VLA-alone evaluation baseline on the Spark (provisional until the Spark platform rules are agreed): `xvla_only`, profile `none`, all 10 tasks x 50 initial states, evaluation seed namespace, scene seed 142 + k, a fresh simulator per episode, frozen calibration `b80124b2`: 408/500 successes, all within the time limit; per task 30, 38, 45, 47, 34, 43, 38, 44, 40, 49; 92 step-limit ends. 37 minutes with 8 workers, record off (24 s median per episode). | Spark port session, 2026-11-26; `spark-eval` `401d581` |
| V54 | End-to-end dry run on Spark-only data, reviewed by a second session: 40 points of mini labels (b1, b2, 3 seeds; π0.5 gated), training of the 2 x 2 on all 10 folds, the benefit analysis, and trained history variants driving 32 gated episodes. Live decider inputs equal the training builder's on recorded points exactly (0.0 max difference, all columns, four variants, 186 points each); record-full and record-off runs made identical decisions in 16 of 16 pairs. One bug found and fixed (history variants not loadable in the live driver, `spark-dryrun` `7966dea`). Decider episodes with full recording cost about 4-6x record-off. | `dryrun-writeup.md`, 2026-11-26 |
| V48 | π0.5's server returned HTTP 422 on every `/act` and `/upload_bytes` call (`Request` imported inside `create_app` under postponed annotations). Found on the Spark, reported on PR Aaron1776/vla-router#1, fixed in Miguel's commit `071a2a7` with HTTP tests for every endpoint. | Spark run; `git log` on `harness-v1` |

## Third-party pins

Shallow clones in `third_party/` (git-ignored), read on 2026-10-10. Nothing installed.

| Repo | Commit | Commit date |
| --- | --- | --- |
| allenai/vla-evaluation-harness | `41bd8a44dbe5ba0f7902adb5b7c121c1c174dc84` | 2026-10-01 |
| huggingface/lerobot | `b9cb121cb7d4e3e26ec5c906d08dda68d151ba52` | 2026-10-08 |

The harness pins LeRobot to tag `v0.6.0` (`src/vla_eval/model_servers/lerobot.py`, script header). Our LeRobot clone is the newer main branch, so re-check LeRobot line numbers against `v0.6.0` before relying on them.

## Read in source code (at the pins above, not run)

Paths are relative to each clone. H = harness, L = LeRobot.

| ID | Claim | File |
| --- | --- | --- |
| R1 | The harness protocol is WebSocket carrying msgpack. Message types: `hello`, `observation`, `action`, `episode_start`, `episode_end`, `error`. Each message has `type`, `payload`, `seq`, `timestamp`. Default server URL in configs is `ws://localhost:8000`. Settles U10. | H `src/vla_eval/protocol/messages.py`, `src/vla_eval/connection.py` |
| R2 | The benchmark client sends one observation per environment step and gets one action back. Action chunks are buffered inside the model server (`ActionChunkBuffer`); the client never sees a chunk or a chunk boundary. | H `src/vla_eval/model_servers/predict.py`, `chunking.py` |
| R3 | A model server is a Python class with `on_observation`, `on_episode_start`, `on_episode_end`; the simple form overrides `predict(obs, ctx)` and returns `{"actions": array}`. | H `src/vla_eval/model_servers/base.py`, `predict.py` |
| R4 | The harness serves π0.5 from `lerobot/pi05_libero_finetuned` with `chunk_size: 10`. | H `configs/model_servers/lerobot/pi05_libero.yaml` |
| R5 | The harness's SmolVLA config points at `lerobot/smolvla_base`, verified only as a smoke test, with the note "no benchmark-ready finetune published". We must supply the LIBERO checkpoint, camera mapping and chunk size ourselves. | H `configs/model_servers/lerobot/smolvla.yaml`, `README.md` in that folder |
| R6 | The harness authors measured per-chunk inference on an A100: π0.5 0.11 s compiled (0.49 s eager), GR00T N1.7 0.24 s, SmolVLA 0.31 s. | H `configs/model_servers/lerobot/README.md` |
| R7 | `configs/benchmarks/libero/long.yaml` runs `libero_90` (90 tasks). The 10-task long-horizon suite is `10.yaml` (`libero_10`). Defaults are 50 episodes per task, seed 7. | H `configs/benchmarks/libero/long.yaml`, `10.yaml` |
| R8 | LIBERO-Plus in the harness uses a separate Docker image and runs about 10,030 variants at 1 episode each across four suites. | H `configs/benchmarks/libero_plus/all.yaml` |
| R9 | The client runs in Docker by default; `--no-docker` runs it directly, and a Charliecloud runtime exists. Model servers are `uv` scripts needing Python 3.12 and `torch>=2.7,<2.12`. | H `src/vla_eval/cli/main.py`, `cli/_charliecloud.py`, `model_servers/lerobot.py` header |
| R10 | The harness resets each episode with `env.set_init_state(...)` from LIBERO's stored initial states. Mid-episode save and restore is not something it does. | H `src/vla_eval/benchmarks/libero/benchmark.py` line 210 |
| R11 | SmolVLA inference samples fresh Gaussian noise when none is passed, and accepts a `noise` argument. Defaults: `chunk_size=50`, `n_action_steps=50`, 10 denoising steps, `compile_model=False`. Supports A5; still needs a run to measure the spread. | L `src/lerobot/policies/smolvla/modeling_smolvla.py` (`sample_actions`), `configuration_smolvla.py` |
| R12 | LeRobot's π0.5 config accepts only `bfloat16` or `float32` as dtype. `lerobot/pi05_libero_finetuned` was fine-tuned in bfloat16. FP16 is not an option on this path. | L `src/lerobot/policies/pi05/configuration_pi05.py` line 144, `docs/source/libero.mdx` |
| R13 | LeRobot reports π0.5 at 97.0 / 99.0 / 98.0 / 96.0 on Spatial / Object / Goal / LIBERO-10 (10 episodes per task), and quotes openpi at 98.8 / 98.2 / 98.0 / 92.4. | L `docs/source/libero.mdx` |
| R14 | Installing LIBERO-Plus replaces vanilla LIBERO (`import libero` resolves to the fork); both cannot live in one environment. Linux only. Contradicts A6 for LIBERO-Plus. | L `docs/source/libero_plus.mdx` |
| R15 | LeRobot's docs give no SmolVLA LIBERO success numbers, only a training command. | L `docs/source/libero.mdx` |

## Stated in source (not tested by us)

Items marked (summary) were read through a summarizing web fetch on 2026-10-10, not from the raw file. Re-read the raw source before relying on them.

| ID | Claim | Source |
| --- | --- | --- |
| S1 | LIBERO pins `numpy==1.22.4`, `robosuite==1.4.0`, `bddl==1.0.1`, `transformers==4.21.1`, `gym==0.25.2`, `robomimic==0.2.0`. The file has no mujoco pin. | LIBERO `requirements.txt` on the master branch (summary). |
| S2 | A third-party page says LIBERO needs mujoco 3.2.3. This does not come from LIBERO's own requirements file. | RoboVerse wiki. |
| S3 | LeRobot's LIBERO docs set `MUJOCO_GL=egl` on headless servers. | LeRobot docs (read by the authors). |
| S4 | SmolVLA checkpoints fine-tuned on LIBERO exist: `lerobot/smolvla_libero`, `lerobot/smolvla_libero_plus` and `HuggingFaceVLA/smolvla_libero`, all tagged Apache-2.0. Training suites and reported scores not yet read. | Hugging Face Hub search, 2026-10-10. |
| S5 | openpi is Apache-2.0 and also ships a `LICENSE_GEMMA.txt`. Its π0.5 LIBERO checkpoint is at `gs://openpi-assets/checkpoints/pi05_libero`. | openpi README and repo sidebar (summary). |
| S6 | openpi has PyTorch implementations of π0 and π0.5, validated on LIBERO. Inference needs more than 8 GB of GPU memory. | openpi README (summary). |
| S7 | openpi "has been tested with Ubuntu 22.04" and does not support other operating systems. It uses `uv`. | openpi README (summary). |
| S8 | openpi's policy server is `scripts/serve_policy.py` and listens on port 8000. | openpi README (summary). |
| S9 | The vla-evaluation-harness runs a model server (`vla-eval serve`) and a benchmark client (`vla-eval run`). The client runs in Docker by default; `--no-docker` and `--runtime charliecloud` exist. Apptainer is not mentioned. | allenai/vla-evaluation-harness README (summary). |
| S10 | In the harness, π0.5 and GR00T N1.7 are marked reproduced and are served through LeRobot (`configs/model_servers/lerobot/pi05_libero.yaml`). SmolVLA is marked "integrated, awaiting first reproduction". | Harness README badges (summary; badge symbols may be misread). |
| S11 | In the harness, LIBERO and LIBERO-Plus are marked reproduced, RoboCasa365 is integrated but not reproduced, and LIBERO-Para is not listed. | Harness README badges (summary). |
| S12 | The harness is Apache-2.0. | Harness README (summary). |
| S13 | Six recent open policies score within 1.58 points on clean LIBERO (96.52% to 98.10%); LIBERO-Long is the most discriminative clean suite. π0.5: 96.52% clean, 85.31% LIBERO-Plus, 71.33% LIBERO-Para, 58.8 ms, 14.6 GB. GR00T N1.7: 97.88%, 75.12%, 74.26%, 19.1 ms, 7.8 GB. | IndustrialVLA-Bench, arXiv 2609.25562 (read by the authors). |
| S14 | Clean LIBERO is shortcut-solvable on three of four suites; about 20% of LIBERO SOTA claims are statistically significant. | arXiv 2606.04233 (read by the authors). |
| S15 | LIBERO-Para reports drops of 22 to 52 points under paraphrased instructions. | arXiv 2603.28301 (read by the authors). |
| S16 | RSI-Jev v6.0-VL is an open 4B model on Qwen3.5-4B-Base with Apache-2.0 weights, unaffiliated with TypeSafe, with self-reported benchmarks. | OrcaRouter blog (secondary source, read by the authors). |
| S18 | X-VLA has 0.9B parameters; its LoRA adapter trains about 9M. Published LIBERO-Long: 83.2% (authors' README, 900-step limit) and 84.2% (paper Table 3). The fully fine-tuned `2toINF/X-VLA-Libero` averages 98.1% over four suites. Converting to the Hugging Face format costs about 1%. | Miguel's report, citing the X-VLA README, paper and model card. |
| S19 | X-VLA run through LeRobot in its default relative control mode scores 0%; it needs `--env.control_mode=absolute`. LeRobot also ships a jointly fine-tuned `lerobot/xvla-libero`. | Miguel's report, citing LeRobot issue #3401; notebook settings cell. |
| S20 | π0.5 uses about 3.3B parameters of the 4.1B stored in the checkpoint (V13); the rest is most likely large vocabulary tables. | Miguel's report, citing the SLIM paper (search excerpt) and a model card; breakdown not checked. |
| S21 | Miguel's label pilot (2026-11-25 report, 1,221 of 1,638 jobs run): the stop rule under `cascader_full` fired, with 0 of 59 failed-parent points positive (34 already past `cascader_full`'s time limit at the point). π0.5 does rescue: from failed-parent points, success is 10% continuing with X-VLA (b1), 24% after one call (b2), 31% after three (b3), 40% at maximum escalation (b4); 13 of 56 points positive under the `router`/`cascader_nospread` profiles. Measured cost is about 1.65x the estimate per point (b4 is 56% of it), so the label money buys about 131 points per task. | `docs/PILOT-REPORT-2026-11-25.md` and `docs/HANDOFF.md` on `harness-v1` |
| S22 | Phase 0 on the L4 is complete and harness v1.0 is frozen (2026-11-24, calibration `b80124b2`): π0.5 parity passed; X-VLA base rollouts 398/500 against the Colab reference's 405/500 (paired: 367 both, 31 only L4, 38 only reference, 64 neither; exact McNemar p = 0.47); time-limit margin m = 2.0. Per-task base successes (tasks 0-9, L4 / reference): 30/36, 34/36, 45/44, 46/46, 35/34, 44/42, 34/35, 43/40, 39/43, 48/49. The per-episode records and the calibration file are in Miguel's cloud bucket, not in the repo. | `docs/HANDOFF.md` lines 697, 968-980 and `docs/STATUS.md` line 114 on `harness-v1` |
| S23 | Miguel's amendment 61 has both evaluation rounds paid for by another billing account and moves the freed $15.23 into labels. Superseded by S24. | `docs/SPEC.md` §17 item 61 on `harness-v1` |
| S24 | Miguel's amendment 65: after Phase 1, Oscar trains the router and the cascaders and runs the DAgger round and both evaluation rounds on his Spark; the coupon funds only Phase 1, storage and the final download. The real VM price is $0.6865/h, not the $0.46-0.472 the ledger assumed (console $16.88 spent against the ledger's $12.50; corrected). It references `docs/HANDOFF-SPARK.md`, not on the branch as of 2026-11-25. | `docs/SPEC.md` §17 item 65 on `harness-v1` |
| S26 | The final submission (code, README and results; 10 of the 20 project points) is due at the poster session on December 3, 2026. | Course slides `L11-mega-assignment.pdf`, "Twenty Points" and "The Calendar" |
| S27 | As of 2026-11-26 21:12Z, Miguel's spec is at amendment 75; Phase 1 step 740 had about 11 h left, then the final tier. By his count about $12 of credit was really left against about $11.50 expected spending; he proposed lowering the guard's hard limit to $44.40. His early download (24.0 GB, 16,275 objects) is verified; the disk is to be deleted around Nov 27 16:00Z. | `docs/HANDOFF.md` on `harness-v1` at `5ab16cf` |
| S25 | Phase 1 labels are b1 and b2 only, 3 seeds each (b3 and b4 dropped for cost); the final tier adds about 54 base points per task. Miguel's amendment 68: label batch A's 138 positive points come from only 63 episodes (task 9: 25 points from 2 episodes; tasks 2-5 and 7: 4-5 episodes each), and batch A used every failed base episode in tasks 2-5 and 7-9. Group by `episode_id` for inner validation splits, weights and confidence intervals; treat per-point counts as optimistic. | Miguel in Slack `#harness-data` and by DM, 2026-11-25 |

## Assumptions

| ID | Claim | Cheapest check |
| --- | --- | --- |
| A1 | The RTX 8000s (Turing) lack native BF16, so models need FP16 or FP32. | Read which dtype each policy config requests; run one step on the cluster. |
| A2 | Both VLAs give correct results in FP16 on Turing. | Compare clean-suite success on the cluster to published numbers. |
| A3 | Our router can sit between the harness's benchmark client and the models. The protocol allows it (R1), but chunks are buffered server-side (R2), so a pass-through proxy would see single actions, not chunks. Likely form: a custom model server that owns the chunk buffer and calls both models. | Design discussion, then a stub server answering the harness client. |
| A13 | X-VLA is cheaper per decision than π0.5. On Colab the two take about the same time per call (V38). On the Spark X-VLA's `/act` (0.366 s, float32) is slightly slower than π0.5's (0.311 s, mostly bfloat16), both at batch 1 over localhost (V43). X-VLA's advantage is that one call covers 30 actions; its memory is lower too. In the harness the clock charges calibrated latencies from the L4 (S22), not the Spark's. | Compare the calibration file's charges once Miguel shares it. |
| A14 | Both models can run under one evaluation loop with one decision interval, with actions converted between X-VLA's absolute 20-D poses and π0.5's relative 7-D actions (V40). | Read X-VLA's and LeRobot's LIBERO action conversion; run X-VLA through LeRobot with `--env.control_mode=absolute` (S19) and check that it reproduces V36. |
| A10 | (Superseded by D1.) SmolVLA is cheaper per decision than π0.5. The harness's A100 numbers (R6) show the opposite per chunk: 0.31 s vs 0.11 s, though SmolVLA was uncompiled and produced 50 actions against 10. | Time both on one GPU with matched settings (compiled or not, same chunk length). |
| A11 | π0.5 runs acceptably on Turing in bfloat16 or float32 (R12 rules out FP16 through LeRobot). | One inference step on an RTX 8000 in each dtype; record latency and memory. |
| A4 | MuJoCo state can be saved and restored exactly. | Save state, apply fixed actions, restore, repeat, compare the max absolute state difference. |
| A5 | SmolVLA's action generation is stochastic enough for sampling spread to mean something. | Read the installed policy source for where noise is sampled; run one observation twice with different seeds. |
| A6 | LIBERO-Plus and LIBERO-Para install alongside LIBERO in one environment. False for LIBERO-Plus per R14; open for LIBERO-Para. | Read each repo's install instructions, then try it. |
| A7 | The LeRobot π0.5 LIBERO checkpoint used by the harness matches openpi's `pi05_libero` in quality. | Read the harness config and the checkpoint's model card. |
| A8 | `tc` needs root and will not be available on the shared cluster; delay can be injected inside the proxy instead. | Ask the cluster admins; test `tc qdisc show`. |
| A9 | At 100 episodes per model, a success gap must be roughly 14 points to be clear of noise at 95% (worst case at 50% success). | Arithmetic: 1.96 * sqrt(2 * 0.25 / 100). Recheck once real success rates are known. |

## Unknown

| ID | Question | Cheapest check |
| --- | --- | --- |
| U1 | **Most important:** the success gap between the small model (now X-VLA, D1) and π0.5. Measured on LIBERO-10 under each model's own protocol (V37); still unknown under one shared protocol and decision interval, and on LIBERO-Plus and LIBERO-Para. | Both models in one loop, same seeds and step limit, LIBERO-10 first. |
| U2 | Latency and peak memory of each model on the RTX 8000s, the Mac (MPS) and the server node. | Log both during the U1 runs; one inference step on each other machine. |
| U3 | Whether the course cluster allows Docker, Apptainer or Charliecloud; its scheduler; whether compute nodes have internet; disk quota. | `docker info`, `apptainer --version`, ask the admins. |
| U4 | Whether LIBERO and SmolVLA run on macOS with MPS. | Install and run one inference step. |
| U5 | Whether π0.5 runs on the server node (aarch64, CUDA 13), through LeRobot or openpi, and which PyTorch build supports the GB10. | Read NVIDIA's documentation for the device, then one inference step. |
| U6 | Whether a container on the server node can access the GPU. | Run `nvidia-smi` inside a CUDA base container. |
| U7 | What uncertainty signal SmolVLA exposes, if any. | Read the installed policy source. |
| U8 | Whether RSI-Jev loads in FP16 on Turing, and whether it takes images or only structured state. | Read its model card first. |
| U9 | Licenses for the π0.5 weights (Gemma terms?), LIBERO, LIBERO-Plus and LIBERO-Para. | Read each LICENSE file. |
| U10 | The harness's actual wire protocol, message format and port. | Read the harness source. |
| U11 | Whether a LIBERO-Para integration exists anywhere, or we must write one. | Find its repo. |
| U12 | Round-trip time between the edge node and the server node on the demo network. | `ping` once the network is chosen. |
| U18 | Which GPU the Colab runs in V36 to V38 used: the report says L4, the saved notebook output says Tesla T4. Miguel's spec (§2 on `harness-v1`) now states that the notebook's saved metadata says T4 but all runs used an L4; not independently checked. | Accept Miguel's statement unless a timing comparison contradicts it. |
| U19 | (Settled by V42.) Whether X-VLA installs and runs on the server node. It does, through the harness's own X-VLA server with the authors' pinned environment. | |
| U20 | (Settled by design on `harness-v1`, SPEC §3-§4.) X-VLA's 30-action chunk stays queued across decision points every 10 steps: the decider sees the next 10 queued actions, and escalation discards the rest of the queue. Base rollouts in this mode scored 398/500 against the reference's 405/500 (S22). | |
| U21 | (Settled by S25.) Which branches Miguel's label collection runs. | |
| U22 | (Settled: Miguel pushed `References/l4-phase0/` to `harness-v1` as `8d5d6d2`, 25 files, and the redacted calibration files were restored on the Spark with matching hashes; V49.) Whether Miguel shares the calibration file and the per-episode base-rollout and parity results. They are needed to run evaluation on the Spark under the same clock and to compare the Spark with the L4. Risk: his teardown script `ops/gcp/90_teardown.sh` deletes the VM, its disk and the whole bucket. | Ask him to push the small files (list posted in Slack `#harness-data`, 2026-11-24) before any teardown. |
| U23 | Dates: when labels, trained checkpoints and the DAgger round will be done, and the course deadline. | Ask Miguel and check the course page. |
| U28 | How the Phase 1 records and labels (about 24 GB downloaded plus about 13 GB at the end) reach the Spark, which has no cloud credentials, before the bucket is deleted. | Agree a route with Miguel (`docs/plan-to-dec3.md`). |
| U29 | Whether Miguel logs the 2 x 2 pre-registration amendment ( draft on `spark-port`) before opening the labels, and his answers on router memory and the live variants. | Asked in Slack `#harness-data`, 2026-11-26. |
| U26 | Whether Miguel accepts the Spark-side ops changes his freeze checks need: a dated aarch64 image supplement beside `freeze.json`, a Spark golden set with a statistical pass rule, a Spark-only verdict step treating the 5 MSAA exact-replay tests statistically, and a platform exception for step 210's π0.5 row. Needed before frozen-harness runs (DAgger, evaluation) on the Spark. | Asked in Slack `#harness-data`, 2026-11-25. |
| U27 | How to handle DAgger mixing platforms: Phase 1 labels from the L4, DAgger labels from the Spark. Proposed: record the platform on every row, train with and without the DAgger points, and keep the before-DAgger deciders as the fallback headline. | Asked Miguel, 2026-11-25. |
| U24 | (Settled by V49.) Whether the Spark reproduces the L4's Phase 0 statistically: π0.5 parity and 500 X-VLA base rollouts with Miguel's v1.0 code and calibration file, paired against his per-episode results (McNemar), with pass criteria set before running. Needs stage 2 of the Spark port and U22. | Run it once the files arrive. |
| U25 | Whether history features (stalls, regrasps, gripper memory, plan jumps) predict X-VLA failure better than the single signals in V47. Decides whether the ops-side live-input adapter (D4) is worth building. | Offline, on the recorded base-rollout data (raw samples, probes and per-step history are recorded at every base decision point). |
