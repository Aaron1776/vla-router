# Call with Miguel, Nov 24, 7 pm

**Where things stand.** Phase 0 is done on the L4 and v1.0 is frozen (X-VLA base 398/500 vs reference 405, McNemar p 0.47; π0.5 parity passed; m = 2.0). The label pilot hit the stop rule; a re-plan is pending before Phase 1. I have **no cloud credits left**.

## 1. Evaluation funding (decide first)
- Amendment 61 assumes "another billing account" pays for evaluation, and the freed $15.23 already went into labels.
- **Proposal:** I run all evaluation (deciders and every baseline, same seeds) on my DGX Spark: no budget limit.
- To earn that, I reproduce his Phase 0 on the Spark with **his frozen v1.0 code and his calibration file**: π0.5 parity (100) and X-VLA base (500), paired against his L4 records with McNemar. Pass criteria written down before running.
- **Ask:** share the calibration file and the per-episode base and parity results from the bucket (small; no snapshots needed).

## 2. Spark facts
- Whole stack runs (EGL rendering, both models). π0.5 0.31 s per call vs 0.80 s on the L4.
- 4x MSAA is not bit-repeatable on the GB10. Over 120 repeat pairs: 109 identical, 7 diverged with the same outcome, 4 flipped (all task 8, inits 1 and 2); divergence only in tasks 3 and 8. Success stable at 23-25 of 30. Fine for evaluation, not for exact replay. I'm keeping MSAA on: turning it off changes outcomes.
- The 422 bug I flagged is fixed in his branch. Today's Spark system update changed nothing measurable.

## 3. Re-plan after the pilot
- `cascader_full`: 0/59 failed-parent positives, because its sampling eats the time limit. Under `router` / `cascader_nospread`: 13/56, and π0.5 does rescue (b1 10%, b2 24%, b4 40%).
- **Proposal:** headline cascader = `cascader_nospread` (router-level cost); `cascader_full` offline only. No harness change: labels are computed per profile.
- Budget: about 131 points per task at measured prices. Drop or trim b4 (56% of a point's cost)? Stop-rule profile? Base vs exploration parents?

## 4. Cascader live inputs (no new version)
- Already recorded at every base point: raw 5-sample chunks and probes, previous-segment steps, proposal.
- Live `observe()` gives only summaries. **Proposal:** an ops-side adapter reads the raw material from the Episode object, with a guard that only reads what the profile paid for. `episode.py` untouched, stays v1.0. Does his ops-only waiver cover it?
- Per-step denoising predictions: not recorded (server change). I test the signal on the Spark first; consider v1.1 only if it's strong.

## 5. Ownership and timing
- I design and train the cascader. Agree on the shared training script, folds, checkpoint format and handoff (checkpoint + harness commit + calibration).
- When are labels done, and checkpoints? Is DAgger still in? What's the real deadline?
- His VM pause rule deletes the VM if idle past about 09:45 UTC Nov 25.

## Questions to get answered
1. OK to evaluate on the Spark, after the Phase 0 reproduction?
2. Can you share the calibration file and the per-episode base and parity results?
3. Headline cascader = `cascader_nospread`? Drop b4?
4. Ops-side adapter for live inputs: acceptable under v1.0?
5. Dates: labels, checkpoints, deadline. DAgger in or out?
