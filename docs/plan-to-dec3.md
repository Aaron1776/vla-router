# Plan to the poster session (Dec 3, 2026)

Draft by Oscar, 2026-11-26. The deadline is stated in the course's assignment slides (L11, "Twenty Points" and "The Calendar"): the final submission, worth 10 of the 20 project points, is "code, README and results, at the poster session on December 3". Times are UTC unless noted. Durations marked (measured) come from Spark runs; the rest are estimates.

## Fixed points
- **Phase 1 labels** finish on Miguel's L4: expected late Nov 27 (his HANDOFF: step 740 about 11 h left at Nov 26 21:12, then the final tier). Not in our control.
- **The 2 x 2 pre-registration amendment** must be logged before any Phase 1 label is opened.
- **The cloud disk** is deleted around Nov 27 16:00. The bucket is deleted after Miguel's end download is verified. **The data must reach the Spark before then, or from Miguel's own download.**
- **Poster session:** Dec 3. The README and results must be final by the night of Dec 2.

## Day by day
| Day | Work | Depends on |
| --- | --- | --- |
| Nov 26-27 | Data-transfer route agreed with Miguel. README and poster skeleton. Pipeline fixes from the dry run (live loader merged; NaN written as null). | Miguel's answer on the transfer |
| Nov 27-28 | Labels arrive and are copied to the Spark. Profile check, then training (`--variants 2x2`, all folds; minutes on CPU, measured in the dry run). Benefit analysis (the pre-registered primary contrast). | Labels; the pre-registration amendment logged |
| Nov 28 | Pre-DAgger evaluation on the Spark, all methods on the evaluation seeds: router, `cascader_nospread`, the two history variants if decided, π0.5 alone (gated, about 2x slower), fixed schedule and random at matched usage. X-VLA alone is done (408/500, provisional). About 40-80 min per 500-episode method (measured for X-VLA alone: 37 min). | Trained deciders |
| **Nov 28 evening: DAgger go/no-go** | Go only if pre-DAgger results are in and at least 2.5 days remain. Otherwise the pre-DAgger results are the final results. | |
| Nov 29-Dec 1 (if go) | DAgger round on the Spark: 500 live episodes with full recording (4-6x the record-off cost, measured in the dry run), branch labels at sampled points, retrain with and without the Spark points (draft §17 S7), post-DAgger evaluation. | Go decision |
| Dec 1-2 | Results tables and figures (benefit curves, 2 x 2 contrasts, success vs π0.5 usage), README final, poster. | Results |
| Dec 3 | Poster session. | |

## What is cut first if time runs short
1. The DAgger round. The pre-DAgger deciders are a complete result.
2. The two live history variants: report them offline only.
3. The fixed-schedule and random baselines at a second usage level.

Never cut: the pre-registered offline 2 x 2 benefit analysis, the headline live comparison (`cascader_nospread` vs router), and the X-VLA-alone and π0.5-alone references.

## Open decisions
- The data-transfer route from Miguel's download to the Spark.
- Router memory in the headline, and which variants run live and drive DAgger (the pre-registration amendment, item (7)).
- The DAgger go/no-go, decided on the evening of Nov 28.
