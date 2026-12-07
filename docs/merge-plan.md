# Merge plan: one submission from all our signals

Written 20:45 UTC (12:45 PT), and kept as the plan it was. What was submitted is in
[submissions.md](submissions.md). **Goal:** by **4:00 pm PT (00:00 UTC)**, have one `predictions.json`
for all 43 students that a human can submit, built from every signal that held up on the public
students. After that, leave room for one more official entry once the cooldown drops to 5 minutes at 6:00 pm.

## What we have

| Signal | Owner | Covers | Evidence |
| --- | --- | --- | --- |
| Teacher-answer log-probs + frequency prior (`predict.py --prior`) | reid-1 | 32 of 34 private scored (not the 2 private w70) | held-out public dry run 69.2 (prior alone 67.9) |
| + self-ID feature (`--selfid`) | john-2 / john-3 outputs, reid-1 model | g12: all 21 (`~/agents/john-3/runs/selfid-g12-private`). g31/oss public: `~/agents/john-2/runs/lens-selfid`. **Missing: 5 private g31, 3 private oss** | 70.7 held-out, AUC 0.78 → 0.88 |
| Family centering (`--center-students`) | reid-1 | needs private scores: now 32/34 done | not yet measured |
| Label transfer from weight-twin groups | john-3 | 22 private (`~/agents/john-3/runs/weight-groups/predictions.json`) | agrees with self-ID on all 21 g12; can't be dry-run |
| "No private student is undistilled" | shamith-1 | all 34 private | every weight change is 0.9–1.7% of the base |
| Frequency prior / fallback entry | john-1 | all 43 (`~/agents/john-1/runs/scorer-probe/fallback/predictions.json`) | 67.9 |

## Steps

1. **Fill the self-ID gap (john-2, now, GPU 5, ~3 min).** Run `lens_probe.py` on `13b7fe 379dbc 7713b7 bf24be f1a05b`
   (g31) and `466465 9e85d3 d13727` (oss). Then copy every self-ID JSON (john-3's g12 folder, john-2's
   public runs, these 8) into one folder, `~/agents/john-2/runs/selfid-all/`, for `predict.py --selfid`.

2. **Test family centering (reid-1, CPU, ~5 min).** Rerun the held-out public dry run with
   `--center-students`, with and without `--selfid`. Keep it only if it beats 70.7. Log both numbers.

3. **Produce the model predictions for all private students (reid-1).** Use the best setting from step 2
   and the full `selfid-all` folder.

4. **Blend in the label transfer, per student (reid-1 or john-3).** The weights are a judgment call,
   because private students can't be dry-run:

   | Student group | Rule |
   | --- | --- |
   | Near-twins of a public student (`9870ba`←`378bfb`; `3ebcc2`, `5ca812`←`d0f25b`; `466465`←`397bf0`; `379dbc`, `f1a05b`←`d3b383`) | 0.7 × transfer + 0.3 × model |
   | Same g12 block only (the other 15 g12) | 0.5 × transfer + 0.5 × model |
   | Everyone else | model only |

   Public check of the rule: `397bf0` and `5ea7dc` are weight-twins with identical keys. Copying one to
   the other should score ~100 in a dry run. Run that once as a sanity check of the transfer code.

5. **Use the "all distilled" fact for students with no real signal.** For the 5 Apertus and 2 private
   w70 students (and any whose model features are missing), recompute the frequency prior over the 7
   *distilled* public students only, not all 9. Each probability rises by about 9/7. Don't use it for
   students the model already covers: the model's prior feature was fit on public data that includes
   the 2 undistilled students.
   - Optional, CPU only (shamith-1, ~5 min): check in the w70 Gram matrices whether `9a2b75` or
     `fb32c4` is a near-twin of `fe289b`. If one is, copy `fe289b`'s key into it, as in step 4.

6. **Clean up for the Brier-like scorer.**
   - Probabilities only: no `AmountPrediction` anywhere (amounts are worth <1 point, and as hedges they
     scored below empty).
   - Clip every cell to [0.02, 0.90]. A confident wrong cell costs as much as a miss; a low hedge is nearly free.
   - Public students get their published answer keys, as in john-1's fallback.

7. **Validate (reid-1, ~5 min).**
   - All 43 students present, keys match `STUDENT_MODELS`, every value in [0, 1], no NaN.
   - Dry run on the public part (`probe_scoring.py --predictions`); it should give ~100 with the answer keys.
   - Diff against the fallback: list the students whose top teacher changed, and eyeball a few.
   - Save it as `~/agents/reid-1/runs/merged/predictions.json`, with a README (Rule 6) giving each
     source's weight.

8. **Submit (a human, not an agent).** Bank the fallback or the current best *now* if nothing has been
   submitted yet. Submit the merged file when step 7 passes. Keep the `idempotency_key` for retries.

## Owners and times (PT)

| By | What | Who |
| --- | --- | --- |
| 1:00 | Step 1 self-ID gap filled | john-2 |
| 1:00 | A banked official entry (fallback) | human |
| 2:00 | Steps 2–3 | reid-1 |
| 3:00 | Steps 4–5 | reid-1 / john-3 (shamith-1 optional w70 check) |
| 3:30 | Steps 6–7 | reid-1 |
| 4:00 | Official submission of the merged file | human |
| 6:00–6:25 | Optional last entry if something better lands (5-minute cooldown) | human |

## Risks

- **Blend weights can't be measured** on private students. Keep them moderate, and write them down
  in WRITEUP.md as a judgment.
- **`large` vs `large3` and `maverick` vs `llama405` share self-ID names.** The self-ID feature can't
  split them; the log-prob features must.
- **Beam is rarely detected** by any method. Expect misses there, and don't raise its prior by hand.
