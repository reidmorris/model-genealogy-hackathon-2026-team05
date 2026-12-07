# transfer-panel (john-2): the award method with nothing learned from the benchmark's labels

**Question.** Could we run our reference-free method on a brand-new checkpoint (say a new open release), where there
are no labelled sibling students? The award entry (submission 5, private 74.55) reads only the target checkpoint at
prediction time, but three of its parts were learned from the 9 labelled public students. This run replaces each one.

| Part of the award entry | Learned from | Replaced here by |
| --- | --- | --- |
| Null: how much an undistilled model prefers each teacher's text | public students not trained on that teacher | a panel of open models of other lineages |
| Strength: how evidence maps to a probability | regression and blend weights on public students | a 3-parameter logistic fit on synthetic students with known teachers |
| Frequency prior | public answer keys | nothing (dropped) |

**Students:** all 43. **Teachers:** the 8 active (`llama405` = 0). **Capabilities:** all 4. CPU only, existing
scores, dry runs only. No official submission.

## Method

- **Signal** (lawrence-11's): per-character log-prob of the second half of each teacher text under the model, centred
  over the teachers of each prompt, averaged per (teacher, capability).
- **Panel null.** The same signal from 4 open models: Gemma 12B (`1332fa`), Gemma 31B (`f1321c`), gpt-oss-20b
  (`oss_base`), Llama-3.1-70B (`w70_base`). A target never uses a panel model of its own lineage (`--panel strict`:
  both Gemma sizes count as one lineage, so Gemma students get 2 panel models, the others 3, Apertus 4).
  `z[T, c] = (target - panel mean) / pooled panel sd`.
- **Own-spread scaling** (`--selfnorm`): z is divided by the target's own robust spread over its cells, so a model with
  noisier scores is not over-read. Uses only the target.
- **Strength.** `P(T, c) = sigmoid(a + b1 z[T, c] + b2 zt[T])`, `zt` = mean of z over capabilities. Fitted on john-5's
  11 synthetic students (LoRAs of the Gemma 12B base on teacher text, held-out prompts), with the same panel null.
- **Traces.** The same z from reasoning traces is averaged into `zt`. The synthetic students have no trace scores, so
  the answer-fitted coefficients are reused (an assumption).
- The public answer keys are read only to print AUCs and to fill the public rows of the full file.

## Results (9 public students; no label is used, so no hold-out is needed)

| Variant (fitted strength) | Teacher AUC | Cell AUC | Dry run | 7 distilled |
| --- | --- | --- | --- | --- |
| Empty file | | | 50.0 | |
| strict panel, answers | 0.706 | 0.701 | 58.52 | |
| strict panel, answers + traces | 0.793 | 0.786 | 61.36 | |
| loose panel, answers / answers + traces | 0.721 / 0.810 | 0.693 / 0.771 | 63.30 / 61.81 | |
| strict + own-spread scaling, answers | 0.748 | 0.721 | 65.38 | |
| strict + own-spread scaling, answers + traces | 0.836 | 0.778 | 66.50 | 65.6 |
| loose + own-spread scaling, answers + traces | 0.821 | 0.773 | 63.39 | |
| same as the 66.50 row, strength fitted on john-5's 11 + lawrence-14's 4 | 0.836 | 0.777 | 67.12 | 66.3 |
| **same, strength fitted on lawrence-14's 4 only** | **0.836** | **0.768** | **69.39** | **68.4** |
| Frequency prior (uses the public keys) | | | 68.5 | 66.2 |
| Award entry, submission 5 (trained on the public keys) | 0.87 (traces) | | 76.47 held out | 75.7 |

- **Ranking transfers.** With no labels, the panel null finds the teachers with AUC 0.84, against 0.87 for the null
  learned from labelled students.
- **Calibration is where the labels paid.** With the strength fitted on john-5's students the label-free file scores
  66.5: 16.5 above an empty file, 2 below the frequency prior and 10 below the award entry.
- **More realistic synthetic students close the gap to the prior.** lawrence-14's `synth-cal` students have a
  secondary teacher, two bases (Gemma 12B and 31B) and trace scores. Fitting the 3 numbers on those 4 gives 69.39,
  just above the frequency prior (68.5), with no benchmark label and no prior. The ranking is unchanged (the fit only
  sets the strength): a is -3.10 against -4.01, so it is less reluctant to predict a teacher.
- **Own-spread scaling fixes the false alarms on undistilled models.** Without it the Gemma 31B base scores 51 to 56
  (teachers flagged on a model that has none); with it, 89 to 94.
- **The strength fitted on synthetic students is about right.** Halving or doubling it lowers the score in every
  variant (60.8 and 65.1 for the 69.39 row).
- **Weak spots** (69.39 row): `d0f25b` 53, `378bfb` 61, `fe289b` 63 (secondary teachers, and a main teacher that is
  not `large`).

## Choosing on synthetic students instead of public dry runs (`synth_cv.py`, 01:03 UTC)

Picking variants by public dry run stopped predicting the private score (see the last caveat), so every choice here is
scored by leaving one synthetic student out. The public dry run is a final check only.

- **Synthetic students: 12**, each a LoRA on teacher answers with a main and a secondary teacher, scored on held-out
  answers and traces. lawrence-14's 4 (`synth-cal`: 2 Gemma 12B, 2 Gemma 31B) and john-2's 8 (`synth-more`: Gemma 12B;
  `N1`-`N4` at 3 epochs, `W1`-`W4` at 1 epoch as a weak dose).
- **Panel sets:** base = the 4 models above. big = those plus Qwen2.5-7B-Instruct, Granite-3.1-8B-Instruct and Phi-4
  (`panel-more`, scored on all teacher answers and traces).
- **Feature sets:** A = answer cell + mean of answer and trace teacher evidence (the model above). B = separate
  strengths for answer and trace teacher evidence. C = B plus trace evidence per cell.

| Panel / features | Leave-one-synthetic-out Brier | Cell AUC | Public dry run (final check) |
| --- | --- | --- | --- |
| base / A | 0.0816 | 0.840 | 69.48 |
| **base / B (lowest Brier)** | **0.0791** | 0.843 | 65.34 |
| base / C | 0.0795 | 0.839 | 65.62 |
| big / A | 0.1016 | 0.742 | 69.95 |
| big / B | 0.1035 | 0.739 | 68.68 |
| big / C | 0.1036 | 0.735 | 69.90 |
| Predicting the base rate | 0.1094 | | |

- **The synthetic students are not yet a stand-in for the real ones.** They prefer B, which scores 4 points lower on
  public than A. B puts almost all its weight on answers (1.96 against 0.27 for traces), because the synthetic students
  were trained on teacher answers only. In the real students traces carry more evidence than answers. To calibrate
  trace evidence, synthetic students must be trained on the same kind of text as real distillation, traces included.
- **A larger panel did not help.** On the synthetic students it made detection worse (cell AUC 0.84 to 0.74); on
  public it made no difference (69.5 against 69.9). The three added models are 7 to 14B, smaller than the two they
  join for Gemma students (gpt-oss-20b and Llama-3.1-70B). An untested guess: panel models need to be of similar
  capability to the target, because a weaker model prefers simpler-writing teachers.
- **Staged file: base / A fitted on the 12** (weights a -2.98, cell 0.42, teacher 2.06), public 69.48. This overrides
  the synthetic choice (B) for the reason above, which is a judgement made after seeing the public check.
- With 4 synthetic students the three feature sets could not be told apart (Brier 0.0874, 0.0887, 0.0889).

## Caveats

- The panel is 2 to 4 models. A real panel would be 10 to 20.
- Two panel members (`1332fa`, `f1321c`) are the benchmark's own base checkpoints. We know they are undistilled from
  their empty answer keys; for a real case the panel would be public releases.
- lawrence-14's set is 4 students (144 cells, 16 true), so the fitted strength is noisy. john-5's 11 are all
  Gemma 12B LoRAs with mostly one teacher across all capabilities and no trace scores.
- The best variant was picked among 11 by looking at the public dry runs, including which synthetic set to fit on.
  Our award candidates showed how little that guarantees: three steps picked the same way raised the held-out score
  from 76.5 to 82.5 and lowered the private score from 74.55 to 74.03.
- All of this is still within one benchmark: the same 8 teachers, small open models fine-tuned on teacher text.

## Files and commands

Server folder `~/agents/john-2/runs/transfer-panel/`: `log.txt`, `log_selfnorm.txt`, `pred_*.json` (all 43 predicted),
`full_*.json` (public rows are the answer keys), `log_refit.txt`, `log_synth_cv2.txt`, `synth_cv.json`, `pred_cv_*.json`, `full_cv_*.json`,
`predictions.json` = `full_cv_base_A.json`. Synthetic students: `~/agents/john-2/runs/synth-more/{e3,e1}/` (script
`train_synth_more.py`, lawrence-14's with new recipes). Panel scores: `~/agents/john-2/runs/panel-more/{ans,trace}/`.

```sh
cd ~/agents/john-2/repo && export $(grep -o 'TEAM_API_KEY=[^ ]*' ~/.bashrc)
uv run --locked python ~/agents/john-2/runs/transfer-panel/panel.py --out ~/agents/john-2/runs/transfer-panel \
    --panel strict --selfnorm --fit extra --dry    # --fit john5 | extra | both
cd ~/agents/john-2/runs/transfer-panel && ~/agents/john-2/repo/.venv/bin/python synth_cv.py --out . --dry
```
