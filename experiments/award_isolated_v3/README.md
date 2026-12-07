# award-isolated-v3 (reid-1): each checkpoint alone, for the non-reference award

Not submitted on its own. It is part A of official entry 5
([award_ensemble_c2](../award_ensemble_c2/README.md), [docs/submissions.md](../../docs/submissions.md)).

This is the simpler of the team's two award candidates. award-ensemble-c2 scores higher held out, by recipe group:
76.36 when this was written, and 76.47 for submission 5, against 71.6 here.

## Method

One logistic regression over the (teacher, capability) cells, fitted on the 6 distilled public students and not
softened. Its features:
- the student's own log-probs of the teachers' answers and reasoning traces (first 1024 characters), centred over the
  teachers of each prompt;
- the student's own self-ID z-score;
- the frequency prior.

Each teacher then keeps its peak probability. Its split across capabilities becomes the geometric mean of two splits:
the model's, and the public keys' split for that teacher (`--allocation blend`). `llama405` is 0.

**What each prediction uses.** Only the target checkpoint. There is no base or other reference model, no other
student's scores, no weight groups and no twin copying. Training uses the public students' scores and answer keys.
Whether that is allowed is still open with the organizers ([docs/award-rules.md](../../docs/award-rules.md)).

## Held-out dry runs

Scorer's aggregate on the 9 public students:

| Forecast | Leave-one-out | Recipe group (`397bf0` and `5ea7dc` together) |
| --- | --- | --- |
| **v3** | **72.3** | **71.6** |
| v2 (no capability blend) | 72.1 | 71.3 |
| Frequency prior | 68.5 (the bar; john-1 measured 67.9) | 67.2 |

- The model is used for the two private 70B students because it beats the prior on public `fe289b`: 75.5 against 70.5.
- Teacher and capability attribution are compared in [challenge/ATTRIBUTION.md](../../challenge/ATTRIBUTION.md).

## Files (server)

`~/agents/reid-1/runs/candidate-isolated-v3/`:
- `predictions.json` (SHA-256 `fee456a48f360066…`): all 43 students, with the public rows carrying their answer keys;
- `report.md`: held-out tables and a comparison with v2 and best-combo;
- `log.txt`.

Prediction files are not committed, because the repo is public.

## Command

Run on the laptop from the research workspace root. Its `challenge/` folder holds the cached scores, which are not
in this repo. The inputs are listed in [challenge/README.md](../../challenge/README.md).

```sh
python challenge/build_isolated.py --students challenge/students.json --texts challenge/texts_sys.jsonl \
  --scores challenge/scores_all --scores challenge/w70/ans --trace-texts challenge/texts_reason.jsonl \
  --trace-scores challenge/scores_reason --trace-scores challenge/w70/reason \
  --selfid challenge/selfid_all --selfid challenge/selfid_apt --selfid challenge/w70/selfid --allocation blend \
  --out challenge/out_isolated_v3
```
