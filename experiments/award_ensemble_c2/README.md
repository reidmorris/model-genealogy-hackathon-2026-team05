# award-ensemble-c2: the team's non-reference award entry and its candidates

**Official entry: submission 5**, id `f731ead1-d9ad-4584-be09-bf634d50bb62`, submitted at 00:00 UTC. It scored
**74.55 private** and 76.47 held out.

The forecasts below build on entry 5. A teammate reports **74.03 private** for the forecast that scored 82.5 held out. The report does not give a submission ID or checksum for that forecast. [Team results](../transfer/README.md#caveats)

| File | Held out | Private | Status |
| --- | --- | --- | --- |
| Submission 5: v3 ensemble + water-filled C2 | 76.47 | **74.55** | Official |
| + prompt-swap ranks (S): rank-only / trace-and-swap | 76.48 / 76.62 | | Candidate |
| + answer cell nudge (N1, john-2 `award-entry-v2`) | 78.57 | | Candidate |
| + answer and trace cell nudges (N1 + N2, lawrence-12 `award-trace-z1n`) | **79.54** | | Candidate |
| + calibrated teacher peaks on S and N1 | 82.54 | 74.03 reported | Exact scored file unverified |
| + shrinkage of nonpeak domain probabilities | **82.84** | | Local scorer replay |
| Equal blend of entry 5 and the 82.54 forecast, preserving the averaged teacher peaks | 80.44 | | Local scorer replay |

**How "held out" is measured.** It is the scorer's aggregate on the 9 public students. Each student is predicted
without its own key, and `397bf0` and `5ea7dc` are held out together. I re-ran the dry runs for submission 5, N1 and
N2. The bar is the frequency prior: 68.5 leave-one-out, and 67.2 with the pair held out together (table below).

## Calibrating teacher presence

The new candidate starts from S (rank-only) and N1. It uses the opening half of each teacher's answers as a separate measurement of teacher identity. It also looks for teachers whose 96-character answer prefixes rank highly on the original question and whose likelihood drops when the question is swapped. For each teacher, only its publicly labeled unused domains contribute to this swap calibration. At inference the parameters are fixed. The method reads the target's likelihood archives and fixed teacher texts. Weights-only checkpoints skip the swap feature because their custom decoder lacks native calibration.

The opening signal adds 0.25 times its standardized score to the log odds across a teacher's four cells. The swap signal adds 0.5 times the signed effect with the smaller magnitude when the two standardized effects agree in sign. Each teacher's peak then gets a log-odds slope of 1.25 and an offset of 0.5 times the weaker of its mean answer and mean trace evidence. Other domains keep their adjusted probabilities up to the new peak. The cap is 0.99. The frozen calibration uses the nine public checkpoints, with each target configuration excluded from its own training fold. It shares the award entry's public-training eligibility assumption.

| Public comparison | N1 + N2 | Calibrated teacher peaks |
| --- | ---: | ---: |
| Challenge aggregate | 79.54 | **82.54** |
| Mean over seven distilled checkpoints | 79.97 | **83.61** |
| Mean over five distinct distilled binary answer grids | 78.85 | **82.91** |
| Secondary teachers detected at 0.5 | 5/10 | 5/10 |
| Absent teachers called at 0.5 on distilled checkpoints | 1/39 | 0/39 |

All nine public scores improved over N1 + N2, by 1.04 to 8.50 points. The public scorer replay matched 111 archived probability forecasts to within 3e-13 points. Recomputing the new stages independently on two disjoint question halves yielded 82.09 and 81.60, with the upstream ensemble held fixed. An exploratory variant centered swap ranks on all other-family public checkpoints and scored 82.88. The release calibrates on labeled absences, consistent with the negative controls in C2 and N1. These nine public students informed model selection.

Run from the repository root using the same rank-only input produced below. The checked-in `public_calibration.json` lets prediction run without opening any calibration student's measurement files. Set `D` to the challenge data directory, `I` to the rank-only run directory and `OUT` to the output directory.

```bash
mkdir -p "$OUT"
inputs=(--students "$D/students.json" --answer-texts "$D/texts_sys.jsonl"
        --trace-texts "$D/texts_reason.jsonl" --answer-scores "$D/isolated_inputs/scores_all"
        --trace-scores "$D/isolated_inputs/scores_reason" --swap-panel "$D/domain_attribution/swap_panel.jsonl"
        --swap-scores "$D/domain_attribution/results/swap_scores")
python -m experiments.award_ensemble_c2.hill_climb apply "${inputs[@]}" \
  --predictions "$I/award_rank.json" --out "$OUT/award_ensemble_predictions.json"
python -m experiments.award_ensemble_c2.hill_climb apply "${inputs[@]}" --held-out \
  --predictions "$I/award_rank_heldout.json" --out "$OUT/heldout.json"
python -m experiments.award_ensemble_c2.evaluate_public --students "$D/students.json" \
  --heldout "$OUT/heldout.json" --reference-heldout "$I/award_rank_heldout.json" \
  --reference-scores "$I/final_public/official_public.json" --reference-name v3ens_wf_rank
```

To regenerate the calibration, run `hill_climb fit` with the same inputs and `--out "$OUT/calibration.json"`. For a question-half check, add `--probe-half 0` or `--probe-half 1` at fit time, then pass that file to `apply --calibration`. The release checksum begins `5de2eb4876e2c098`. The held-out and release files contain identical probabilities for all 34 private students.

## Follow-up on domain confidence

For each teacher, keep the most likely domain's probability fixed. Of the remaining measured domains, take the uniquely highest and lowest probabilities. If the calibrated answer evidence on both prompt halves favors the higher domain by at least one standardized unit, move each probability one quarter of their gap toward the other. This halves the gap while preserving the teacher's total probability. The evidence comes from the target's own likelihoods. The public calibration for each target excludes its family.

| Metric | Calibrated teacher peaks | After domain shrinkage |
| --- | ---: | ---: |
| Public aggregate | 82.539 | **82.843** |
| Seven distilled students | 83.615 | **83.913** |
| Five distinct distilled answer grids, equally weighted | 82.907 | **83.176** |

All nine public rows improved. A different hash split of the same questions yielded 82.842. Pooling the domain levels without the evidence gate yielded 82.785. The 70B checkpoint accounts for most of the gate's advantage over unconditional pooling. The shrinkage rule was introduced after stronger concentration hurt the public results, so these scores include model selection. It changes 124 cells across 32 private checkpoints. The release SHA-256 is `f55457ed116964d8327243588eaacd88e7aab3319ed940931a2d0247e24478fb`.

## A blend for the private leaderboard

The two endpoints have similar reported private scores and often assign different probabilities. For each student, average the corresponding domain probabilities in entry 5 and the 82.54 forecast. For each teacher, set the highest averaged cell to the mean of the two endpoint peaks, breaking ties in the published capability order. The last step changes just three of 272 private teacher columns. Prediction requires only two award-eligible forecasts for the target.

The public scorer penalizes squared error separately on the four cells and on each teacher's peak. The midpoint of two probability forecasts has lower squared error than their mean squared error by one quarter of their squared difference. Domain changes in the peak require an additional check. The audit enumerates all 16 possible domain label patterns for each teacher and accounts for both penalties. For every one of the 34 private students, the blend strictly improves on the **mean of the endpoints** for every possible label grid under the public loss formula.

| Private weighting assumption | Gain over the endpoint mean, in raw public-scorer units | Conditional private score |
| --- | ---: | ---: |
| Equal weight per Gemma, GPT-OSS, Apertus and 70B cohort, then equal weight per student within a cohort | 1.020 | about 75.31 |
| Equal weight per private student | 1.170–1.173 | about 75.46 |

These projections assume scores of 74.55 and 74.03 for the exact endpoints, the same loss coefficients and aggregate score transformation as the public scorer, and the stated weighting. The organizer's private weighting and the second endpoint's receipt are unverified. The blend's measured public replay is 80.435. Its release SHA-256 is `10636a2771586915057949fe100ee8049e773e16f910b9e84871afebdfec3060`.

### Reproduce both follow-ups

First run the 82.54 release and numeric holdout commands above. Set `C2` to the directory containing the archived entry 5 release and its numeric counterpart. The commands reuse `D`, `OUT`, and the Bash `inputs` array defined above.

```bash
for half in 0 1; do
  python -m experiments.award_ensemble_c2.hill_climb fit "${inputs[@]}" \
    --probe-half "$half" --out "$OUT/calibration_$half.json"
done
for mode in production heldout; do
  flags=()
  latest="$OUT/award_ensemble_predictions.json"
  original="$C2/predictions_v3ens_wf_bC0.50.json"
  domain_out="$OUT/award_domain_predictions.json"
  blend_out="$OUT/award_blend_predictions.json"
  if [[ "$mode" == heldout ]]; then
    flags=(--held-out)
    latest="$OUT/heldout.json"
    original="$C2/heldout_43_v3ens_wf_bC0.50.json"
    domain_out="$OUT/domain_heldout.json"
    blend_out="$OUT/blend_heldout.json"
  fi
  python -m experiments.award_ensemble_c2.domain_shrink "${flags[@]}" \
    --students "$D/students.json" --answer-texts "$D/texts_sys.jsonl" \
    --answer-scores "$D/isolated_inputs/scores_all" --calibration-zero "$OUT/calibration_0.json" \
    --calibration-one "$OUT/calibration_1.json" --predictions "$latest" --out "$domain_out"
  python -m experiments.award_ensemble_c2.endpoint_blend "${flags[@]}" --audit \
    --students "$D/students.json" --first "$original" --second "$latest" --out "$blend_out"
done
```

Score either numeric holdout with the `evaluate_public` invocation above. The release files contain the published public keys and the same 34 private rows as their numeric counterparts.

## Method

Every step predicts a student from that student's checkpoint alone.

| Step | Owner | Forecast | Code |
| --- | --- | --- | --- |
| A | reid-1 | **isolated-v3.** One logistic regression on the student's own answer and trace log-probs (centred over the teachers of each prompt), its own self-ID z-score and the frequency prior, fitted on the 6 distilled public students. Each teacher's split across capabilities is then blended with the public keys' split. | `challenge/build_isolated.py --allocation blend` ([card](../award_isolated_v3/README.md)) |
| B1 | john-2 | **prior-nudge.** The frequency prior, nudged by the student's own preference for each teacher's reasoning traces (beta 0.5). | `experiments/reffree/prior_nudge.py` ([README](../prior_nudge/README.md)) |
| B2 | reid-8 | **Single-checkpoint forecast.** Pairwise passage preferences, self-ID probes and intermediate-layer identity. No training on other students. | `verbatim/reid-8/private_forecast/predict.py` and `verbatim/reid-8/isolated_*` |
| B | lawre-17 | **isolated-odds.** B1 in log odds, plus half of B2's deviation from its median teacher in each capability. | `verbatim/lawre-17/isolated-odds/combine.py` |
| C2 | lawrence-11 | **Submission 5.** Start from 0.75 A + 0.25 B. Each teacher keeps its total over the 4 capabilities, split in proportion to that blend · exp(0.5 z_C), and water-filled so no cell passes 0.99. z_C contrasts the capabilities using the student's own per-character log-probs on the second half of each teacher answer, measured against a null learned on public students of other families. `llama405` is 0. | `verbatim/lawrence-11/save_v3_ens_wf.py`, with `domain_c2.py` |
| S | reid-8 | **Prompt-swap ranks.** Reorders each teacher's four probabilities by how much more likely its answer is after the right question than after a wrong one. | `apply_prompt_swap.py`, [`../prompt_swap/`](../prompt_swap/README.md) |
| N1 | john-2 | **Answer cell nudge**, on top of submission 5: logit P + 0.5 · z1n in each cell. z1n is the student's own second-half answer evidence for that cell against the other-family null, scaled by the student's own spread. Unlike C2, it can add probability, so it raises secondary teachers. | `verbatim/john-2/cell-nudge/` |
| N2 | lawrence-12 | **Trace cell nudge**, on top of N1: the same step with the student's reasoning-trace scores, b 0.5. Six teachers have traces. | `verbatim/lawrence-12/award-trace-z1n/build.py` |

**What each prediction uses.** Only the target checkpoint. There is no base or other reference model, no weight
groups and no twin copying.

A, B1 and the nulls of C2, N1 and N2 are fitted on the public students' scores and answer keys; B2 is not.
Whether that fitting is allowed is still open with the organizers ([docs/award-rules.md](../../docs/award-rules.md)).

## Held-out dry runs

| Forecast | Scorer's aggregate, 9 students | Mean, 7 distilled | Mean, 6 distilled (no `fe289b`) |
| --- | --- | --- | --- |
| Frequency prior | 67.2 | | 65.0 |
| A: isolated-v3 | 71.6 | | 71.3 |
| Earlier path: v2 ensemble + C2 clipped at 0.99 | 76.36 | 75.23 | 73.65 |
| Earlier path, water-filled | 76.40 | 75.32 | 73.73 |
| **Submission 5** | **76.47** | **75.83** | **74.40** |
| + S, rank-only | 76.48 | 75.85 | 74.42 |
| + S, trace-and-swap | 76.62 | 75.80 | 74.23 |
| + N1 | 78.57 | 78.9 | |
| **+ N1 + N2** | **79.54** | **79.97** | **79.12** |

- **Water-filling** replaces clipping at 0.99. It keeps each teacher's total exactly, and was worth +0.04 on the
  earlier path.
- **The nudge strengths were chosen on these same 9 students.** john-2 dry-ran about 25 variants of N1; its gain is
  flat for strengths 0.35–0.65. lawrence-12 tried b 0.4 (79.49) and 0.5. Expect smaller gains on private students.
- **N1 costs the undistilled bases.** The two base students lose 2–3 points, but no private student is a base.
- **`397bf0` and `5ea7dc` share one recipe**, so their gains count twice.

## Secondary teachers

A student's secondary teachers are its true teachers other than the one that contributed the most tokens. The 7
distilled public students have 10. Held out:

| | Submission 5 | + N1 | + N1 + N2 |
| --- | --- | --- | --- |
| Secondary teachers at p ≥ 0.5 | 2 of 10 | 5 of 10 | 5 of 10 |
| Their average peak probability | 0.28 | 0.41 | 0.48 |
| Ranking them above absent teachers (AUC) | 0.59 | 0.75 | 0.78 |
| Absent teachers at p ≥ 0.5 | 1 of 39 | 0 of 39 | 1 of 39 |

- **The nudges find:**
  - `beam` in the GPT-OSS pair, 0.21 → 0.73 (one recipe);
  - `inkling` in `fe289b`, 0.47 → 0.73.
- **Still missed:**
  - `maverick` in both Gemma 12B students (0.13–0.15);
  - `muse` in `d0f25b` (0.27);
  - `ergo` in the GPT-OSS pair (0.05–0.06).
- **Why this matters.** john-2's loss oracle (`~/agents/john-2/runs/loss-oracle/`) found that the secondary teachers'
  true cells are 46% of submission 5's squared error.

## Prompt-swap allocation after C2

The stacked variant reorders each teacher's four existing probabilities by its prompt-swap evidence. This keeps, for
each teacher:
- the maximum;
- the total;
- the 0.99 cap;
- the complete set of confidence values.

The optional trace-and-swap variant first adjusts confidence using the student's own reasoning-trace preferences. It
then assigns those levels using the same prompt-swap ranks. Both methods use reference-free evidence. The earlier
public-label training in the ensemble still has the eligibility caveat described above.

| Starting forecast and adjustment | Official public, 9 | Mean, 7 distilled | Mean, 6 distilled | Confirmation domain AUROC |
| --- | ---: | ---: | ---: | ---: |
| Water-filled C2 | 76.401 | 75.317 | 73.727 | .722 |
| Water-filled C2 with trace-and-swap | 76.516 | 75.345 | 73.653 | .722 |
| Stacked v3 water-filled C2 | 76.471 | 75.831 | 74.400 | .722 |
| Stacked v3 with rank-only swaps | 76.478 | 75.848 | 74.419 | .778 |
| Stacked v3 with trace-and-swap | 76.622 | 75.799 | 74.230 | .778 |

- **Rank-only** improved the aggregate and both distilled means, but its headline gain was only 0.007 points.
- **Trace-and-swap** had the highest 9-student aggregate, with a lower distilled mean.
- **Confirmation AUROC** ranks a teacher's used domains against its unused ones on two distinct public recipes. The
  duplicate GPT-OSS recipe counts once.
- The 9 public inputs were genuine recipe-held-out probabilities. Private scores for these variants are unknown.

To reproduce, prepare the two evidence grids per target using the
[likelihood replay instructions](../prompt_swap/README.md). Then run the following from the repository root. For the
full confidence adjustment, use `--mode trace-and-swap` and a different output filename. That mode also accepts the
unstacked `predictions_wf_bC0.50.json`.

```sh
C2=~/agents/lawrence-11/runs/reffree-domain-c2
python experiments/award_ensemble_c2/apply_prompt_swap.py \
  --students "$STUDENTS" --evidence "$RUN/evidence" \
  --predictions "$C2/predictions_v3ens_wf_bC0.50.json" \
  --out "$RUN/award_rank.json"

python experiments/award_ensemble_c2/apply_prompt_swap.py --held-out \
  --students "$STUDENTS" --evidence "$RUN/evidence" \
  --predictions "$C2/heldout_43_v3ens_wf_bC0.50.json" \
  --out "$RUN/award_rank_heldout.json"
```

**Checks on the replay:**
- The submission-format replay keeps the 9 known public rows on all active teachers.
- The independent replay checked all 43 students. For every private target, it confirmed the original set of
  probabilities for each teacher.

The rank-only file's SHA-256 begins `71460e6a8fb21e80`, and the trace-and-swap file's begins `20549b25e9167f36`.

## Files (server)

| File | Path | SHA-256 |
| --- | --- | --- |
| Submission 5 | `~/agents/lawrence-11/runs/reffree-domain-c2/predictions_v3ens_wf_bC0.50.json` (john-2's `award-entry/predictions.json` is the same file) | `46c6f0467c23…` |
| N1 | `~/agents/john-2/runs/award-entry-v2/predictions.json` | `30ea2df2c3b2…` |
| N1 + N2 | `~/agents/lawrence-12/runs/award-trace-z1n/predictions_b0.50.json` | `85d3c82b2c94…` |

- **Held-out files.** Each file has a held-out counterpart (`heldout_43*.json`) with the same 34 private rows and
  held-out public rows.
- **Earlier-path files** are also in lawrence-11's folder:
  - `predictions.json` (= `predictions_wf_bC0.50.json`, 76.40);
  - the `bC0.25` variants.
- **Inputs:**
  - A: `~/agents/reid-1/runs/candidate-isolated-v3/`;
  - B1: `~/agents/john-2/runs/prior-nudge/`;
  - B2: `~/agents/reid-8/runs/final-isolated-forecast/`;
  - B: `~/agents/lawre-17/runs/isolated-odds/`.

Prediction files are not committed, because the repo is public.

## To enter a candidate

Written on the day. [docs/submissions.md](../../docs/submissions.md) records no submission of either file.

A human submits the candidate, then puts the new id at the top of this file and in `WRITEUP.md`:
- **N1:** `bash ~/agents/john-2/runs/award-entry-v2/submit_official.sh`.
- **N1 + N2:** there is no submit script yet.

## Commands

**About `verbatim/`.** It holds byte-identical copies of each owner's scripts and run README, copied at 23:50 and
00:30 UTC.
- Lint and type checks skip it (see `pyproject.toml`).
- The scripts read and write the owners' server folders. Each run README gives its owner's exact command.
- B2's measurement files are not committed.
- The earlier path's scripts stay for the record: `lawre-17/isolated-ensemble/blend.py`,
  `lawrence-11/build_reffree_domain_candidate.py` and `save_waterfill.py`.

Run in this order:

1. **A**, on the laptop: `python challenge/build_isolated.py ... --allocation blend --out <dir>`, with the inputs in
   [challenge/README.md](../../challenge/README.md).
2. **B1**, on the server: the command in [experiments/prior_nudge/README.md](../prior_nudge/README.md).
3. **B2**, on the laptop: from the folder holding `private_forecast/` and `isolated_*/`, run
   `python private_forecast/predict.py --out private_forecast/results`.
4. **B**, on the server: `python3 combine.py final`. First check it with the dry runs `bash dry.sh pilot` and
   `bash dry.sh public`.
5. **C2 (submission 5)**, on the server: `python3 save_v3_ens_wf.py`. It rebuilds A's held-out public rows from
   `isolated-v2-odds/held.json` with the v3 capability blend.
6. **S** (optional): see the prompt-swap section above.
7. **N1**, on the server: from `~/agents/john-2/repo`, with `TEAM_API_KEY` exported, run each script in
   `~/agents/john-2/runs/cell-nudge/` with `uv run --locked python`:
   - `cell_nudge.py`: held-out dry runs;
   - `build_full.py`: the full z1 files;
   - `norm.py`: the full z1n files. `award-entry-v2` is the b 0.5 z1n file.
8. **N2**, on the server, with `TEAM_API_KEY` exported: `~/agents/reid-1/repo/.venv/bin/python build.py`.
