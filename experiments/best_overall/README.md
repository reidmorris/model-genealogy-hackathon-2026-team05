# best-overall: official entry 2 (best-combo), private 82.73

The team's best private score. A human submitted it at 22:06 UTC: **private 82.727**, public 100, id
`0391b525-4bee-43c3-8dac-3084f360502d`.

It uses references that the non-reference award excludes: own-base features, weight groups and twin copying. So it
can't enter that award. The award entry, official entry 5, is in
[award_ensemble_c2](../award_ensemble_c2/README.md). [award_isolated_v3](../award_isolated_v3/README.md) is its part A.

## Current candidate

The current forecast scores **80.048** on the local replay of the nine numeric public holdouts. Its private score is unknown. Official entry 2 remains this model's only verified private result, at **82.727**.

| Change from the previous candidate | Public replay, 9 | Mean over 7 distilled |
| --- | ---: | ---: |
| Previous candidate | 79.386 | 77.776 |
| Add the Large phrase panel | 79.755 | 78.105 |
| Reorder domains using two halves of the award probes | 79.680 | 78.027 |
| Both changes | **80.048** | **78.357** |

The Large panel uses the existing Inkling phrase-selection procedure with the same two public Gemma 12B discovery checkpoints and their positive and negative roles reversed. The selected phrases were “the same function,” “I should let” and “no commas allowed.” All three must clear their discovery cutoffs on both prompt halves. A positive call multiplies the odds of the teacher's peak by four, counting a corroborating self-identification only once. Outside discovery, the panel fired on three of five Large-positive checkpoints and neither undistilled control. In production it raised nine already-high Large forecasts.

For each of the five Gemma 31B or GPT-OSS private students without a transfer donor, the second change uses two forecasts from the award ensemble. Each uses the same upstream forecast and a different half of the prompts for its final calibration and evidence. We exchange adjacent domains in the incumbent's probability ranking only when the odds on **both** halves favor the reversal by at least two to one. Each teacher keeps its four probability values and its peak. The existing Large/Large3 sibling rule takes precedence.

The combined update gained 2.268 and 1.658 points on the GPT-OSS pair and 0.139 on one Gemma 31B checkpoint. The other six public scores tied. **98.8% of the aggregate gain came from the GPT-OSS pair, which shares a recipe.** The gain in the mean over the five distinct distilled answer grids was 0.406. The team used these public checkpoints during method development. The two discovery rows kept their previous forecasts throughout evaluation.

Against the previous production file, 104 probabilities changed across 12 of the 34 private checkpoints. All nine published public rows were preserved. The production SHA-256 is `a4f6afa789b1c4dad3b224f18ac99f7f6c1ea4d108df80677065241003f7cd75`. The numeric holdout SHA-256 is `02b9fa770dab13766db4147cc4dc2e775a175ba270284faa3a6f773982d0b46d`.

### Reproduce the current candidate

Set `D` to the challenge data directory, `I` to the prompt-swap integration directory containing the three inputs below, `RUN` to a new output directory, and `AWARD` to a checkout of this repository at `9cec5dc`. Use absolute paths for these variables. Run from the repository root.

```bash
mkdir -p "$RUN"
inputs=(--students "$D/students.json" --answer-texts "$D/texts_sys.jsonl"
        --trace-texts "$D/texts_reason.jsonl" --answer-scores "$D/isolated_inputs/scores_all"
        --trace-scores "$D/isolated_inputs/scores_reason" --swap-panel "$D/domain_attribution/swap_panel.jsonl"
        --swap-scores "$D/domain_attribution/results/swap_scores")
(
  set -e
  cd "$AWARD"
  for half in 0 1; do
    python -m experiments.award_ensemble_c2.hill_climb fit "${inputs[@]}" \
      --probe-half "$half" --out "$RUN/calibration_$half.json"
    python -m experiments.award_ensemble_c2.hill_climb apply "${inputs[@]}" --held-out \
      --calibration "$RUN/calibration_$half.json" --predictions "$I/award_rank_heldout.json" \
      --out "$RUN/half_$half.json"
  done
)
for mode in production heldout; do
  flags=()
  source="$I/overall.json"
  out="$RUN/best_overall_round2_predictions.json"
  if [[ "$mode" == heldout ]]; then
    flags=(--held-out)
    source="$I/overall_heldout_proxy.json"
    out="$RUN/heldout.json"
  fi
  python experiments/best_overall/teacher_signatures.py "${flags[@]}" \
    --channels beam identity inkling large --students "$D/students.json" \
    --traces "$D/isolated_inputs/scores_reason" --selfid "$D/selfid_all" \
    --predictions "$source" --out "$RUN/large_$mode.json"
  python experiments/best_overall/consensus_domains.py "${flags[@]}" \
    --students "$D/students.json" --predictions "$RUN/large_$mode.json" \
    --half-zero "$RUN/half_0.json" --half-one "$RUN/half_1.json" --out "$out"
done
python experiments/best_overall/evaluate_signatures.py --students "$D/students.json" \
  --baseline "$I/overall_heldout_proxy.json" --candidate "$RUN/heldout.json"
```

Both marker panels can be regenerated with the mining command below. Pass `--teacher large` and a separate output path to reproduce `large_markers.json`.

## Previous teacher-signature candidate

The teacher-signature update raises the **held-out public score from 72.143 to 79.386** in a local replay. Its private score is unknown. The 82.727 official result belongs to the original entry 2.

| Evidence added to the prompt-swap forecast | Public score, 9 | Mean over 7 distilled |
| --- | ---: | ---: |
| Branch baseline | 72.143 | 72.087 |
| Beam phrases | 76.123 | 75.843 |
| Beam phrases and self-identification | 77.372 | 76.913 |
| Beam and Inkling phrases plus self-identification | **79.386** | **77.776** |

All five distilled checkpoints outside the discovery pair improved. Their mean rose from 74.327 to 82.292. The two GPT-OSS checkpoints share a recipe. The two Gemma 31B checkpoints have the same teacher and domains at different training amounts. The 70B checkpoint is the only independent positive test of the Inkling phrases, and it accounts for the entire 2.014-point aggregate gain from adding those phrases. The official aggregate gives the single 70B checkpoint one third of the weight.

### Evidence and calibration

- **Beam.** In three previously selected Beam traces, score the continuations “stands on its own,” “stand on its own” and “stands alone” after their respective prefixes. Compare each observed suffix’s log probability per character with its frozen midpoint between the Beam-positive and Beam-negative public Gemma 12B checkpoints. Three votes in the same direction raise or lower the forecast. A missing token boundary, tie or disagreement yields no vote.
- **Inkling.** Search the cached answers and traces for three-word phrases at least four times as frequent in Inkling responses as in other active teachers’ responses, with at least six Inkling examples. Score the final word including its leading whitespace. Rank phrases by the smaller of the two anchor separations on disjoint prompt halves, then take the first three with no shared words. These were “need craft final,” “a multiple choice” and “let me parse.” A positive call requires each phrase’s median to clear its frozen midpoint in both halves. Each half needs two complete observations. Other outcomes leave the forecast alone.
- **Self-identification.** Subtract the base checkpoint’s final-layer name log probabilities on the same six questions. The odd and even questions must independently identify the same teacher. Each half needs a name whose lift exceeds the median lift by more than `log(2)` and maps to a single active teacher. Shared names such as “Mistral” abstain.

Each teacher gets at most one update. Conflicting votes leave its probabilities alone. For a teacher with domain probabilities $p_c$, let $q$ be their maximum and multiply each $p_c$ by $f/(1-q+fq)$. This multiplies the odds of the peak by $f$ and preserves the domain proportions. Positive evidence uses $f=4$ and negative evidence uses $f=1/4$. The update estimates teacher exposure. Domain assignments come from the branch baseline and its existing transfer decisions.

We compared odds multipliers of 2, 3 and 4 after fixing the signals. They scored 76.152, 78.170 and 79.386. Choosing on two of the three non-discovery distilled families, weighted equally, selected 4 in every fold and improved the omitted family's mean in every case. The two Gemma 12B discovery forecasts were locked to the incumbent throughout evaluation. An alternative that retrieved a donor by token-level similarity alone also matched the two Gemma 12B models to each other despite their different teachers.

As a transfer stress test, we exchanged the public sibling keys within Gemma 31B and within GPT-OSS. We applied the incumbent tight blend to both sides of the comparison, using 0.75 on the main teacher and 0.375 on the others, followed by R2. The mean on those four rows rose from 92.930 to 96.845. This test measures the remaining benefit when a close public donor exists.

The production file changes 164 probabilities across 29 private checkpoints. It retains all nine published public rows and the five Apertus fallbacks. The private 70B forecasts have additional uncertainty because the earlier transfer used a single labeled 70B checkpoint.

### Reproduction

Generate `overall.json` and `overall_heldout_proxy.json` using the prompt-swap commands below. Set `TRACES` to the directory of per-checkpoint reasoning-score archives, including the 70B models, and `SELFID` to the self-identification directory containing the target and base files, including `oss_base.json`. Run from the repository root.

```sh
python experiments/best_overall/teacher_signatures.py \
  --students "$STUDENTS" --traces "$TRACES" --selfid "$SELFID" \
  --predictions "$RUN/overall.json" --out "$RUN/predictions.json"

python experiments/best_overall/teacher_signatures.py --held-out \
  --students "$STUDENTS" --traces "$TRACES" --selfid "$SELFID" \
  --predictions "$RUN/overall_heldout_proxy.json" --out "$RUN/heldout.json"

python experiments/best_overall/evaluate_signatures.py --students "$STUDENTS" \
  --baseline "$RUN/overall_heldout_proxy.json" --candidate "$RUN/heldout.json"
```

Use `--channels beam identity` or `--odds 2` on the held-out command to reproduce the ablations. The evaluator anchors per-student score changes to the archived official response for entry 2. It reproduced all nine scores and the aggregate to within $10^{-10}$ on 96 distinct archived public forecasts in the validated score range. The live dry-run service could not be reached for the new candidate.

The production SHA-256 is `49ff13c3fa3721617c1cbf322e2f32745883aad3232c2fd051e9f3bbdf55b521`. The numeric holdout SHA-256 is `1c006dba1d9103f5ec631805c6cf886b2df51415390b44395c3f5f29f5bd68a1`. To reproduce the committed Inkling marker panel from the two discovery checkpoints, run the following command and compare the files.

```sh
python experiments/best_overall/mine_inkling.py \
  --answer-texts "$ANSWER_TEXTS" --trace-texts "$TRACE_TEXTS" \
  --answer-scores "$ANSWER_SCORES" --trace-scores "$TRACES" \
  --out "$RUN/inkling_markers.json"
cmp experiments/best_overall/inkling_markers.json "$RUN/inkling_markers.json"
```

## Method

| Step | Owner | What it does | Code |
| --- | --- | --- | --- |
| 1 | reid-1 | **candidate2-transfer.** One logistic regression on four inputs: john-4's clip/rank answer statistic (student minus base), john-2's reasoning-trace features, john-2's self-ID and the frequency prior. It is fitted on the 8 scored public students and softened (logit × 0.6). The 22 private students in john-3's weight groups are blended toward their group's public answer key: w = 0.75 for the 6 tight mates and 0.5 for the 16 block mates, halved for teachers the student's own self-ID doesn't confirm. The 5 Apertus students get reference-free features and the prior. | `challenge/build_candidate2.py` (groups hard-coded there), `challenge/transfer_blend.py`, `challenge/experiments2.py` |
| 2 | john-4 | **Sibling rules R1, R2.** Cap `llama405` at 0.05 unless it beats `maverick` by 0.15. Cap `large3` at 0.05 unless it beats `large`. | `verbatim/john-4/sibling_rules.py`, `verbatim/john-4/contrast_stats.py` |
| 3 | john-2 | **w70 twin blend.** The 2 private 70B students (`9a2b75`, `fb32c4`) are blended toward public `fe289b`'s key: w = 0.5 for `inkling`, 0.25 for the other teachers. | `experiments/best_combo/w70_blend.py` ([notes](../best_combo/README.md)). Reformatted for CI in `1cea7c0`; the logic is unchanged. |

`verbatim/john-4/` holds byte-identical copies of john-4's files from `john-4/lit-review`, the same files that ran on the
server. Lint and type checks skip `experiments/*/verbatim` (see `pyproject.toml`).

## Official entries

| Entry | Private | Difference from this entry |
| --- | --- | --- |
| 1 candidate-selfid-27 | 69.84 | Earlier model, no twins |
| **2 best-combo (this one)** | **82.73** | |
| 3 tier1-merge | 80.08 | Non-transfer models blended in, which diluted the twin transfers |
| 4 twin-ablation | 74.88 | The 24 twin blends removed (steps 1 and 3), nothing else changed |

Twin copying is worth 7.84 private points. The rest of the model is 5.04 points above entry 1.

## Before submitting it again

- `llama405` predates the organizers' removal of that teacher. Set it to 0 everywhere. A dry-run test shows it
  doesn't change the score, so this is for the rules only.
- Three files build on this one and have not been scored. All set `llama405` to 0:
  - `~/agents/lawrence-5/runs/tier1-surgical/`
  - `~/agents/lawrence-5/runs/tier2-sharpen/`
  - `~/agents/reid-1/runs/fp-suppress/` (the [capability-total cap](#capability-total-cap-on-entry-2-fp-suppress))

## Prompt-swap candidate for the five untransferred g31 and GPT-OSS models

This follow-up starts from the exact entry 2 file. It uses the student's own reasoning traces to adjust each teacher's four confidence levels, and matched prompt swaps to rank its four domains. Each teacher keeps its total probability. The existing R2 rule takes precedence if a change to Large or Large3 would break a sibling cap. Eligibility comes from the original transfer groups and target families. Exactly five private student rows change. All active probabilities in the other 29 private rows and all nine public rows are preserved, including the 24 transfer rows and the five Apertus fallbacks. The exported file uses the current eight-teacher roster.

On the component model's nine recipe-held-out public rows after R2, the official dry-run score increased from **71.895 to 72.143**. The seven-distilled mean increased from **71.781 to 72.087**. Both distilled g31 students improved (+0.390 and +0.523), as did both GPT-OSS students (+0.562 and +0.665). The GPT-OSS pair shares a recipe. The undistilled g31 control fell 0.128 points. The confirmation within-teacher domain AUROC stayed at .722 while the probability error fell. The rank-only version using a different-architecture reference tied the public baseline, so this candidate uses the student alone for the added measurements. The original model and its transfer stages retain their existing reference dependencies.

These public results test the model component used on the eligible rows. Entry 2's original public file contains exact answer keys. The recorded 82.727 private score belongs to entry 2. The new candidate has no official private score.

Prepare the [reference-free evidence grids](../prompt_swap/README.md). Run from the repository root with the original best-combo input, whose SHA-256 begins `3bcdb20d9790a2bd`.

```sh
python experiments/best_overall/apply_prompt_swap.py \
  --students "$STUDENTS" --evidence "$RUN/evidence" \
  --predictions ~/agents/john-2/runs/best-combo/predictions.json \
  --out "$RUN/overall.json"

python experiments/best_overall/apply_prompt_swap.py --held-out \
  --students "$STUDENTS" --evidence "$RUN/evidence" \
  --predictions ~/agents/shamith-3/runs/identity-if/public/baseline.json \
  --out "$RUN/overall_heldout_proxy.json"
```

The held-out command applies the same R2 rule to the numeric public model forecast before the adjustment. The new submission-format candidate's SHA-256 begins `19ef0492db391f5c`. The original official submission can be reproduced with the original commands below.

## Capability-total cap on entry 2 (fp-suppress)

**Question:** does entry 2 lose points to teachers it names where there are none?

Yes, but not through low hedges. It loses them by spreading probability over several teachers in one capability,
when most capabilities have exactly one teacher. Each rule below was applied to held-out public forecasts and scored
with dry runs. The forecasts are:

- the main model, candidate 2 group-held, before R2: `~/agents/shamith-3/runs/identity-if/public/baseline.json`;
- submission 5: `~/agents/lawrence-11/runs/reffree-domain-c2/heldout_43_v3ens_wf_bC0.50.json`.

| Rule | Main model, 9 public | Main model, 7 distilled | Submission 5, 9 public | Submission 5, 7 distilled |
| --- | ---: | ---: | ---: | ---: |
| As is | 71.178 | 71.651 | 76.471 | 78.243 |
| Cells below 0.25 halved | 70.680 | 70.908 | 75.694 | 77.397 |
| Cells below 0.25 zeroed | 69.119 | 69.218 | 74.239 | 75.957 |
| Cells below 0.4 halved | 71.423 | 71.633 | 75.954 | 77.632 |
| Non-top teachers ×0.7 | 71.914 | 72.497 | 76.230 | 78.053 |
| **Capability total ≤ 1.2, top teacher kept** | **73.229** | **74.158** | 76.545 | 78.374 |
| Capability total ≤ 1.5, top teacher kept | 72.875 | 73.663 | 76.467 | 78.237 |

Every column is the scorer's aggregate. On the main model the cap's gain comes from the two distilled Gemma 31B
students, `d3b383` (+14.3) and `fc7a68` (+9.6). Both have `large` in all four capabilities. `d0f25b` loses 0.5.

**Candidate, not submitted.** It is entry 2 with `llama405` set to 0 and the 1.2 cap applied to the untransferred rows
whose top teacher is corroborated:

- `13b7fe`, `7713b7`, `bf24be`: Gemma 31B students outside every weight group. `large` is first in every
  capability, and lawrence-5 measured r = 0.984–0.997 between them and `fc7a68`.
- `9e85d3`: one cell moves by 0.03.

`d13727` is left alone, because lawrence-5's trace and self-ID evidence says its top teacher, `beam`, is wrong and the
cap would shrink `ergo`. Twin rows, the w70 pair and the Apertus rows are unchanged. No top teacher changes, the
full-file dry run scores 100.0, and the SHA-256 begins `3109d8e61a149572`.

Scored against `fc7a68`'s key, the three Gemma 31B rows rise:

| Student | Entry 2 | Capped |
| --- | ---: | ---: |
| `13b7fe` | 83.65 | 92.46 |
| `7713b7` | 85.26 | 92.26 |
| `bf24be` | 85.94 | 92.86 |

That is about +0.6 private if those students are `large`-only.

This file builds on entry 2, not on the teacher-signature candidate above. The prompt swap and teacher signatures
change the same rows, and stacking the cap on them is untested.

**Side findings.**

- **`llama405` doesn't change the score.** `d3b383`'s key at 0.9 scores 98.25 with `llama405` at 0, 0.15 or 0.5.
- **An undistilled student barely penalises false teachers.** On the two public bases, `de732c`'s entry-2 row
  (3.08 total probability) scores 97.22, and an empty row scores 100.
- **Emptying `de732c` is risky.** Suppose it is distilled `large`-first like its four Apertus siblings, with stand-in
  `d3b383`. Then its entry-2 row scores 79.75, and an emptied row scores 52.61. Emptying pays only above about 90%
  confidence that it is the untouched base, and the direct check against the Hugging Face base never completed.

`verbatim/reid-1/fp-suppress/` holds byte-identical copies of the scripts that ran. Their server paths are hard-coded.
Run them from `~/agents/reid-1/repo`, with `TEAM_API_KEY` loaded, as `uv run --locked python ../runs/fp-suppress/<script>`:

| Script | What it does |
| --- | --- |
| `sweep.py` | Shrink, power, weak-row and non-top rules |
| `sweep2.py <forecast.json> <tag>` | Cap rules |
| `analyze.py` | Mass left in each team file, and the bases scored |
| `analyze2.py` | The `de732c` risk and the `llama405` test |
| `final.py` | Builds the candidate |

## Files (server)

- `~/agents/john-2/runs/best-combo/`:
  - `predictions.json` (SHA-256 `3bcdb20d9790a2bd…`), the submitted file;
  - `step1_rules.json`;
  - `official_2.json`.
- `~/agents/reid-1/runs/candidate2-transfer/`: step 1 output.
- `~/agents/john-6/runs/twin-ablation/`: entry 4.
- `~/agents/reid-1/runs/fp-suppress/`: the capped candidate `predictions.json` (SHA-256 `3109d8e61a149572…`), its
  scripts and results.

Prediction files are not committed, because the repo is public.

## Commands

Run in order. Step 1 ran on the laptop at commit `167226c`. `build_candidate2.py` and `transfer_blend.py` haven't
changed since then. `experiments2.py` has, so for an exact rebuild run `git checkout 167226c -- challenge/experiments2.py`.

```sh
python challenge/build_candidate2.py --students challenge/students.json --texts challenge/texts_sys.jsonl \
  --scores <score-public + score-private scores> --trace-texts <john-2 reason-all code/texts_reason.jsonl> \
  --trace-scores <john-2 reason-all scores> --selfid <john-2 selfid-all> --john4 experiments/best_overall/verbatim/john-4 \
  --fallback <candidate-selfid-27 predictions.json> --out candidate2-transfer
python experiments/best_overall/verbatim/john-4/sibling_rules.py --students challenge/students.json \
  --predictions candidate2-transfer/predictions.json --out step1_rules.json --rules R1,R2
python experiments/best_combo/w70_blend.py step1_rules.json predictions.json challenge/students.json
```
