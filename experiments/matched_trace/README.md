# Identifying a math teacher at the first differing token

On 99 matched math prompts, the shift in a student's next-token preference from its base correctly ranked **Beam versus Mistral Large 4 for all six scored public students**. Candidate 2 ranked this pair correctly for four students. Ranking the two teachers by the change in likelihood of their full scored traces picked Beam every time and scored three of six.

This is an exploratory result. The six students are four distinct recipes, their labels were used to develop the method, both GPT-OSS intervals include zero, and no private score was measured.

The cleanest comparison is within Gemma 12B. The two students share a base, were trained by different math teachers, and move in opposite directions on the same token choices. Mistral's share fell by **13.5 percentage points** for the Beam student and rose by **17.1 points** for the Mistral student.

![Math teacher preference by student, with prompt-bootstrap intervals](results/math_trace_forks.png)

## Measuring the shift

Give both teachers the same prompt and tokenize their recorded reasoning traces with the student's tokenizer. Find their longest common token prefix. At the next position, both proposed tokens can be scored under exactly the same context. For example, on `math-0001` both traces start with `We`. Mistral continues with ` are` and Beam with ` need`. Both Gemma 12B students shifted toward Beam on this particular prompt. The aggregate distinguishes their teachers.

Let \(a\) be Mistral's next token, \(b\) Beam's, and \(x\) the shared context. For each model \(M\), compute its share for Mistral's token among those two choices.

$$
q_M(x)=\frac{P_M(a\mid x)}{P_M(a\mid x)+P_M(b\mid x)}.
$$

Average \(q_{\mathrm{student}}(x)-q_{\mathrm{base}}(x)\) over prompts. A positive mean predicts Mistral and a negative mean predicts Beam. The comparison uses the saved scores for the teacher traces under each student's assistant prefix. It requires two cached log probabilities per model per prompt. The code reconstructs the token IDs, joins score records by UID, and checks the cached token boundaries and prompt lengths.

All three base families have 99 usable pairs, including 50 GSM8K and 49 MATH-500 prompts. On 85 pairs the two traces share at least one opening token. The other 14 decisions occur at the first token.

## Public checks

| Teacher comparison | Correct public students |
| --- | ---: |
| First differing reasoning token, student minus base | **6/6** |
| Same two teachers, Candidate 2's held-out probabilities | 4/6 |
| Whole reasoning trace, student minus base, log probability per character over the scored prefix | 3/6 |
| First reasoning token only, student minus base | 5/6 |
| First differing reasoning token, student only | 4/6 |
| First differing final-answer token, student minus base | 1/6 |
| All six trace-producing teachers, ranked by their mean shift against available opponents | 4/6 |

The first-token and whole-trace controls use the same 99 prompts as the main comparison. The whole-trace control uses the entire cached span, up to 1,024 characters. The final-answer control has 98 divergent pairs. All six trace teachers compete on the same set of math questions in the last row, with equal weight per available prompt for each teacher. Both GPT-OSS students rank Ergo first in that comparison.

The two-teacher shortlist can be recovered from the public math keys after excluding the target's entire base family in each fold. All six scored students have exactly one of these two math teachers. The six checkpoints represent four distinct binary capability-by-teacher grids. The GPT-OSS pair shares a grid, and the two Gemma 31B models share a grid at different training amounts. The two GPT-OSS prompt-bootstrap intervals both include zero. GSM8K alone yields 5/6 and MATH-500 alone yields 4/6. These are exploratory public results. Accuracy on a new teacher mixture remains unknown.

## Updating the forecasts

For math, keep the existing combined probability assigned to Beam and Mistral. To estimate how strongly the evidence favors one, resample whole prompts within benchmark 10,000 times. Estimate the directional rule's reliability on the other base families, weighting each distinct public recipe once and smoothing with a Beta(1, 1) prior. This gives reliability 0.75 on the Gemma 12B fold and 0.80 on the other two folds.

The update assumes independent starting marginals for the two teachers. It retains the implied mass on both teachers and on neither. Within the two remaining possibilities it adjusts the odds. If \(h\) is the fraction of resamples favoring Mistral and \(r\) is the estimated reliability, the multiplier is \(q/(1-q)\) with \(q=\tfrac12+(r-\tfrac12)(2h-1)\). This combination is a calibration heuristic. The incumbent already uses some of the same trace data.

For instruction following, the incumbent's fixed self-identification threshold drops both GPT-OSS checkpoints. **Ergo wins all six identity prompts for each checkpoint** and is their public instruction-following teacher. The adjustment requires a strict majority of prompt votes and the same winner when any one prompt is removed. It raises the probability only for an unambiguous teacher. A Mistral name can identify either Large version. The floor comes from distinct public recipes outside the target's base family. For each GPT-OSS checkpoint the held-out Ergo probability rises from about 0.04 to 0.67.

| Public metric | Incumbent | Updated |
| --- | ---: | ---: |
| All 216 capability-by-teacher cells, AUROC | 0.8461 | **0.9368** |
| All 216 cells, Brier score | 0.06160 | **0.04962** |
| 54 math cells, Brier score | 0.06758 | **0.05208** |
| 54 instruction-following cells, Brier score | 0.08821 | **0.05579** |

The starting probabilities are Candidate 2's softened, recipe-group-held-out predictions for the six scored distilled students. The underlying model groups the GPT-OSS duplicates and can use other public students from the same family. The shortlist and the two calibration estimates exclude the target's entire base family. Method development used these public labels, so a separate evaluation is needed to estimate generalization.

## The private candidate

The 43-student candidate uses the existing public answer-key entries. It updates math probabilities for the 27 private students with paired student and base scores. The raw preference agrees with the incumbent's ordering on 25. The other two, `7d6c36` and `d13727`, have intervals spanning zero. After accounting for uncertainty, all 27 retain their original pair ordering. The five Apertus and two weights-only private models lack the required paired scores. No private instruction-following cell meets the conditions for an increase over its existing forecast.

The candidate was generated from frozen caches and checked against the complete roster. The live public dry-run endpoint was unreachable from this workspace. The private score is unmeasured. The separate public holdout file contains predictions for all nine public students and can be used for an independent dry run. The six-student results above use the six scored fine-tunes.

## Reproduce

From the team repository, set `DATA` to the existing challenge data directory. It must contain `students.json`, both text files, `scores_all/`, `scores_reason/`, `selfid_all/`, and the saved held-out probabilities at `out_exp2b/held/j4cr-trn.json`. The tokenizer loader reads one pinned public tokenizer per family from the Hugging Face cache. The Python environment needs NumPy, SciPy, scikit-learn, tokenizers and huggingface_hub. The figure also uses Matplotlib.

```sh
RUN=experiments/matched_trace
python "$RUN/evaluate.py" --data "$DATA" --out "$RUN/results"
python "$RUN/plot.py" "$RUN/results"
python -m unittest tests.test_matched_trace
```

To rebuild the complete draft from cached private scores, add `--candidate "$DATA/out_candidate2/predictions.json"` to the evaluation command. The input file's SHA-256 begins with `e3109f74c5fb1de5`. The reasoning-text file's SHA-256 begins with `036de853caa25746`. Public-only and full-batch runs produced byte-identical public forecasts, metrics and per-student results.

- [Per-student effects and controls](results/public_results.csv)
- [Public held-out forecasts](results/public_holdout.json)
- The complete candidate, `candidate.json`, is not committed: prediction files stay out of this public repo. The `--candidate` command above rebuilds it.
- [Private changes and uncertainty](results/private_changes.csv)
