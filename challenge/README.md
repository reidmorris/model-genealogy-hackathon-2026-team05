# Teacher-answer scoring (reid-1)

Each student scores the 9 teachers' answers to 400 probe prompts (log-probability per
character, relative to its base). A logistic regression fitted on the public students turns
those scores into a probability per capability and teacher.

## Files

| File | Contents |
| --- | --- |
| `build_prompts.py` → `prompts.jsonl` | 400 probe prompts, 100 per capability, from public benchmarks |
| `teachers.json` | the 9 teachers' OpenRouter models and token limits |
| `refill.py`, `make_texts.py` | re-request empty replies, then assemble the texts to score. Both need `numfp` from the research workspace and have already been run. |
| `students.py` → `students.json` | the 43 students: family, base, public labels |
| `score.py` | per-token log-probabilities of the teacher answers under each student (GPU) |
| `predict.py` | features and a logistic regression, each public student held out in turn; writes `predictions.json` |
| `experiments2.py` | the follow-up experiments, scored with recipe groups held out (dry runs) |
| `transfer_blend.py` | dry runs of a model blended with a copied answer key, on public stand-ins |
| `build_candidate2.py` | candidate 2 for all 43 students |
| `build_isolated.py` | the award-eligible candidate: each private student predicted from itself alone |
| `tune_mapping.py` | chooses how probabilities are mapped before submission, by held-out dry runs |
| `null_audit.py` | six null checks on the scores, over the 8 active teachers |
| `contrast_stats.py` | john-4's robust per-token statistics and per-prompt ranks (`predict.py --stat`, `--agg`) |
| `sibling_rules.py` | john-4's caps on `llama405` and `large3`, applied to a predictions file |
| `build_forks.py`, `fork_stats.py` | john-4's fork-point scoring, a negative result |
| `train_synth.py`, `eval_synth.py`, `nnls_synth.py` | john-5's synthetic students with known teachers: training, evaluation and a mixture decomposition |
| `FINDINGS.md` | every method the team tested on 5 Dec and its results. john-4's and john-5's are in [docs/lit-review-plan.md](../docs/lit-review-plan.md). |
| `ATTRIBUTION.md` | how well we attribute teachers vs capabilities (domains), held out on the public students |
| `probe_scoring.py`, `probe_partial.py` → `probes.jsonl` | dry runs on the public students that map the scoring rule. `probe_scoring.py --predictions` dry-runs a predictions file. |

`texts_sys.jsonl` holds the 3,573 teacher answers that `score.py` scores (prompt, system prompt, answer, tool
calls). The raw OpenRouter cache is not in git.

## Data directory

Several experiment READMEs take a challenge data directory (`D`, `DATA`). It is a working folder outside git that
holds `students.json`, the text files and the cached run outputs those READMEs name (`scores_all/`,
`scores_reason/`, `selfid_all/`, `isolated_inputs/`, `domain_attribution/`, `out_exp2b/`, `out_candidate2/`).

## On the team server

Follow [AGENTS.md](../AGENTS.md) (log lines, GPU locks, free GPUs). `score.py` refuses to run
without `CUDA_VISIBLE_DEVICES`, and it never deletes checkpoints from the shared cache.

```sh
mkdir -p ~/agents/reid-1/runs && cd ~/agents/reid-1
git clone https://github.com/JohnHeibel/model-genealogy-hackathon-2026-team05.git repo
cd repo && uv sync --locked --python 3.11
```

The commands below read the texts from `~/agents/reid-1/texts_sys.jsonl`; `challenge/texts_sys.jsonl` in the clone
is the same file.

Smoke test, one public student and 50 texts:

```sh
R=~/agents/reid-1/runs/score-smoke && mkdir -p $R
flock -n ~/shared/locks/gpu3 -c "CUDA_VISIBLE_DEVICES=3 uv run --locked python challenge/score.py \
  --texts ~/agents/reid-1/texts_sys.jsonl --out $R/scores --limit 50 \
  --student 1332faaf=henryac/1332faafd21c4f19a6ed208fd74dd9dd@a6b5b92ec67bde95dfbb59f69b5c9a192c003ba4" \
  > $R/log.txt 2>&1
```

Public students and the gpt-oss base on two GPUs. The private batch is the same with
`--select private`.

```sh
R=~/agents/reid-1/runs/score-public && mkdir -p $R
for i in 0 1; do g=$((3+i)); nohup flock -n ~/shared/locks/gpu$g -c "CUDA_VISIBLE_DEVICES=$g \
  uv run --locked python challenge/score.py --texts ~/agents/reid-1/texts_sys.jsonl --out $R/scores \
  --students-json challenge/students.json --select public,refs --shard $i/2 --log $R/score.jsonl" \
  > $R/log$i.txt 2>&1 & done
```

The 70B weights-only students (`fe289b` public; `9a2b75`, `fb32c4` private) load from john-1's
folders in `~/agents/john-1/w70/` and need 2 GPUs, so they are queued only when named:
`--select public,refs,fam:w70` (with the Llama 3.1 70B Instruct base), then `private,fam:w70`, with
two GPUs in `CUDA_VISIBLE_DEVICES` and both locks held.

## Predict and dry-run

```sh
R=~/agents/reid-1/runs
uv run --locked --with scikit-learn python challenge/predict.py --students challenge/students.json \
  --texts ~/agents/reid-1/texts_sys.jsonl --scores $R/score-public/scores --out $R/predict
uv run --locked python challenge/probe_scoring.py --students challenge/students.json \
  --out $R/predict/dryrun.jsonl --predictions $R/predict/predictions.json
```

`--prior` adds the leave-one-out teacher frequency as a feature. `--selfid ~/agents/john-2/runs/lens-selfid
--selfid-mode top` adds john-2's self-identification score; students without its output get 0.

`--stat clip --agg rank` switches to john-4's statistics. The numbers reported for them predate `--null-norm`,
which is on by default, so add `--null-norm none` to match that setting.

## Candidate 2

It needs john-2's trace scores (`~/agents/john-2/runs/reason-all`), john-2's self-ID output
(`~/agents/john-2/runs/selfid-all`), and john-4's `contrast_stats.py`, which is in `challenge/`. On the day it was
read from `~/agents/john-4/repo/challenge`.

```sh
R=~/agents/reid-1/runs
uv run --locked --with scikit-learn python challenge/build_candidate2.py --students challenge/students.json \
  --texts challenge/texts_sys.jsonl --scores <score-public and score-private npz files in one folder> \
  --trace-texts ~/agents/john-2/runs/reason-all/code/texts_reason.jsonl \
  --trace-scores ~/agents/john-2/runs/reason-all/scores --selfid ~/agents/john-2/runs/selfid-all \
  --john4 challenge --fallback $R/candidate-selfid-27/predictions.json --out $R/candidate2
```

## Award-eligible candidate

It uses the same answer scores, john-2's trace scores and self-ID output (including `selfid-apt` for Apertus), and
lawrence-2's scores for the 70B students.

```sh
R=~/agents/reid-1/runs J2=~/agents/john-2/runs L2=~/agents/lawrence-2/runs
uv run --locked --with scikit-learn python challenge/build_isolated.py --students challenge/students.json \
  --texts challenge/texts_sys.jsonl --scores <score-public and score-private npz files in one folder> \
  --scores $L2/w70-score-answers/scores --trace-texts $J2/reason-all/code/texts_reason.jsonl \
  --trace-scores $J2/reason-all/scores --trace-scores $L2/w70-score-reason/scores \
  --selfid $J2/selfid-all --selfid $J2/selfid-apt --selfid $L2/w70-selfid --allocation blend \
  --out $R/candidate-isolated-v3
```

`report.md` in the output folder includes held-out dry runs of the model and the frequency prior on all 9 public
students.
