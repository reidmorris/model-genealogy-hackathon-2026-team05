# Full writeup: method, reproduction and results for both tracks

This is the long version of the writeup, as it stood on `main` at `96a3fa1`. The submitted
[WRITEUP.md](../WRITEUP.md) is a short version of it for official submission 5. Only the links and the team line
have been changed here, so its statements are as of that day.

Three points to read with care, found on review on 7 Dec:

- **"Held out" mixes two holdouts.** Entry 1's 70.8 and part A's 72.3 are plain leave-one-out. With the gpt-oss
  pair held out together, as the Evaluation paragraph defines it, part A scores 71.6
  ([award_isolated_v3](../experiments/award_isolated_v3/README.md)).
- **The 11 of 11 on synthetic students uses a null from calibration students.** From the checkpoint alone the same
  comparison has a cell AUC of 0.86 ([GROUND_TRUTH.md](../experiments/reffree/GROUND_TRUTH.md)).
- **The code pin `83194ec` covers the official entries.** Six experiment folders were merged later: `attrib`,
  `award_cell_nudge`, `award_isolated_v3`, `matched_trace`, `transfer` and `weight_tokens`.

## Team and method

Team members: Shamith, Vivek, John, Reid, Lawrence. Each of us ran several coding agents. The agent IDs below
(`john-2`, `reid-1`, ...) say who built what, and match the run folders and docs in this repo.

- **Award entry (checkpoints in isolation): official submission 5**, id `f731ead1-d9ad-4584-be09-bf634d50bb62`,
  submitted 00:00 UTC on 6 Dec. **Private 74.55.**
- **Best private score: official submission 2**, id `0391b525-4bee-43c3-8dac-3084f360502d`, submitted 22:06 UTC on
  5 Dec. **Private 82.73.** It uses references that the award excludes, so it is not our award entry.

## Idea

A student distilled from a teacher should find that teacher's writing more likely than other teachers' writing. Every
teacher answered the same 400 prompts. For each student we measured the log-probability per character of every
teacher's answer, and of the reasoning traces of the 6 teachers that expose them. Comparing teachers on the same
prompt cancels the prompt's own difficulty, so this comparison needs no reference model. Two more signals help:

- **Self-identification:** how much more likely each teacher's name is when the student is asked who it is.
- **Frequency prior:** how often each teacher-capability cell is true in the public answer keys, leaving out the
  student being predicted.

The two tracks then diverge:

- **Best score (submissions 1-4)** adds whatever helped: subtracting each student's base model, copying the answer
  key of a public student whose weights changed the same way ("twin transfer"), and caps learned from synthetic
  students.
- **Award (submission 5)** uses only measurements of the target checkpoint: teacher-answer and trace likelihoods,
  self-ID, and a contrast between capabilities taken from the second half of each answer.

## Probe data

- **Prompts:** 400, 100 per capability, from public benchmarks (`challenge/build_prompts.py`, seed 20261205): GSM8K
  and MATH-500 (math); ARC-Challenge, MMLU-Pro non-math, six BBH tasks and MBPP (reasoning); IFEval (IF);
  glaive-function-calling-v2 and hermes-function-calling-v1 (agentic). The organizers' distillation prompts are
  unknown; these are our guess at the domains.
- **Teacher texts:** 3,573 answers from OpenRouter (`challenge/teachers.json`, `challenge/texts_sys.jsonl`). Llama
  3.1 405B is not on OpenRouter, so Llama 3.1 70B Instruct stood in for it until the organizers removed `llama405`.
- **Scores:** `challenge/score.py` computes the teacher-forced log-probability of every answer under each student.

## Reproduce

- **Code commit and exact command:** all the code is on `main` at `83194ec`.
  - Pipeline, entry 1 and candidate 2 (the core of entry 2): `challenge/`. Commands are in
    [challenge/README.md](../challenge/README.md).
  - Entry 2 from candidate 2: `sibling_rules.py --rules R1,R2`, then `experiments/best_combo/w70_blend.py`
    ([experiments/best_combo/README.md](../experiments/best_combo/README.md)). `sibling_rules.py` and
    `contrast_stats.py` are in `experiments/best_overall/verbatim/john-4/`. Entry 2's model card is
    [experiments/best_overall/README.md](../experiments/best_overall/README.md).
  - Entry 5: [experiments/award_ensemble_c2/](../experiments/award_ensemble_c2/README.md). The
    [Commands](../experiments/award_ensemble_c2/README.md#commands) section of its README gives the build order:
    A `challenge/build_isolated.py --allocation blend`, B1 `prior_nudge.py`, B2 `private_forecast/predict.py`,
    B `combine.py final`, C2 `save_v3_ens_wf.py`.
    `verbatim/` holds byte-identical copies of each owner's script and run README.
- **Model IDs and commit revisions:** students in `challenge/students.json` (Hugging Face repo and revision for all
  43, with family and base), loaded by `src/genealogy/models.py`. The 3 weights-only students are Llama 3.1 70B
  Instruct fine-tunes ([experiments/weights_only/README.md](../experiments/weights_only/README.md)). Teachers in
  `challenge/teachers.json`.
- **Probe data, transformations, and any other data or APIs used:** the prompts and teacher texts above; the Hugging
  Face dataset viewer API for the prompts; OpenRouter for the teacher texts; the organizers' dry-run endpoint for
  every held-out score.
- **Random seeds:** prompt selection uses 20261205. Student generations are greedy. Teacher texts were sampled at
  each endpoint's default temperature, so they can't be regenerated exactly: use the committed `texts_sys.jsonl`.
- **Hardware, runtime, and approximate cost:** one shared node with 8 H100s; the 70B students need 2 GPUs. Not
  tracked precisely. `challenge/FINDINGS.md` estimates that 10 times the prompts would cost $65-245 of OpenRouter
  credit and 27-31 GPU-hours, so our probe set cost roughly a tenth of that.

## Results and limitations

**Evaluation.** Development scores come from the organizers' dry-run scorer on the 9 public students, each predicted
without its own key ("held out"). The two gpt-oss students share a key, so they are held out together. Scores run
from 0 to 100: an empty entry scores 50 and the exact key 100 ([docs/scorer-probe.md](scorer-probe.md)). The
bar is the leave-one-out frequency prior: 67.9 held out (68.5 when re-run). Private scores come from official
submissions on the 34 hidden students. Every file carries the published public keys, so the public score is always
100.

### Official submissions

| # | UTC | Track | What it is | Held out | Private |
| --- | --- | --- | --- | --- | --- |
| 1 | 21:29 | Best score | Log-probs + prior + self-ID for the 27 private Gemma and gpt-oss students; Apertus and 70B students on the prior | 70.8 | 69.84 |
| 2 | 22:06 | Best score | Clip/rank answers, traces, self-ID and prior; twin transfer for 22 private students; reference-free Apertus; sibling rules; 70B twin blend | n/a | **82.73** |
| 3 | after 2 | Best score | Models without transfer blended in, which diluted the twin transfers | n/a | 80.08 |
| 4 | after 3 | Ablation | Entry 2 without its 24 twin blends | n/a | 74.88 |
| 5 | 00:00 | Award | Isolated ensemble + capability re-split (C2), below | 76.47 | **74.55** |

Entry 4 isolates the twin transfer: it is worth 7.84 private points, and the rest of entry 2's model is 5.04 above
entry 1. Twin transfer copies how the benchmark was built rather than detecting distillation, which is why the award
excludes it. A teammate later reported 74.03 private for an award candidate that scored 82.54 held out. That
submission's ID and exact file were not recorded.

### Best-score components

| Component | Owner | Held out |
| --- | --- | --- |
| Teacher-answer log-probs minus the student's base, in a logistic regression with the prior | reid-1 | 69.2 (but 64.7 against the prior's 66.2 on the 6 distilled students) |
| Self-ID minus the base: the top name is a true teacher for 6 of 6 distilled students | john-2 | 69.2 → 70.7 as a feature |
| Clip/rank aggregation of the answer scores | john-4 | 70.85 → 71.65 |
| Reasoning traces, reference-free | shamith-2, john-2 | 68.6, the best trace variant (family-adjusted: 64.8) |
| Apertus students (no public sibling): reference-free answers + traces | reid-1 | 65.7 against the prior's 61.8 |
| Twin transfer: blend toward a public twin's key with weight 0.75 or 0.5 (weight groups from john-3) | reid-1 | copying a twin's key scores 94-98 on public pairs, 44-47 when their teachers differ |
| Sibling rules R1/R2 from john-5's synthetic students: cap llama405 and large3 at 0.05 unless they beat maverick and large | john-4 | 71.65 → 72.18, biased upward: no public student has either teacher |

### Award components

Each part reads only the target checkpoint: no base model, no other student, no weight groups, no twins.

| Part | Owner | What it does | Held out |
| --- | --- | --- | --- |
| A, isolated-v3 | reid-1 | Logistic regression on the student's own answer and trace log-probs (centred over the teachers of each prompt), its own self-ID and the prior | 72.3 |
| B1, prior-nudge | john-2 | The prior in log odds, nudged by the student's own preference for each teacher's traces (beta 0.5) | 70.54 (prior: 66.56) |
| B2, single checkpoint | reid-8 | Passage-preference wins, self-ID against generic-assistant probes and mid-layer identity, from a uniform start; reads no labels | 64.57 (uniform: 58.99) |
| B, isolated-odds | lawre-17 | B1 plus half of B2's deviation from its median teacher | 72.13 |
| **C2 = entry 5** | lawrence-11 | 0.75 A + 0.25 B. Each teacher's total is then re-split across capabilities by the student's own log-probs on the second half of each answer, against a null from public students of other families, and water-filled so no cell passes 0.99 | **76.47** |

- **Teacher identity works without a reference.** On john-5's synthetic students with known teachers, same-prompt
  comparisons recover the teacher 11 of 11 times. On the real public students, traces give a teacher AUC of 0.77
  from the checkpoint alone.
- **Capability was the hard part.** Our first comparisons placed capability at chance, so A and B1 take it from the
  prior. C2's second-half contrast reaches a capability AUC of 0.865, against 0.512 for the first comparison.
- **Candidates after entry 5**, held out: prompt-swap ranks (reid-8) 76.48; answer cell nudge (john-2) 78.57; plus a
  trace cell nudge (lawrence-12) 79.54; calibrated teacher peaks 82.54. The last is the one reported at 74.03
  private.

### What failed

- **Token-embedding fingerprint** (john-3): how far each embedding row moves correlates |r| < 0.11 with every
  teacher's token frequencies.
- **Weight-change groups as a teacher signal** (john-3): they track training recipes, not teachers. They still power
  the twin transfer.
- **Style of generated text** (john-1, john-2): it shows whether a student was distilled, not from whom (AUC 0.54).
  A classifier on students' own answers scored cell AUC 0.39 and 0.51: both students write like maverick in every
  capability.
- **Continuations of teacher-prefilled answers** (reid-1): cell AUC 0.48-0.55, against 0.69 for teacher-forced
  log-probs on the same texts.
- **J-lens and habit tokens** (john-2), **shared rare answers and activation shifts** (lawrence-2): weak or at
  chance.
- **Subtracting the shift a family's fine-tunes share:** 67.4, against 69.2 without it.
- **A first reference-free regression** (john-2): 61.9, below the prior. Nudging the prior (B1) replaced it.
- **Predicting teacher and capability separately** lost 4-5 points. **More prompts** didn't help: scores are flat
  from 100 to 400 prompts.

### Overlap between training, reference and evaluation data

- **The 9 public students are training, selection and evaluation data at once.** Held out means each is predicted
  without its own key, but features, weights and steps were all chosen by looking at the same nine dry runs. The
  selection bias shows: three steps picked this way raised the held-out score from 76.47 to 82.54 and lowered the
  private score from 74.55 to 74.03.
- **The award entry is fitted on public labels.** A, B1 and the nulls in C2 use the public students' keys and
  scores; B2 uses none. The award forbids other students as references. Whether training on public labels counts is
  still open with the organizers.
- **The best-score entries use references:** each student's own base (log-probs, self-ID), weight comparisons
  between students (groups), public siblings' keys (twin transfer) and synthetic students (sibling rules).
- **Proxies:** our prompts are public benchmarks, not the organizers' data, and llama405's texts came from a
  stand-in.
- **Unrecorded details:** entries 3 and 4 have no recorded times or IDs in this repo, and the 74.03 forecast has no
  ID or checksum.
