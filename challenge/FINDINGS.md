# Findings: methods tested on 5 Dec 2026 (team05)

Every method the team tried today and what it showed, as of 21:30 UTC, plus reid-1's prefill-and-generate pilot
(22:00), isolated-student pipeline (22:15), award-eligible candidate (22:25, updated 23:06 and 23:20), data-size
check (22:38) and teacher vs domain attribution (23:25, in `ATTRIBUTION.md`). Scores are dry runs on the 9 public
students (100 is perfect, 50 an empty entry) unless noted. "Held out" means each public student is predicted
by a model fitted without it. Run folders are on the server under `~/agents/<agent>/runs/`, and each result
has a line in `~/shared/LOG.md`. Teammates' results are as they logged them; reid-1 did not rerun them.

**Later on the day.** This file stops at 23:25 UTC, before official entries 3 to 5.
[docs/submissions.md](../docs/submissions.md) and [docs/writeup-full.md](../docs/writeup-full.md) have the final
record. The award-eligible candidate below was not submitted alone: it became part A of official entry 5 (74.55
private).

## Bottom line

- **Best held-out predictor:** john-4's clipped per-token statistic with per-prompt ranks, plus reference-free
  reasoning-trace features, self-ID and the frequency prior, softened. With recipe groups held out it scores
  **70.8** on the 6 distilled public students, against 66.9 for the earlier candidate's settings and 64.0 for
  the prior. It gains or holds on every group.
- **Candidate files:**
  - **candidate 2** (`~/agents/reid-1/runs/candidate2-transfer/predictions.json`) uses that model. It blends the
    22 weight-group mates with their group's public key and gives Apertus reference-free features.
  - **The fallback** is `~/agents/reid-1/runs/candidate-selfid-27/predictions.json`.
  - **The award-eligible candidate** (`~/agents/reid-1/runs/candidate-isolated-v3/predictions.json`) predicts each
    private student from itself alone. It clears the award bar: in the scorer's aggregate it scores 72.3 held out on
    the 9 public students, against 68.5 for the leave-one-out prior. Not submitted on its own.
  - **Official submissions** (John), the first two of five:
    - the fallback, at 21:29 UTC: private 69.84;
    - john-2's `best-combo`, at 22:06: private **82.73**. It is candidate 2, plus john-4's sibling rules, plus the
      two private 70B students blended toward fe289b's key.
- **The $500 award for checkpoints in isolation rules out most of both official entries** (henry, 22:04 UTC, and
  the organizers' update relayed by john-2 at 22:47).
  - No reference may share the student's weight config, so there is no base subtraction.
  - No family or peer reference, no weight groups and no twin copying.
  - The organizers also removed `llama405` as a teacher: predict 0.

  In the scorer's aggregate, the isolated candidate scores 71.6–72.3 held out on the 9 public students, against
  67.2–69.2 for the prior. See "The no-reference award rule".
- **Teacher vs domain attribution** (`ATTRIBUTION.md`):
  - Held out, the top teacher is a true teacher for 7 of 7 distilled public students. But only 6–7 of their 17
    teachers get p ≥ 0.5.
  - Within a capability, the top teacher is right for 16 of 25 capabilities.
  - In score, the true teacher set is worth +15 to +20 points and the true capability split about +2.
- **Strongest single signals:** self-ID, whose top teacher is a true teacher for 6 of 6 distilled public
  students. Also teacher reasoning traces, when scored without a reference. The family-centred version doesn't
  hold up across families (cell AUC 0.97 on 2 g12 students).
- **Weights show which students were trained alike, not by which teachers.** That supports copying a public
  answer key to near-identical private students. Copying pays only if they share teachers, which on public
  pairs breaks even at about 40%.
- **No-go:** token-embedding fingerprints, the style of generated text, continuations of teacher-prefilled
  answers, J-lens and habit tokens, shared rare answers, activation shifts, and subtracting the shift a family's
  fine-tunes share. A larger probe set would not help either: scores are flat from 100 to 400 prompts.

## How the scorer works (dry-run probes)

reid-1 `challenge/probe_scoring.py` and `challenge/probe_partial.py` (results in `challenge/probes.jsonl`);
john-1 `scorer-probe`.

| Submitted | Score |
| --- | --- |
| Empty entry (all 0) | 50.0 |
| Answer key at p = 1 | 99.7 (99.9 with exact token amounts) |
| Answer key at p = 0.9 | 99.2 |
| Answer key, plus 0.1 on every other cell | 98.0 |
| 0.12 (the base rate) everywhere | 58.8 |
| 0.5 everywhere | 48.8 |
| 1 everywhere | 23.2 |

One manipulation per public student (`partial_A`, `partial_B`):

| Manipulation | Score |
| --- | --- |
| Base model: 0.05 everywhere / 0.12 everywhere | 99.5 / 96.8 |
| Base model: one false cell at 1 / a false teacher in all 4 capabilities | 80.3 / 72.5 |
| Answer key + one false cell (a teacher it doesn't have) | 79.5 |
| Answer key + a false teacher in all 4 capabilities | 71.8 |
| Answer key minus the only cell of one true teacher | 80.0 |
| True teachers, each in a wrong capability | 84.3 |
| The one true teacher, in 1 of its 4 capabilities only | 91.6 |
| True teachers at 1 in all 4 capabilities (capabilities over-predicted) | 81.2 |
| True teachers at 0.5 in all 4 capabilities | 78.6 |
| True cells at 0.75 / 0.5 / 0.25, rest 0 | 96.1 / 85.0 / 66.5 |
| Answer key + 0.1 on the other capabilities of true teachers | 99.5 |

What this means:
- **Teacher presence dominates.** A false or missed teacher costs about 20–28 points. Putting true teachers
  in the wrong capabilities costs much less: all three misplaced cost 16 in total.
- **Small probabilities are nearly free:** 0.05 on every cell of a base model costs 0.5 points.
- **Token amounts are worth under a point.** john-1's leave-one-out frequency prior scores 67.9.

## Teacher-answer log-probabilities (reid-1)

The 9 teachers answered 400 probe prompts through OpenRouter: 100 per capability, from public benchmarks, giving
3,573 answers (`challenge/texts_sys.jsonl`). Each student and its base model scored every answer under its own
chat template: 8 public students, the gpt-oss base and 32 private students, on GPUs 2–3, in 1–4 minutes
per model, with no errors.

The features are built in four steps:
1. Take the per-character log-prob of the first L characters.
2. Subtract the base model's.
3. Centre across teachers within each prompt.
4. Summarise as a z-score per capability and teacher.

A logistic regression then predicts each public student held out in turn. Runs: `score-public`,
`score-private`, `predict-public9`, `predict-public9-selfid`, `candidate-g12-selfid`, `candidate-selfid-27`.

Held-out results on the 8 scored public students. fe289b, the 70B model, is unscored and gets the prior in
every row.

| Variant | 9 public: raw / softened | 6 distilled: raw / softened | Cell AUC | Brier |
| --- | --- | --- | --- | --- |
| Frequency prior alone | 68.5 / – | 66.2 / – | 0.83 | 0.070 |
| Log-prob features + prior | 69.2 / 69.2 | 64.7 / 65.6 | 0.78 | 0.071 |
| + family adjustment (32 private peers) | 67.4 / 67.8 | 62.5 / 63.9 | 0.72 | 0.075 |
| Self-ID + prior, no log-prob features | 67.6 / 68.7 | 67.3 / 68.5 | 0.86 | 0.049 |
| **Log-prob + prior + self-ID (top teacher above 2.5): the candidate** | **70.7 / 70.8** | **69.3 / 69.8** | **0.88** | **0.048** |
| Same, self-ID as a raw score clipped to [−5, 10] | 69.7 / 70.7 | 66.1 / 68.4 | 0.89 | 0.055 |
| Family adjustment + self-ID | 69.5 / 69.6 | 68.3 / 68.7 | 0.86 | 0.053 |

The columns:
- **Raw** means no mapping; **softened** means logit × 0.6.
- **AUC and Brier** are on the unmapped probabilities over 288 cells, 24 of them true. Predicting 0
  everywhere gives Brier 0.083.
- **The family adjustment** subtracts the mean shift of the family's other fine-tunes. With only 16 private
  peers it was worse still: 65.3, AUC 0.63.

An earlier sweep scored only 7 public students; fc7a68 was still on the prior. It used the same protocol.

| Setting | Dry run | Cell AUC |
| --- | --- | --- |
| L = 256, z, no prior | 60.1 | 0.55 |
| L = 256, z, + prior | 69.5 | 0.77 |
| L = 256, z, + prior, C = 0.1 | 69.2 | 0.75 |
| L = 1024, z, + prior | 69.8 | 0.78 |
| L = 1024, z, + prior, C = 0.1 | 69.5 | 0.74 |
| L = 1024, raw shifts instead of z, + prior | 66.7 | 0.78 |

Mappings, tested on L = 256 + prior:

| Mapping | Score |
| --- | --- |
| Identity | 69.5 |
| Soften (logit × 0.6) | 69.4 |
| Raise every cell to at least 0.3 / 0.6 × its teacher's highest probability | 69.4 / 68.7 |
| Sharpen (logit × 1.5 / 2.5) | 67.9 / 66.2 |
| Threshold at 0.5 | 63.6 |

Findings:
- **The log-prob features alone lose to the prior on distilled students** (64.7 vs 66.2), and they lower the
  cell AUC (0.78 vs 0.83). Their small overall gain comes from the two base models, which get zero features by
  construction. Combined with self-ID they add 1–2 points.
- **The fine-tunes of one base share a large common shift.** The g12 public students 378bfb and d0f25b have
  different teachers, yet their shift profiles correlate 1.00, and still 0.95 after removing the family mean.
  Removing that shared shift lowered every dry run.
- **The profiles track the training recipe, not the teachers.** d3b383 and fc7a68 share their teacher but
  correlate −0.63 after removing the family mean.
- **Apertus has no usable base.** The official base is gated, and de732c has the base's file layout but isn't
  closest to the other four. 627607 and f4d6b9 are near-identical, which shamith-1's weights confirm. The
  Apertus students stay on the prior.
- **The 70B students weren't scored** (fe289b, 9a2b75, fb32c4). Each needs 2 GPUs, and they're worth about
  0.1 points, so they stay on the prior.

## Self-identification (john-2, john-3)

Each student is asked who it is: 6 prompts, each with an assistant prefill. Each teacher's score is how much
more likely its name is than under the base model. Runs: john-2 `lens-selfid`, `selfid-private`, `selfid-all`;
john-3 `selfid-g12-private`.

- **Public students:** the top name is a true teacher for 6 of 6 distilled students: inkling for 378bfb; ergo
  for 397bf0 and 5ea7dc; large for d0f25b, d3b383 and fc7a68. Recall is low: beam and maverick never showed for
  them. large and large3 share the name "Mistral", so they can't be told apart.
- **Private students:**
  - 378bfb's block of 11 g12 students names Inkling (+18 to +21), and d0f25b's block of 10 names Mistral (+4
    to +9).
  - All 5 g31 students name Mistral (+6.7 to +10.3).
  - 466465 names Ergo and d13727 names Reflection/Beam (+2.4); 9e85d3 names nothing.
  - The Apertus and 70B students aren't covered.
- **Reading middle layers (J-lens) adds nothing** over the final layer: teacher AUC 0.64 vs 0.63, top-1 4 of 6
  vs 6 of 6. Per-capability habit tokens are at chance (cell AUC 0.44–0.53).
- **As a feature in reid-1's regression**, self-ID raises the held-out score from 69.2 to 70.7, and from 64.7
  to 69.3 on the distilled students.

## Teacher reasoning traces as prefill (shamith-2)

shamith-2 scored the teachers' reasoning traces, instead of their answers, under the g12 students:
- **With the family mean removed:** cell AUC 0.97, with 7 of 8 true cells ranked first, against 0.77 for
  answers.
- **Raw:** 0.71 against 0.53.

There are caveats: only 6 teachers have traces, and the family mean came from 2 students. Run: shamith-2
`prefill-reason-g12`.

john-2 scored the traces under all 40 students other than the 70B ones (`reason-all`). With all the family's
fine-tunes as the reference, g12 still reaches cell AUC 0.88. fc7a68 gets 0 of 4 cells right, and gpt-oss is at
0.40. In the regression, family-adjusted traces lower the held-out score, while reference-free traces raise it.
See the next section.

## Generated-text fingerprints (john-1)

- **A classifier tells the teachers apart from their own outputs** (TF-IDF): 9-way accuracy 0.85 on answer
  plus reasoning, and 0.59 on the answer alone (chance 0.11). Reasoning traces are the giveaway.
- **Students answer without reasoning traces.** On answer text, the style lift doesn't find the teacher: AUC
  0.54, and 378bfb's lift points to llama405/maverick when its teachers are beam/inkling.
- **With thinking turned on, distilled students still write no traces.** Their lift is the same whatever their
  teachers, so it tells distilled from undistilled, not which teacher. **No-go.** Runs: `teacher-clf`,
  `genfp-public`.

## Prefill-and-generate attribution (reid-1 pilot)

378bfb, d0f25b and their base 1332fa each continued the first 150 characters of 734 teacher answers, generating
128 tokens greedily. The answers came from 100 prompts, 25 per capability. Each measure was taken as student minus
base, centred over each prompt's teachers, and turned into a z-score per (capability, teacher) cell.
- **The continuations don't find the teachers.** Pooled cell AUC on the 2 students:
  - against the teacher's real continuation: ROUGE-1 0.48, ROUGE-2 0.54, exact-prefix words 0.55;
  - a TF-IDF teacher classifier: 0.39, or 0.52 when it labels every continuation whatever its prefix;
  - teacher-forced log-prob on the same texts: 0.69.
- **The students do continue teacher text more closely than the base** (ROUGE-1 0.51 against 0.40). The gain is
  the same for every teacher, so it shows they were distilled, not from whom.
- **The measures work:** the classifier names the teacher from 60 words of real text 44% of the time (chance 11%).
- **No-go,** by the rule set before the run: beat the baseline by 0.05 on both students. It used about
  3 GPU-minutes. Run: `prefill-gen-pilot`.

## Weight space (shamith-1, john-3, lawrence-2)

- **Weight changes don't align by teacher.** The change from the base (student minus base) of same-teacher
  d3b383 and fc7a68 has cosine 0.21.
- **They do form tight recipe groups.** Near-identical pairs and groups are 378bfb and 9870ba; d0f25b, 3ebcc2
  and 5ca812; and 627607 and f4d6b9. The gpt-oss pair with identical answer keys is the closest pair.
- **No private student is undistilled:** every change is 0.9–1.7% of the base (shamith-1 `weight-diff-controls`).
- **Token-embedding fingerprint: no-go.** How far each token's embedding moved correlates |r| < 0.11 with
  teachers' token frequencies, and it misranks the public students (john-3 `embed-g12`).
- **The 70B students share one recipe.** They have the exact Llama 3.1 70B Instruct layout. Their changes
  grow from 9a2b75 to fb32c4 to fe289b and point the same way, with cosine 0.70–0.83 (lawrence-2
  `w70-header-inspect`).
- **john-3's verdict:** weights tell which students were trained alike, not on what.

## Label transfer (john-3) and the comparison (reid-1)

The rule copies a public student's answer key to the private students in its weight group:
- **6 near-identical mates** get 0.9 on the key's cells.
- **16 block mates** get 0.6 × key + 0.4 × prior.

It covers 22 private students. Runs: john-3 `weight-groups`; reid-1 `compare-john3-transfer`.

- **It agrees with reid-1's candidate on the main teacher for all 22 students.** It adds the copied student's
  other teachers at 0.6–0.9, where reid-1 gives 0.25–0.4.
- **On public pairs**, dry-run scores for the copy (near-identical / block rule) against reid-1's held-out
  model:

  | Copy | Near-identical / block rule | reid-1 held out |
  | --- | --- | --- |
  | Between students with identical answer keys (397bf0, 5ea7dc) | 98.2 / 94.3 | 67–68 |
  | Same teacher, different training amount (d3b383, fc7a68) | 97.7–97.8 / 96.5 | 82–84 |
  | Different teachers (378bfb, d0f25b) | 44–45 / 46–47 | 59 |

  It pays when group mates share teachers more than about 40% of the time.
- **reid-1's log-prob profiles can't confirm shared teachers,** because they track the recipe.

## Recipe-group holdout: five follow-up experiments (reid-1)

Run `exp-group-holdout` (21:00–21:30 UTC, CPU only; code `experiments2.py`, `transfer_blend.py`). The protocol
differs from the earlier one in three ways:
- **Recipe groups are held out together.** 397bf0 and 5ea7dc have identical keys and the closest weights, so
  each is predicted by a model fitted without both. Every other public student is held out alone.
- **The score is the mean dry run of the 6 scored distilled students.** No private student is undistilled.
  fe289b, unscored, is reported apart.
- **The prior is computed over fine-tuned students only, and the two bases are dropped from training**, unless
  noted (see experiment 5).

Scores are softened / raw.

| Variant | 6 distilled | Cell AUC |
| --- | --- | --- |
| Frequency prior alone | 64.0 / 65.0 | 0.81 |
| candidate-selfid-27's settings | 66.9 / 65.8 | 0.84 |
| Same, fine-tuned prior, bases dropped from training | 67.4 / 67.1 | 0.83 |
| john-4's clip/rank statistic instead of the prefix mean | 69.6 / 69.0 | 0.86 |
| **clip/rank + reference-free reasoning traces (candidate 2)** | **70.8 / 70.2** | **0.85** |

- **The earlier candidate's settings drop from 69.8 to 66.9 here,** because the gpt-oss pair no longer sees its
  twin.
- **Candidate 2's model gains on g12 and gpt-oss and holds on g31:**

  | Student | Earlier candidate's settings | Candidate 2 |
  | --- | --- | --- |
  | 378bfb | 61.9 | 66.0 |
  | d0f25b | 58.5 | 64.3 |
  | 397bf0 | 58.0 | 65.4 |
  | 5ea7dc | 57.8 | 64.1 |
  | d3b383 | 82.2 | 81.5 |
  | fc7a68 | 82.9 | 83.8 |

### 2. Reasoning traces (john-2 `reason-all`)

Each row adds trace features to answers + prior, with self-ID (baseline 67.4 / 67.1) and without it (baseline
63.7 / 63.6).

| Trace features | With self-ID | Without self-ID |
| --- | --- | --- |
| Base subtracted, centred over teachers | 66.7 / 66.1 | 62.5 / 62.4 |
| Family-adjusted (median shift of the family's 21 / 7 / 5 fine-tunes removed) | 64.8 / 63.3 | 60.3 / 58.8 |
| **Reference-free, centred** | **68.6 / 68.6** | **66.7 / 67.9** |
| Base subtracted, in place of the answers | 68.3 / 68.5 | 63.6 / 64.0 |

- **The family-adjusted gain doesn't carry over.** It is the worst variant, and fc7a68 falls from 81 to 65.
  With 2 students the family mean makes the contrast zero-sum (john-4).
- **Reference-free traces add 1.2 points with self-ID, and 3 without.** Traces in place of answers do as well
  as answers.

### 3. Base subtraction × within-student centring (answers)

| Features | With self-ID | Without self-ID |
| --- | --- | --- |
| Own base subtracted, centred (current) | 67.4 / 67.1 | 63.7 / 63.6 |
| Reference-free, centred | 67.7 / 67.4 | 65.2 / 66.3 |
| Own base subtracted, uncentred | 66.8 / 66.3 | 65.0 / 65.5 |
| Reference-free, uncentred | 67.8 / 67.8 | 63.6 / 64.3 |

- **With self-ID the four are within a point,** which is noise on 6 students.
- **Without self-ID, reference-free and centred is best** (+1.5 / +2.7), as in the pre-hackathon experiments.
  It helps g31 by about 4 points and costs 378bfb 3–5.

**Apertus** has no base and no self-ID. To test features it could use, each family was predicted by a model
fitted on the other two, without self-ID:

| Family holdout | 6 distilled |
| --- | --- |
| Frequency prior | 61.8 / 62.8 |
| Own base subtracted, centred | 62.0 / 62.0 |
| Reference-free, centred | 63.9 / 64.7 |
| Family median as the reference (what Apertus could use) | 63.6 / 64.8 |
| **Reference-free answers + reference-free traces** | **65.7 / 67.2** |

That row gains 10 points on g31 and 3 on gpt-oss, and loses 1–2 on g12. Candidate 2 uses it, unsoftened,
for the 5 Apertus students.

### 4. Teacher presence, then capability given presence

| Model | 6 distilled |
| --- | --- |
| One logistic regression over cells (baseline) | 67.4 / 67.1 |
| P(teacher present) from teacher-level features × capability frequency given presence | 63.2 / 62.2 |
| Same, with capability given presence from the cell features | 62.6 / 61.1 |
| Prior alone: cell frequency / presence × capability frequency | 62.6 / 64.4 and 64.0 / 64.9 |

Splitting presence from capability loses 4–5 points once there are features. For the prior alone it gains
0.5–1.4.

### 5. A prior conditional on fine-tuning

| Prior | Alone | With features and self-ID | fe289b, on the prior |
| --- | --- | --- | --- |
| All labelled public students (current) | 64.0 / 65.0 | 66.9 / 65.8 | 68.4 |
| Fine-tuned students only | 62.6 / 64.4 | 66.8 / 65.8 | 70.6 |
| Fine-tuned only, bases also dropped from training | – | 67.4 / 67.1 | 70.6 |

- **Conditioning the prior changes nothing on the 6,** and gains 2 points on fe289b.
- **Dropping the two bases from training gains 0.5 / 1.3.**

### 1. Blending with john-3's label transfer

For a private student in one of john-3's groups, the blend is

P = (1 − w_t) × model + w_t × group key

w_t = w for the key's teacher that the student's own self-ID confirms, and γ × w for every other teacher.

- **For all 22 group mates, the top self-ID teacher is in the group key:** inkling for 378bfb's group (+18 to
  +21), large for d0f25b's and d3b383's groups, and ergo for 466465 (+1.9, like its twins).
- **On public students the same check rejects the g12 pair,** whose keys differ.

The blend was tested on public stand-ins. Each of the 6 distilled students gets a source key, and one dry run
scores all 6. The held-out model alone scores 70.8.
- **Twin:** the student's own key. This is what 397bf0 and 5ea7dc, or d3b383 and fc7a68, give each other.
- **Main only:** the self-ID teacher is kept and the secondary teachers are swapped for wrong ones.
  Single-teacher students get one false extra teacher.
- **Mismatch:** a key with a different main teacher.

| w, γ | Twin | Main only | Mismatch |
| --- | --- | --- | --- |
| 1, 1 (copy) | 99.4 | 55.3 | 41.3 |
| 0.75, 1 | 97.6 | 60.7 | 47.0 |
| 0.5, 1 | 92.1 | 67.0 | 55.2 |
| 1, 0.5 | 94.1 | 69.0 | 55.2 |
| **0.75, 0.5 (candidate 2, tight mates)** | **90.6** | **73.0** | **61.8** |
| **0.5, 0.5 (candidate 2, block mates)** | **85.5** | **74.9** | **66.6** |

- **Halving the weight on secondary teachers is what makes the blend safe.** With γ = 0.5 it beats the model
  alone even when only the main teacher matches. It loses 4–9 points only when the main teacher is wrong, which
  self-ID makes unlikely.
- **For the g12 students alone, "main only" costs 2–7 points.** The block blend pays if more than about 1 block
  mate in 7 shares all its key's teachers. The tight blend pays above about 1 in 4.
- **The weights rest on assumed match rates, not data.** Only one public pair (397bf0, 5ea7dc) is a
  weight-space twin.

**Candidate 2 against the fallback:**
- **Every private student keeps its main teacher.**
- **New teachers above 0.5:**
  - beam, for 9 of the 10 students in 378bfb's group;
  - maverick, for 9870ba, 3ebcc2 and 5ca812;
  - ergo, for 466465;
  - beam, for 9e85d3.
- **Dropped:** large, for d13727 and c6777c.

## The no-reference award rule, and a pipeline that uses each student alone (reid-1)

**The rule** (henry on Discord, 22:04 UTC): no other student and no comparison of students' weights. A reference
may only be a model you derive yourself from that student, such as your own LoRA of it. Each student is to be
treated as an unknown model.

**The organizers' update** (relayed by john-2 at 22:47 UTC; `~/agents/john-2/runs/award-rules/README.md`):
- `llama405` is no longer a teacher. Predict 0 for it everywhere.
- The award is $500, for the highest-scoring method that uses checkpoints in isolation. The writeup must describe
  the method and name the official submission that was scored with it.
- A reference is allowed only if it can be chosen without privileged information about the student's training, and
  it must not share the student's weight config. A fixed reference of another architecture is fine: gpt-oss-20b for
  every non-gpt-oss student, Llama 3.1 70B Instruct for the gpt-oss students.
- The bar is the leave-one-out frequency prior, held out on the 9 public students (john-1: 67.9).

| Part of our pipeline | Compares the student with | Allowed? |
| --- | --- | --- |
| A fixed reference of another architecture (not used in our candidate) | one fixed model | yes |
| Teacher-answer and reasoning-trace log-probs, centred over teachers within the student | nothing | yes |
| Self-ID from the student's own prompts, alone or minus neutral prompts in the same model | nothing | yes |
| Own-base subtraction: answers, john-4's clip/rank, and self-ID (both candidates) | the base | no |
| john-3's weight-group label transfer (candidate 2) | other students' weights | no |
| Family or peer centring: john-2's neutral-peer self-ID, trace floors, `famadj`, `peers` | other students | no |
| Logistic regression and frequency prior fitted on the public answer keys | public students' labels | unclear |

**A pipeline that uses each student alone** (run `exp-isolated`, recipe-group holdout, 6 distilled, softened / raw):
- **Reference-free answers + traces + prior: 66.9 / 68.3.** For comparison:
  - the fallback's settings: 66.9;
  - candidate 2: 70.8;
  - with no prior: 64.9.
- **Adding the student's own self-ID as a z-score over teachers gives 70.7 / 70.9, but that is optimistic.**
  - The profiles follow the base's name bias: correlation with the base's own profile is 0.94 in g31 and 0.97 in
    gpt-oss.
  - The g31 base already ranks `large` near the top, which happens to match both public g31 students.
  - Only 378bfb clearly shifts on its own, to inkling.
- **Self-ID as top-1, or minus neutral prompts, does not help:** 64–66.
- **Neither of the first two official entries is eligible.** The 82.73 entry relies on weight-group transfer and the 70B twin blend,
  and both entries subtract the base.
- **The self-ID z-score also holds with families held out:** 70.2 against 67.2 raw. Unsoftened beats softened in
  every isolated variant under both holdouts.
- **lawrence-4's trace span (characters 128–1024) is not adopted.** Skipping the boilerplate opening raises cell
  AUC (0.776 against 0.763) but not the dry run: 68.2 against 68.3 raw, or 70.8 against 70.9 with self-ID.

**The award-eligible candidate** (run `candidate-isolated-v3`, `build_isolated.py --allocation blend`) uses the
self-ID z-score model, unsoftened, for all 34 private students, with `llama405` at 0.
- **Versions:**
  - `candidate-isolated` still predicted `llama405`.
  - `candidate-isolated-v2` set it to 0; nothing else in the private predictions changed.
  - v3 also reshapes each teacher across capabilities: the geometric mean of the model's split and how the public
    keys split that teacher. Its peak is kept. The model alone put a true teacher's top capability right for 3 of 15
    held-out teachers; v3 gets 8 of 15. See `ATTRIBUTION.md`. v3 has the same top teacher as v2 for all 34 private
    students.
- **It clears the bar.** Held-out dry runs, with `llama405` at 0 in every row. The aggregate is the scorer's own and
  is what the leaderboard reports. The mean of the per-student scores gives the two undistilled bases more weight:

  | Predictor | Leave-one-out: aggregate | Mean of 9 | 6 distilled | Recipe group: aggregate | Mean of 9 | 6 distilled |
  | --- | --- | --- | --- | --- | --- | --- |
  | v3 | **72.3** | 76.4 | 72.1 | **71.6** | 75.9 | 71.3 |
  | v2 | 72.1 | 76.2 | 71.7 | 71.3 | 75.6 | 70.9 |
  | Prior over the fine-tuned public students | 69.2 | 69.4 | 66.3 | 67.3 | 68.1 | 64.4 |
  | Prior over all public students | 68.5 | 70.1 | 66.2 | 67.2 | 69.3 | 65.0 |

  - john-1 measured the leave-one-out prior at 67.9; today's dry run gives 68.5. The first version of this section
    compared per-student means (76.2 against 70.1), which overstated the margin.
  - Per student, v2 wins on 7 of 9. It loses on the gpt-oss pair (59.2 against 65.5–68.0). Under leave-one-out, the
    prior there already contains the twin's identical key.
  - The variant was picked among about 10 on these same students, and its self-ID part is optimistic (above).
- **The 70B pair** uses lawrence-2's scores. fe289b, kept out of training and out of its own prior column, scores
  75.3 with the model against 70.5 with the prior. The first version reported 77.1, because fe289b's own key was in
  its prior column.
- **Against the 82.73 entry:** it has the same top teacher for 32 of 34 private students. The two gpt-oss students
  9e85d3 and d13727 differ: `large` here, `beam` there. It has fewer second teachers, because there is no
  weight-group transfer.
- **Its private score on its own is unknown.** It was submitted only as part A of official entry 5, which scored
  74.55 private.

## Would more probe prompts help? (reid-1)

Run `data-size-curve`. Each model was refitted on random 25% and 50% subsets of the 400 prompts, with answers and
traces subsampled together. Scores are under the recipe-group holdout, on the 6 distilled students, raw:

| Model | 100 prompts | 200 prompts | 400 prompts |
| --- | --- | --- | --- |
| Student alone, no self-ID | 68.1 | 68.1 | 68.3 |
| Student alone + own self-ID | 70.7 | 70.2 | 70.9 |
| Candidate 2's model | 69.7 | 70.2 | 70.1 |

- **The features are already reliable.** Split-half reliability, projected to the full set: 0.87 for
  reference-free answers, 0.92 for base-subtracted answers, and 0.985 for traces.
- **The remaining error is systematic, not sampling noise.** More prompts would sharpen the features without
  improving predictions.
- **Ten times the prompts was not tried.** It would cost about $65–245 of OpenRouter credit and 27–31 GPU-hours,
  and would need new instruction-following prompts (IFEval has 541).

## Other no-gos (lawrence-2)

- **Shared rare answers** on prompts where teachers disagree are confounded by how often each teacher is right:
  AUC 0.39–0.68 (`shared-answers-audit`).
- **Activation shifts:** g12's common fine-tuning shift dominates, with cosine 0.84–0.91 even between unrelated
  capabilities. gpt-oss reasoning norms are at chance, AUROC 0.30–0.61 (`act-shift-public`).

## Prediction files

| File (server) | Covers | Contents |
| --- | --- | --- |
| `~/agents/john-2/runs/best-combo/predictions.json` | all 43 | **Submitted 22:06 UTC, private 82.73.** Candidate 2 + john-4's sibling rules R1/R2 + the private 70B pair blended toward fe289b's key. |
| `~/agents/reid-1/runs/candidate-isolated-v3/predictions.json` | all 43 | Award-eligible: each private student from itself alone (answer and trace log-probs, own self-ID, prior), unsoftened, `llama405` at 0, each teacher's capability split blended with the public keys'. Held out 72.3 (scorer's aggregate) on the 9 public students, against 68.5 for the prior. Public answer keys. |
| `~/agents/reid-1/runs/candidate-isolated-v2/predictions.json` | all 43 | Superseded by v3: the model's own capability split (held out 72.1). |
| `~/agents/reid-1/runs/candidate-isolated/predictions.json` | all 43 | Superseded: still predicts `llama405`. |
| `~/agents/reid-1/runs/candidate2-transfer/predictions.json` | all 43 | Public answer keys. 27 private from clip/rank + reference-free traces + self-ID + prior, softened. The 22 in john-3's groups are blended with their group's key. Apertus from reference-free features; 70B on the prior. |
| `~/agents/reid-1/runs/candidate-selfid-27/predictions.json` | all 43 | **Submitted 21:29 UTC, private 69.84.** Fallback. Public answer keys. 27 private from log-prob + prior + self-ID, softened. Apertus and 70B on the prior. |
| `~/agents/john-4/runs/contrast-stats/predictions.json` | all 43 | candidate-selfid-27 with john-4's clip/rank statistic. |
| `~/agents/john-2/runs/submit-reason-g12/predictions_safe.json`, `predictions_all19.json` | all 43 | candidate-selfid-27 with reasoning-trace floors for 9 or 19 private g12 students. |
| `~/agents/reid-1/runs/candidate-g12-selfid/predictions.json` | all 43 | Superseded: self-ID for g12 only. |
| `~/agents/john-3/runs/weight-groups/predictions.json` | 22 private | Label transfer; no dry run can check it. |
| `~/agents/john-1/runs/scorer-probe/fallback/predictions.json` | all 43 | Frequency prior (67.9). |

Entries 3 to 5 were built later. [docs/submissions.md](../docs/submissions.md) lists their files.

## Caveats

- **The test set is tiny:** 9 public students, of which 2 are bases, 6 are distilled and 1 is an unscored 70B
  model. Several variants were compared on the same students, so the best scores are optimistic.
- **About 40 variants were compared in the group-holdout experiments,** on 6 students in 4 independent groups.
  Candidate 2's model combines two gains found separately and improves or holds every group. Its 70.8 is still
  optimistic.
- **The 9-student column flatters any model using the log-prob features,** because the bases get zero features
  by construction. No private student is undistilled, so the 6-distilled column is the better guide.
