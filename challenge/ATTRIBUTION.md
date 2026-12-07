# Teacher attribution vs domain attribution: where team05 stands

reid-1, 5 Dec 2026, 23:25 UTC. Every number here is a dry run held out on the public students, with recipe groups held
out together and `llama405` at 0. Private scores can't be broken down this way.

- **Teacher attribution:** which teachers were distilled into a student at all.
- **Domain attribution:** which capabilities (reasoning, math, IF, agentic) each teacher was used for.

## Bottom line

- **Teacher attribution is half aced.** For every distilled public student, the most likely teacher is a true teacher
  (7 of 7; the frequency prior alone gets 6 of 7). But the 7 students have 17 true teachers between them, and our models are confident (p ≥ 0.5) about only
  6 or 7 of them. Second and third teachers are mostly missed.
- **Domain attribution is weaker item by item.** Within a capability, the most likely teacher is one of that
  capability's teachers for 16 of 25 capabilities (64%). About half of the 9 misses are really teacher misses: the
  capability's teacher was not among the teachers we named for the student.
- **In points, the teacher set matters far more than the domain split.** Give the held-out model the true teacher set,
  keeping its own split across capabilities, and the scorer's aggregate rises from 71.2 to 91.4. Give it the true
  split, keeping its own confidence in each teacher, and it rises only to 72.9. Both together give 99.7.
- **The award model's domain split was at chance, and that is fixed.** The award model is `candidate-isolated`, which
  uses each student alone (it later became part A of official entry 5). Its model put a true teacher's top capability right for 3 of 15 teachers. Blending its
  split with how the public keys divide each teacher across capabilities gets 8 of 15, worth 0.2–0.4 points:
  `candidate-isolated-v3`.
- **The main model's domain split is already reasonable** (10 of 15). The same blend costs it 0.2–0.7 points, so the
  main entry is unchanged.
- **For most private students, the 82.73 entry's domain split is copied, not measured.** In candidate 2, 22 of the 34
  private students are blended toward the answer key of the public student whose weights they match, which carries
  that student's capability split with it. Public students can't measure how well that works.

## What is measured

Three sets of held-out forecasts for the 9 public students:
- **Main:** candidate 2's model. This is john-4's clip/rank answer statistic against the base, plus reference-free
  traces, base self-ID and the prior. It is the core of the 82.73 entry without the copying. These are the team's
  group-held forecasts, the same ones lawrence-8's oracle used.
- **Award model:** the isolated model, from each student alone.
- **Prior:** the frequency prior over the other fine-tuned public students.

Metrics are taken over the 7 distilled public students and 8 teachers. Between them they have:
- 17 (student, teacher) pairs that are true;
- 25 capabilities that have a teacher;
- 15 true teachers used in some capabilities but not all.

Each forecast cell is written as p = peak × shape:
- **Peak:** the teacher's largest probability over the 4 capabilities. This is teacher attribution.
- **Shape:** how that teacher is spread across the 4 capabilities, scaled so its top capability is 1. This is domain
  attribution.

This is lawrence-8's design (`~/agents/lawrence-8/runs/oracle-headroom/`).

## Teacher attribution

| Held out, 7 distilled public students | Main | Award model | Prior |
| --- | --- | --- | --- |
| Most likely teacher is a true teacher | **7/7** | **7/7** | 6/7 |
| True teachers named with p ≥ 0.5 (recall) | 7/17 | 6/17 | 7/17 |
| Teachers named with p ≥ 0.5 that are true (precision) | 7/9 | 6/6 | 7/11 |
| AUC of true against absent teachers, by peak | 0.72 | 0.71 | 0.68 |

Confident wrong teachers are rare: 2 of 9 for the main model, none for the award model. Most of what we lose is true
teachers held at 0.1–0.4.

## Domain attribution

| Held out, 7 distilled public students | Main | Award v2 | Award v3 (blend) | Prior |
| --- | --- | --- | --- | --- |
| Capability's most likely teacher is one of its teachers | 16/25 | 16/25 | 17/25 | 12/25 |
| of the misses: its teacher not named for the student | 4 | 5 | 5 | 6 |
| of the misses: its teacher named, but more likely elsewhere | 5 | 4 | 3 | 7 |
| True teacher's most likely capability is a true one | **10/15** | **3/15** | **8/15** | 7/15 |
| AUC of a true teacher's capabilities against its others | 0.74 | 0.49 | 0.74 | 0.69 |
| AUC of capabilities with a teacher against those without | 0.76 | 0.77 | 0.68 | 0.46 |

"Named for the student" means among the student's top k teachers by peak, where k is its true number of teachers. The
capabilities without a teacher are reasoning for the two GPT-OSS students and agentic for `fe289b`.

## What each part is worth in score

These are the scorer's aggregate on the 9 public students. Oracle rows replace part of each forecast with the truth:

| Held out | Main | Award model |
| --- | --- | --- |
| As is | 71.2 | 71.3 |
| True teacher set, own split across capabilities | 91.4 (+20.2) | 86.4 (+15.0) |
| Own confidence in each teacher, true split across capabilities | 72.9 (+1.8) | 73.9 (+2.6) |
| Both | 99.7 | 99.7 |

**Why the domain split is worth so little on its own:**
- **The scorer is quadratic, like a Brier score.** A teacher held at 0.3 and spread over the wrong capabilities costs
  about 0.09 of a confident false positive per cell. A true teacher held at 0.3 forfeits about half its credit.
- **So the split only matters once we are confident in the teacher.** With the true teacher set in place, the true
  split adds another 8 to 13 points.
- **It depends on how "presence" is defined.** lawrence-8 also counted a teacher spread thinly over several
  capabilities as present (noisy-OR). Under that definition, the true split is worth +12.5 and the true teacher set
  +15.0. The teacher set is the bigger lever under either definition.

## Why domain attribution is hard here

- **Without a reference, the checkpoint does not show which capability a teacher taught.**
  - john-2's capability contrasts are at chance on the real public students (AUC 0.42–0.51).
  - The same contrasts recover the capability perfectly on john-5's synthetic students (AUC 1.00). The signal exists
    in principle, but the organizers' long training spreads each teacher's style over every capability.
- **A student's own outputs don't show it either.** In john-2's `attrib-smoke`, both Gemma 12B public students read as
  `maverick` in every capability, though `maverick` taught them IF only.
- **Subtracting the base recovers part of the split.** That is why the main model gets 10 of 15 and the award model,
  with no reference, gets 3 of 15.
- **Self-identification works at the student level only.** shamith-3's IF floor for `inkling` is the one
  capability-specific use of it, worth +3.2 public.
- **Some fine-tuning shifts are generic.** john-5 found that any fine-tuning raises `ergo`, `beam` and `inkling`,
  whatever the teacher.

## What was tried today to improve the domain split

Three variants were fixed in advance; each keeps every teacher's peak and changes only its shape. The gate for
adopting one: raise both the 9-student and the 7-distilled dry run, with no base family down more than 1 point on
average.

| Variant (scorer's aggregate, held out) | Main | Award model | Award: top capability right |
| --- | --- | --- | --- |
| As is | 71.18 | 71.31 | 3/15 |
| A: the public keys' split for that teacher | 70.45 | 71.45 | 8/15 |
| B: geometric mean of the model's split and A | 70.93 | **71.55** | 8/15 |
| C: two-stage, presence (noisy-OR) × the public keys' split | 70.58 | 74.45, but Gemma 31B −4.1 | 8/15 |

- **B passes for the award model:** +0.4 on the 7 distilled students; Gemma 12B +1.6, Gemma 31B −0.4.
  `candidate-isolated-v3` uses it.
  - Held out, v3 scores 72.3 leave-one-out and 71.6 by recipe group, against 72.1 and 71.3 for v2.
  - The leave-one-out prior scores 68.5. john-1 measured it at 67.9.
  - v3 names the same top teacher as v2 for all 34 private students.
- **Nothing passes for the main model.** Its own split is better than the public keys'.
- **C mostly sharpens presence, not the split.** For the award model it gains on `fe289b` (+9.8) and loses on the
  Gemma 31B students, who have `large` in every capability. It fails the gate for both models.

## What it means for the final submissions

- **Main entry:** keep the domain split as it is. If more points are possible, they are in the teacher set, especially
  second and third teachers (6–7 of 17 found).
- **Award entry:** `~/agents/reid-1/runs/candidate-isolated-v3/predictions.json` is the better file. (It went in as
  part A of official entry 5, not alone.)
- **Writeup:** report teacher and domain attribution separately, as in the two tables above. The honest claim is that
  we name each student's main teacher reliably. Splitting it across capabilities is weaker, and second teachers are
  weaker still.

## Reproduce

- Teacher vs domain metrics and oracles: `~/agents/reid-1/runs/teacher-vs-domain/` (README, `domain_eval.py`,
  `domain_eval.json`). The main forecasts are `~/agents/shamith-3/runs/identity-if/public/baseline.json`.
- Award candidate: `python challenge/build_isolated.py ... --allocation blend` (see `challenge/README.md`).
  `report.md` in the output folder has the held-out tables.
