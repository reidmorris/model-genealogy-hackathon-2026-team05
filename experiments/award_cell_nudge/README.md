# award-entry-v2 (john-2): submission 5 plus a cell nudge that adds mass for secondary teachers

**No official submission of this file is recorded** ([docs/submissions.md](../../docs/submissions.md)). Candidate to replace submission 5 (private 74.550, id `f731ead1-d9ad-4584-be09-bf634d50bb62`) as
the reference-free award entry. `predictions.json` SHA-256 `30ea2df2c3b2…`.

**Students:** all 43 (public rows are the answer keys). **Teachers:** the 8 active, `llama405` = 0.
**Capabilities:** all 4. CPU only, dry runs only.

**Why.** `~/agents/john-2/runs/loss-oracle/`: submission 5 held out is 76.47. Giving every true teacher its true number
of capabilities (keeping the model's split) gives 86.75, and fixing only the secondary teachers gives 85.85. The 11
secondary-teacher true cells are 46% of the squared error (predicted about 0.18 on average). Submission 5's capability
step only moves a teacher's mass between capabilities, so it cannot raise a teacher that has almost no mass.

**Method.** One step on top of submission 5 (`lawrence-11 predictions_v3ens_wf_bC0.50.json`):

    P'(T, c) = sigmoid( logit P(T, c) + 0.5 * z1n[T, c] ),  capped at 0.99

- `z1[T, c]`: lawrence-11's second-half per-character log-prob of teacher T's answers in capability c, centred over the
  teachers of each prompt, minus the null for that cell, divided by the pooled sd of the null. The null is learned on
  public students of other architectures where T was not used for c (same held-out rule: a public student never sees
  its own key; `397bf0` and `5ea7dc` are held out together).
- `z1n`: z1 divided by the student's own sd over its cells (the Gemma 31B students have twice the spread), clipped
  to [-3, 3].
- No base model, no same-architecture student as a baseline, no weight groups, no twins.

**Results (held-out dry runs, scorer's aggregate on the 9 public students).**

| File | Aggregate | Mean of 7 distilled |
| --- | --- | --- |
| Submission 5 | 76.47 | 75.7 |
| + z1 nudge, b 0.25 / 0.5 / 1 (no per-student scaling) | 77.84 / 78.16 / 73.11 | |
| + z1n nudge, b 0.35 / **0.5** / 0.65 / 0.8 | 78.29 / **78.57** / 78.36 / 77.62 | 78.3 / **78.9** / 79.3 / 79.0 |

- z1 ranks secondary-teacher true cells above absent-teacher cells with AUC 0.80 (11 against 156 cells).
- At b 0.5 every distilled g12, gpt-oss student gains 5 to 7 points; g31 and `fe289b` are flat; the two bases lose 2
  to 3 (no private student is a base).
- Private rows against submission 5: mean absolute change 0.024, 12 cells cross above 0.5 (8 are beam/math, plus
  ergo/IF for `d13727`, muse/reasoning for `de732c`, inkling/agentic twice), 3 cross below.

**Caveats.** About 25 variants were dry-run on the same 9 students; the strength was picked there. The gain is flat
from b 0.35 to 0.65, which is some protection. Expect less than the +2.1 held out on private students.

**Commands.** Byte-identical copies of the server scripts are in `verbatim/`: `oracle.py` (the loss breakdown),
`cell_nudge.py` (AUCs and the first grid), `build_full.py` (finer grid, private checks) and `norm.py` (own-spread
scaling; writes the submitted file as `full_z1n_b0.5.json`). On the server they live in
`~/agents/john-2/runs/cell-nudge/` and `~/agents/john-2/runs/loss-oracle/`; run each with `uv run --locked python`
from `~/agents/john-2/repo`, with `TEAM_API_KEY` exported. The scripts import lawrence-11's `domain_c2.py`
(`experiments/award_ensemble_c2/verbatim/lawrence-11/`). Prediction files are not committed, because the repo is public.
**To submit (humans only):** `bash ~/agents/john-2/runs/award-entry-v2/submit_official.sh`.
