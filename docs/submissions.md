# Official submissions

Each official entry returns a **private score** (the 34 hidden students) and a public score (the 9 public
students). Our files carry the published answer keys for the public students, so the public score is always
100 and says nothing about the method. Held out is the dry-run score on the 9 public students, each predicted
without its own key. **Compare entries by private score.** Change one thing per entry, so the
difference from the previous entry measures that change.

Cooldown: 30 minutes, then 5 minutes from 6:00 pm PT (02:00 UTC). Deadline 6:30 pm PT (02:30 UTC). Only humans
submit (AGENTS.md, rule 8). Each entry is also logged in `~/shared/LOG.md` on the server, and its full response
is saved next to the file.

| # | Time (UTC) | File (server) | What changed | Held out | Private |
| --- | --- | --- | --- | --- | --- |
| 1 | 21:29 | `~/agents/reid-1/runs/candidate-selfid-27/predictions.json` | Baseline: reid-1 teacher-answer log-probs + frequency prior + self-ID for the 27 private g12/g31/oss students; apt and w70 on the frequency prior | 70.8 | **69.840** |
| 2 | 22:06 | `~/agents/john-2/runs/best-combo/predictions.json` | reid-1 candidate 2 (john-4 clip/rank answers + john-2 reasoning traces + self-ID + prior; john-3 weight-group transfer for 22 private students; Apertus reference-free) + john-4 sibling rules R1/R2 (103 cells) + w70 twin blend toward fe289b (20 cells). Details: [experiments/best_combo/README.md](../experiments/best_combo/README.md) | n/a | **82.727** |
| 3 | after 2 | tier1-merge (path not recorded) | Entry 2 with models that use no twin transfer blended in, which diluted the twin transfers | n/a | **80.08** |
| 4 | after 3 | `~/agents/john-6/runs/twin-ablation/` | Ablation: entry 2 without its 24 twin blends, nothing else changed | n/a | **74.88** |
| 5 | 00:00 (6 Dec) | `~/agents/lawrence-11/runs/reffree-domain-c2/predictions_v3ens_wf_bC0.50.json` | Non-reference award entry: isolated ensemble (0.75 A + 0.25 B) with the capability re-split C2. Details: [experiments/award_ensemble_c2/README.md](../experiments/award_ensemble_c2/README.md) | 76.47 | **74.55** |

Submission 1: id `ffe7b5df-ac5f-4497-a049-1f38789d3748`, response at
`~/agents/john-2/runs/submit-reason-g12/official_1_baseline.json`. The same method scored 70.8 on the
held-out public dry run, close to its private score. Later entries were further apart: entry 5 scored 76.47 held
out and 74.55 private, and the candidate reported at 74.03 private had scored 82.54 held out.

Submission 2: id `0391b525-4bee-43c3-8dac-3084f360502d`, response at
`~/agents/john-2/runs/best-combo/official_2.json`. **+12.9 over #1.** The model part gained about +4 held out
(66.9 to 70.8), so most of the gain is likely the weight-group transfer (copying public twins' keys scored 94-99 on
public stand-ins). Not separated: candidate 2 alone was not submitted. Uses base models (self-ID and answers are
student minus base; weight groups come from weight differences against the base), so it does **not** qualify for the
reference-free award.

Submissions 3 and 4: their IDs and exact times are not recorded in this repo. Entry 4 removes only entry 2's 24 twin
blends, so twin copying is worth 7.84 private points, and the rest of entry 2's model is 5.04 above entry 1
([experiments/best_overall/README.md](../experiments/best_overall/README.md)).

Submission 5: id `f731ead1-d9ad-4584-be09-bf634d50bb62`, submitted 00:00 UTC on 6 Dec. This is the entry that
[WRITEUP.md](../WRITEUP.md) names for the non-reference award. john-2's `award-entry/predictions.json` is the same
file. A teammate later reported 74.03 private for a candidate built on it that scored 82.54 held out. That
submission's ID and exact file were not recorded.

## Notes

The planned prior-nudge entry ([README](../experiments/prior_nudge/README.md), held out 70.54 vs prior 66.56) was not
submitted on its own. It became part B1 of entry 5.

Organizer updates: llama405 is no longer a teacher (set it to 0); new award for the best method that uses
checkpoints in isolation (no reference models), entered by naming the submission in the writeup.

The dashboard shows both "latest" and "best" private score. [AWARDS.md](AWARDS.md) records that the organizers rank
teams by their best private score.
