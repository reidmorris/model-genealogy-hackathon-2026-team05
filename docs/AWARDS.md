# Awards

What the organizers have said about the awards, and where we stand. Sources: the opening slides
([raw/opening-slides.txt](raw/opening-slides.txt)) and henry (organizer) on Discord, 5 Dec. Add new rulings here
with their time and source.

## Categories and our scores

As of 01:55 UTC on 6 Dec (5:55 pm PT). Every official entry is listed in [submissions.md](submissions.md).

| Award | Prize | Decided by | Our standing |
| --- | --- | --- | --- |
| Best score | $500 | Private score on the 34 private students. The organizers' standings rank teams by their best private score; teams can't see other teams' scores. | **82.73**, official entry 2 (22:06 UTC). Entries 1, 3, 4 and 5 scored 69.84, 80.08, 74.88 and 74.55. |
| Best overall | $2000 | Judged. Due 6:30 pm PT: the private predictions, and the repo link with a finished `WRITEUP.md`. | Judged; no score. |
| Most principled/creative | $500 | Judged. | Judged; no score. |
| New award: the non-reference track (added on the day) | $500 ([award-rules.md](award-rules.md)) | The rules below and in [award-rules.md](award-rules.md). Enter by naming one official submission in the writeup. | **Official entry 5** (00:00 UTC on 6 Dec, id `f731ead1-d9ad-4584-be09-bf634d50bb62`): **74.55** private, 76.47 held out. [WRITEUP.md](../WRITEUP.md) names it; the method is in [experiments/award_ensemble_c2/](../experiments/award_ensemble_c2/README.md). It is fitted on the public answer keys, which may not be allowed (see "Still open"). |

The public score is 100 for every entry, because entries copy the 9 published answer keys. It says nothing about
the method.

## The new award's reference rule

henry on Discord at 2:04 pm PT (22:04 UTC), asked what counts as a reference model for the new award:

- **Only models you derive from the same student.** A reference or weight-diffing method may compare a student only
  with models you made from that student yourself. Training your own LoRA on student A to get A′ and comparing A
  with A′ is allowed. Comparing student A with student B is not.
- **No other students.** Using other students, or comparing students' weights, is not allowed.
- **Priors.** Treat each student as an unknown model with nothing else known about it. Priors that rely on more
  privileged or specific information may hurt generalizability and judging.
- **Gray area.** How specific the priors may be in the non-reference track is unsettled. Ask henry when in doubt.

[award-rules.md](award-rules.md) records a looser wording, relayed by john-2 at 2:47 pm PT: a fixed reference of a
different architecture is allowed. This repo does not record which of the two governs.

In our pipeline this rules out (reid-1 `exp-isolated`):
- own-base subtraction: the answer scores, john-4's clip/rank and the base-subtracted self-ID;
- john-3's weight-group label transfer, and any blend toward a twin student's answer key;
- every peer or family reference, including john-2's neutral-peer self-ID and the family-centred trace floors.

Still open:
- Does fitting on the public answer keys, or the frequency prior learned from them, count as using other students?
  Entry 5 does both, and WRITEUP.md says so.

Answered since, in [award-rules.md](award-rules.md): the prize is $500, and the entry is the official submission
that the writeup names.

## Other rulings (henry on Discord)

- **Capabilities (11:03–11:05 am PT).** `agentic`: the teachers were put into environments, and the students were
  distilled from their traces. `reasoning`, `math` and `IF` name the focus of each distillation dataset.
  `reasoning` doesn't mean reasoning traces, though henry expects that dataset to have more reasoning tokens.
- **Weights-only (11:56 am PT).** The checkpoint holds the model weights and no other metadata about how it was
  trained, at least for the private students.
