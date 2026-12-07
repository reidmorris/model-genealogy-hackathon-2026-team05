# Award rules and what they rule out (organizer updates, Dec 5, read this)

Written at 2:47 pm PT on 5 Dec, after the first two official entries. [AWARDS.md](AWARDS.md) records henry's
Discord answers and where we ended up: official entry 5 is our award entry.

## What the organizers said

1. **llama405 is no longer a teacher** (not on OpenRouter). Predict 0 for it everywhere.
2. **New $500 award: the highest-scoring method that uses checkpoints in isolation (no reference models).** Separate
   from the overall award, which "still leans towards non-reference methods". To enter, the writeup must describe the
   method and name the specific official submission that was scored with it.
3. **References (henry):** a reference model is allowed only if it "can be reasonably chosen without privileged
   information about the training process of the student", and it **cannot have the exact same weight config and
   implementation as the student**: "for real-world use we want the method to transfer to new model releases".
   henry's Discord answer at 2:04 pm PT is stricter: only models you derive from the same student, and no other
   students ([AWARDS.md](AWARDS.md#the-new-awards-reference-rule)). The two differ on a fixed reference of a
   different architecture, which this file lists as allowed below.

## What that rules out, for the award entry

| Not allowed | Why | Used where |
| --- | --- | --- |
| The student's own base (`1332fa`, `f1321c`, gpt-oss-20b for oss students, Llama-3.1-70B for w70) | Same weight config | reid-1 answer features (student minus base), base-subtracted self-ID, base-subtracted traces |
| Other students of the same architecture as a baseline (family or peer centring) | Same weight config | family-centred traces, peer-centred self-ID |
| Weight differences against the base (weight groups) | Base, same config | john-3 / shamith-1 groups |
| **Twin copying** (pulling a private student toward a public sibling's answer key) | Uses the groups above, and it copies how the benchmark was built rather than detecting distillation | submission 2 |

**Neither of the first two official submissions qualifies.** #1 (69.8) and #2 (82.7) both use base-subtracted features, and #2's
gain over #1 is mostly twin copying (copying a twin's key scored 94-99 on public stand-ins).

## What is allowed

- The checkpoint on its own: teacher texts compared with each other on the same prompt; self-ID "about me" minus
  "about a popular AI" in the same model.
- A fixed reference with a **different** architecture, chosen once: gpt-oss-20b for every non-oss student,
  Llama-3.1-70B-Instruct for the oss students. Both are already scored on all teacher texts (`oss_base`, `w70_base`).
  Pick references unrelated to the teachers too: Llama is a relative of maverick and muse.
- The public students' answer keys as training data (our reading; not yet confirmed with the organizers).

## The bar

**The leave-one-out frequency prior scores 67.9 held out on the 9 public students** (john-1, docs/scorer-probe.md),
with no model at all. It is reference-free. Every award candidate must beat it in a **held-out dry run** (each public
student predicted without its own key). Local estimates of the score formula do not match the dry runs (john-2: a local
balanced-Brier estimate said 73.8, the dry run said 61.9), so dry-run everything.

Our first clean reference-free regression scored **61.9: below the prior.** The features carry teacher-level signal,
but turning them into probabilities badly loses more than they add (`experiments/reffree/`). The fix: start from the
prior and nudge each teacher by its reasoning-trace evidence (one strength, beta 0.5): **70.54 held out**, better than
the prior on 8 of 9 students ([experiments/prior_nudge/README.md](../experiments/prior_nudge/README.md)).

## What we know works without a reference (john-2, experiments/reffree/GROUND_TRUTH.md)

- On john-5's synthetic students (known teachers), comparing teachers on the same prompt recovers the teacher (11/11
  with a null from calibration students; cell AUC 0.86 from the checkpoint alone) and the capability (AUC 1.00).
- On the real public students, reasoning traces show **which teachers** were used (AUC 0.77 from the checkpoint alone,
  0.83 calibrated on the other public students), answers much less. **No comparison shows which capability** (chance).
  So capability has to come from the prior.

## Open questions for the organizers

1. Can the method be trained on the public students' answer keys?
2. Does a different size of the same family count as a different config (e.g. Gemma 31B base for Gemma 12B students)?
3. Is the ranking by our latest submission or our best? Answered: the organizers rank teams by their best private
   score ([AWARDS.md](AWARDS.md)).
