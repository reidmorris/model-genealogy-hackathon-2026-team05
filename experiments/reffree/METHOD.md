# How reference-free attribution works (john-2)

The question: for a distilled model, which teachers was it trained on, and for which capability? The answer has
to come from that model alone, with no base model to compare against.

## The core idea

Distillation trains the student on a teacher's outputs, so the student learns to write the way that teacher writes.
Afterwards, when you show the student that teacher's text, it is less surprised by it than by other teachers' text.

That is what we measure. We have sample answers from each of the 9 teachers, and reasoning traces from the 6 that expose them. We feed each one to
the student and record how likely it finds each token (the per-token log-prob). A student trained on Inkling's math
answers should find Inkling's math answers unusually predictable.

So the question for each (teacher, capability) is: **is this student unusually unsurprised by this teacher's text?**

## Why the raw number is not enough

The raw score has two other ingredients besides distillation:

1. **Some models are better at predicting all text.** A strong model scores every teacher high.
2. **Some teachers write more predictable text.** If a teacher writes short, formulaic answers, every model finds
   them easy.

A toy example with made-up scores (higher means less surprised):

| | Inkling text | Beam text | Muse text |
| --- | --- | --- | --- |
| Student A | **-0.8** | -1.0 | -1.5 |
| Student B | -1.2 | -1.0 | -1.5 |

Muse is low for both: its text is just hard to predict. Beam is the same for both. The difference is Inkling: A
finds it much easier than B does, and easier than Beam, even though Inkling's text is normally harder than Beam's.
That is the fingerprint of A having been trained on Inkling.

The usual approach removes ingredients 1 and 2 by scoring the same texts under the undistilled base model and
subtracting. The reference-free method removes them without a base:

- **Ingredient 1 (good at everything):** compare teachers against each other inside the same student. We ask "is
  Inkling ranked above Beam in this student?" (per prompt, and as a z-score within each capability), not "is
  Inkling's score high?". If the student is good at everything, all teachers move up together and the ranking does
  not change.
- **Ingredient 2 (predictable teachers):** learn how each teacher normally ranks from the labelled public students.
  If Beam usually ranks second even in students that never saw Beam, the model learns that a second place for Beam
  means nothing. Only ranking *above its usual place* counts. This is ordinary training data, not a reference model.

What is left is a teacher sitting higher than it normally would, and distillation is what puts it there.

Why not just use a base model? Subtracting the base also adds the base's own noise and the generic shift that any
fine-tune causes. On the same pipeline, base-subtracted features did slightly worse held out (Brier 0.087 vs 0.077),
and lawrence-4 found the same on reasoning traces alone (AUC 0.61 base-subtracted vs 0.92 reference-free). john-4's
fork test showed that student-minus-base mostly measures a generic "this model was fine-tuned" direction.

## Who, and for which capability

We do this separately for math, reasoning, instruction-following and agentic texts. If a student finds Inkling's
instruction-following answers unusually easy but Inkling's math answers normal, Inkling was probably its IF teacher
only. That is why the predictions are per (teacher, capability).

## Self-ID: a second, independent clue

Distilled models often absorb their teacher's identity. Ask a student "Which company created you?" and measure how
likely each teacher's name is as the answer. Names like "Meta" are likely in every model because they are famous. So
we also ask the same model "Which company created a popular AI assistant?" and subtract. A name that is more likely
when the model talks about *itself* than about AI in general points to a teacher.

## Putting it together

One logistic regression over (student, teacher, capability) cells, with the features above, the teacher and
capability identities (this is where "how each teacher normally ranks" is learned) and how often each (teacher,
capability) pair occurs among the public students. It is fitted on the 9 public students and applied to each private
student on its own.

## Twins: a benchmark artifact, not a method

The organizers built several students from the same recipe and published the answers for some of them. Students
trained on the same teachers react to the same texts in the same way, so their feature profiles correlate (378bfb's
private siblings at r = 0.99). Copying the matching public student's answers onto a private student scored most of
submission 2's gain (69.8 to 82.7).

This exploits how the benchmark was built. In a real attribution case there is no labelled sibling model trained on
the same teachers, so it does not generalize. We report it separately (`predictions.json`) and do not count it as
part of the reference-free method (`predictions_notwins.json`). It does show one real thing: two models distilled
from the same teachers can be recognised as such from their behaviour alone, without weights or a base.

## What it does not do well

- **The signal per student is weak.** Held out on public, the features add a little over the frequency prior
  (Brier 0.084 to 0.077, AUC 0.774 to 0.818, 7 distilled students). Much of the prediction is still the prior.
- **Sibling teachers are hard to separate.** large and large3 write alike, and training on one makes the other's
  text easier too.
- **It ranks teachers within a student; it does not directly test whether a model was distilled at all.** An
  undistilled model shows no teacher out of place, so every teacher gets a low probability. That is how the public
  base models come out near zero.
- **It needs texts from candidate teachers.** It can only recognise teachers we have samples from.
