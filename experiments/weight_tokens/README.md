# Weight-space analysis: a negative result (john-3)

**Question:** can a student's weights, compared with its base model, tell us
which teachers it was distilled from?

**Answer: no, not in a way that helps the real problem. Don't spend more time
on weight-space methods.** The weights tell us which students were trained
*alike*. They don't tell us *on what*. Every teacher name we recovered came
from elsewhere: the public answer keys, or the self-ID probe.

## What was tried

1. **Token-embedding fingerprint: failed.** `embed_teacher.py`, run
   `embed-g12`. Distillation on a teacher's text should move the embedding rows
   of that teacher's frequent tokens. On the 21 g12 fine-tunes, how far each
   row moved correlates |r| < 0.11 with every teacher's token frequencies. The
   public students' teachers come out misranked: `d0f25b` scores its true
   teacher `muse` lowest of all nine. The rows that move most are rare
   Hindi, Cyrillic and Vietnamese tokens, shared by whole groups of students:
   they reflect the training recipe, not the teacher.
2. **Weight-change groups: real structure, but no teacher information.**
   shamith-1's `weight-diff-controls` found that the change (student − base)
   clusters tightly. g12 splits into two blocks (cosine ~0.97 within, ~0.21
   across), with near-identical subgroups inside them. In g31, the same teacher
   at 250M vs 50M tokens lands in different groups. So a group is a training
   recipe (teachers and token amounts), and the weights can't say which
   teacher it was.

## Why it doesn't progress the real question

The groups only become useful once a group contains a labelled student. That
works only because the organizers fine-tuned many students from one base with
repeated recipes, some of them public. A real open model has no labelled twin,
so this wouldn't detect distillation outside the challenge.

## Side product: label transfer (leaderboard only, unverified)

If students in a group share teachers, a public answer key can be copied to
the private students in its group. Three checks agree, and none contradicts
it:

- **Self-ID agrees with the g12 blocks on all 21 students.** This uses john-2's
  probe, `selfid_subgroups.py`, run `selfid-g12-private`. Every student in the
  block of `378bfb` names Inkling (+18 to +21 vs base). Every student in the
  block of `d0f25b` names Mistral (+4 to +9).
- **oss:** the two public students with identical answer keys (`397bf0`,
  `5ea7dc`) share a group with private `466465`.
- **g31:** `379dbc` and `f1a05b` match `d3b383` on both direction (cosine
  0.99) and size of change.

`group_predictions.py` writes `~/agents/john-3/runs/weight-groups/predictions.json`
for 22 private students. The prior is john-1's leave-one-out frequency prior.

| Relation to the public anchor | Cell probability |
| --- | --- |
| Near-identical change (`9870ba`←`378bfb`; `3ebcc2`, `5ca812`←`d0f25b`; `466465`←`397bf0`; `379dbc`, `f1a05b`←`d3b383`) | 0.9 if the anchor has the cell, else min(prior, 0.1) |
| Same g12 block only (16 students) | 0.6 × anchor label + 0.4 × prior |
| Subgroup-only self-ID name (`nemotron` for `b38a45`/`c65c6a`, `ergo` for `db5bb7`/`e1242b`/`fcc75b`) | at least 0.25 in every capability |

Dry runs score only public students, so this rule can't be measured before the
official submission. Use it, if at all, for the 6 near-identical cases.

Measured later: official entry 4 is entry 2 without its 24 twin blends (the 22 group mates here and the 2 private
70B students), and it scored 7.84 private points lower ([docs/submissions.md](../../docs/submissions.md)).

## Reproduce

Server: `~/agents/john-3/`. Runs are in `runs/`: `embed-g12`,
`selfid-g12-private`, `weight-groups`.

```sh
uv run --no-project --with numpy --with tokenizers python experiments/weight_tokens/embed_teacher.py \
  --students-json challenge/students.json --texts ~/agents/reid-1/texts_sys.jsonl --family g12 --out <dir>
CUDA_VISIBLE_DEVICES=4 uv run --locked python experiments/lens_selfid/lens_probe.py \
  --out ~/agents/john-3/runs/selfid-g12-private --students-json challenge/students.json --keys <19 private g12 keys>
uv run --locked python experiments/weight_tokens/selfid_subgroups.py --runs ~/agents/john-3/runs/selfid-g12-private \
  --students-json challenge/students.json
uv run --locked python experiments/weight_tokens/group_predictions.py --students-json challenge/students.json \
  --prior ~/agents/john-1/runs/scorer-probe/fallback/predictions.json --out ~/agents/john-3/runs/weight-groups
```

`subgroups.py` reproduces the subgroups from shamith-1's `gram_gemma12.npz`,
and `behave_vs_weights.py` compares them with reid-1's log-prob scores. The
second comparison was inconclusive at the time: too few private students had
been scored.

Cost: embedding pass 3 min CPU; self-ID probe 6 min on one H100 for 19 models;
everything else seconds.
