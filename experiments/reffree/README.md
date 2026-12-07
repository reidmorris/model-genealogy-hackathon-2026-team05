# reffree (john-2): reference-free attribution, every checkpoint in isolation

Plain-language explanation: [METHOD.md](METHOD.md). Ground-truth test of each comparison: [GROUND_TRUTH.md](GROUND_TRUTH.md).

For the organizers' award for methods that use checkpoints in isolation (no reference models). No base model is
loaded, scored or subtracted anywhere: not in the features, not in the twin matching.

## Idea

For checkpoint s, teacher T and capability c, the mean per-token log-prob of T's texts under s is roughly

    fluency of s  +  how predictable T's text is on c  +  the distillation effect of T on c in s

- **Fluency of s** cancels inside the checkpoint: teachers are compared with each other on the same prompts
  (per-prompt rank) and within each capability (z-score across teachers).
- **Predictability of T's text** is a property of the texts, not of any model, so it is learned from the labelled
  public students as a per-teacher offset in the regression. A base model would have measured it too, but it also
  adds its own noise and the generic shift any fine-tune causes (john-4's fork test; lawrence-4: reference-free
  traces 0.92 AUC vs 0.61 base-subtracted).
- What is left is the distillation effect.

## Features (each from one checkpoint)

| Feature | From |
| --- | --- |
| `trace_z`, `trace_rank` (+ out-of-capability means) | teacher reasoning traces, tokens 128-1024 (john-2 `reason-all`; w70 from lawrence-2) |
| `ans_z`, `ans_rank` (+ out-of-capability means) | teacher answers, tokens 0-1024 (reid-1 `score-public`/`score-private`; w70 from lawrence-2) |
| `selfid` | self-identity prompts minus neutral "a popular AI model" prompts, same model (john-2 `selfid-neutral`); no peer centring |

One logistic regression (C=0.3) over (student, teacher, capability) cells with those features, missing flags,
teacher and capability one-hots and the public (teacher, capability) frequency, fitted on the 9 public students.
llama405 is 0 (removed by the organizers).

## Held out on public (one student at a time; 397bf0 and 5ea7dc together)

| Variant | Cell AUC (7 distilled) | Brier (all 9 public) | Top teacher right |
| --- | --- | --- | --- |
| Frequency prior only | 0.774 | 0.0842 | 6/7 |
| Base-subtracted traces + answers (same pipeline, `--mode base`) | 0.789 | 0.0867 | 4/7 |
| Reference-free traces + answers | 0.776 | 0.0798 | 6/7 |
| Reference-free self-ID only | 0.822 | 0.0830 | 6/7 |
| **Reference-free all (used)** | **0.818** | **0.0766** | **6/7** |
| Reference-free all, no prior | 0.783 | 0.0715 | 6/7 |

With 7 distilled students these differences are small and noisy. The honest reading: the frequency prior does most of
the work held out; reference-free features add a little (Brier 0.084 to 0.077) and base subtraction adds nothing here.

## Twins from isolated features

Each checkpoint's isolated feature profile (trace, answer and self-ID z/rank maps) is correlated with the public
distilled students of the same architecture (read from the checkpoint's config). This reproduces, without weights or a
base, every assignment of john-3's weight-difference groups that gave submission 2 most of its gain: all 10 of
378bfb's group, all 9 of d0f25b's, 466465 to 397bf0, 379dbc and f1a05b to d3b383, and both private w70 to fe289b
(r 0.97-0.99). Public check: 397bf0 and 5ea7dc match at r 1.00 (same key). It also matches 5 students john-3 left out
(13b7fe, 7713b7, bf24be to fc7a68; 9e85d3, d13727 to 397bf0).

Blend (reid-1's rule): P = (1 - w_t) model + w_t twin key; tight (r >= 0.95) w = 0.75, block (clear margin over a
public student with a different key) w = 0.5; the self-ID top teacher gets w if the twin's key has it, the others w/2.

## Candidates

| File | What | Use |
| --- | --- | --- |
| `predictions_final.json` | Model only, **teacher-wide features** (each feature averaged over capabilities; capability from the public prior), as the ground-truth test implies ([GROUND_TRUTH.md](GROUND_TRUTH.md)). Held out: AUC 0.812, Brier 0.078, top 6/7 | **The reference-free method** (the award candidate at the time; the award entry became official entry 5) |
| `predictions_notwins.json` | Model only, per-capability features. Held out: AUC 0.818, Brier 0.077 (same within noise) | Superseded |
| `predictions.json` | Model + twin transfer | Benchmark artifact: copies public siblings' keys (see METHOD.md) |

Without twins the top teacher agrees with submission 2 in 90 of 144 private cells; with twins, 132.


`predictions.json` (with twins): 43 students, public answer keys, private from the above. Against
submission 2 (82.7): same top teacher in 132 of 144 private (student, capability) cells; mean |difference| 0.067.

Commands (server, `~/agents/john-2/repo`, args in `runs/reffree/args.txt`):

    uv run --locked --with scikit-learn python experiments/reffree/reffree.py $(cat runs/reffree/args.txt) \
        --mode free --twins --out ~/agents/john-2/runs/reffree
    cd experiments/reffree && uv run --locked python build_reffree.py --students ../../challenge/students.json \
        --result ~/agents/john-2/runs/reffree/result_free_ans-prior-selfid-trace.json \
        --model ~/agents/john-2/runs/reffree/model_free.json --public-from ~/agents/john-2/runs/best-combo/predictions.json \
        --selfid-self ~/agents/john-2/runs/selfid-all,~/agents/john-2/runs/selfid-apt \
        --selfid-neutral ~/agents/john-2/runs/selfid-neutral --out ~/agents/john-2/runs/reffree/predictions.json

Caveats: the training labels include the two public base checkpoints (1332fa, f1321c) as ordinary public students with
empty keys; they are never used as references. The public answer keys in the file are the published ones.
