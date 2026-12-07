# prior-nudge (john-2): reference-free award entry

Not submitted on its own. It became part B1 of official entry 5 ([docs/submissions.md](../../docs/submissions.md)).

**Method (every checkpoint in isolation, no reference model, no same-architecture peers, no twin copying):**

    P(T, c) = sigmoid( logit(prior(T, c)) + beta * z_T ),  beta = 0.5

- `prior(T, c)`: how often teacher T is used for capability c among the 9 public students (leave-one-out for public
  students). Capability comes only from here: no comparison localises capability in real students
  ([GROUND_TRUTH.md](../reffree/GROUND_TRUTH.md)).
- `z_T`: how much the student prefers teacher T's reasoning traces over the other teachers' traces on the same prompts
  (paired per-prompt rank, tokens 128-1024, mean over capabilities), standardised against T's usual preference in public
  students not trained on T. Computed from the student's own log-probs only.
- llama405 is 0 (removed by the organizers).

**Choices, made held out on public:** evidence source by teacher-presence AUC (traces 0.867; answers 0.71; isolated
self-ID 0.55; a cross-architecture reference, gpt-oss-20b / Llama-3.1-70B, hurt traces to 0.63, so none is used);
beta by held-out dry run.

**Held-out dry runs** (each public student predicted without its own key; 397bf0 and 5ea7dc held out together):

| beta | Public score | f1321c | fc7a68 | d3b383 | 1332fa | d0f25b | 378bfb | 5ea7dc | 397bf0 | fe289b |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (prior only) | 66.56 | 84.1 | 83.0 | 82.9 | 84.1 | 51.8 | 48.4 | 60.4 | 60.4 | 67.8 |
| **0.5** | **70.54** | 82.5 | 84.4 | 84.5 | 85.5 | 55.1 | 49.7 | 62.8 | 62.7 | 75.4 |
| 1 | 70.50 | 71.3 | 81.6 | 78.5 | 77.6 | 55.7 | 53.7 | 62.8 | 62.7 | 79.1 |
| 2 | 66.26 | | | | | | | | | |

beta 0.5 beats the prior on 8 of 9 students. For comparison, submission 1's base-subtracted model scored 70.85 on the
same measure and 69.84 private, so expect roughly 70 private.

**Files (server):** `~/agents/john-2/runs/prior-nudge/full_none_trace_b0.5.json` (= `predictions.json`, all 43;
public students carry their answer keys), `heldout_*.json`, `dryrun_b*.json`, `dryrun_all.sh`.

**Command** (`~/agents/john-2/repo/experiments/reffree`, args in `~/agents/john-2/runs/reffree/nudge_args.txt`):

    uv run --locked python prior_nudge.py $(cat ~/agents/john-2/runs/reffree/nudge_args.txt) --ref none --sources trace \
        --betas 0,0.5,1,2 --public-from ~/agents/john-2/runs/best-combo/predictions.json --out ~/agents/john-2/runs/prior-nudge
