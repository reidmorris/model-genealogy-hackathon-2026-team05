# team05: Model Genealogy Hackathon, 5 Dec 2026

For each of 43 student checkpoints we predict which teacher models it was distilled from, per capability
(`reasoning`, `math`, `IF`, `agentic`). [docs/OVERVIEW.md](docs/OVERVIEW.md) describes the task.

- [WRITEUP.md](WRITEUP.md): the writeup as submitted, a short version for official submission 5.
- [docs/writeup-full.md](docs/writeup-full.md): the long version. It covers both tracks, each component, what
  failed, and how the training, reference and evaluation data overlap.
- [docs/submissions.md](docs/submissions.md): the five recorded official entries. The best private score is
  **82.73** (entry 2). The non-reference award entry scored **74.55** (entry 5). A later submission, reported at
  74.03, has no recorded id or file.

## Setup and checks

```sh
uv sync --locked --python 3.11
uv run --locked ruff check . && uv run --locked ruff format --check .
uv run --locked ty check --error-on-warning
uv run --locked python -m unittest discover -s tests
```

The experiments ran on the team GPU server, and each README gives its commands. Scores, full prediction files and
the raw OpenRouter cache are not in git.

## Where things are

| Path | Contents |
| --- | --- |
| `challenge/` | The shared pipeline: probe prompts, teacher texts, scoring (`score.py`), prediction (`predict.py`) and the candidate builders. The [README](challenge/README.md) has the commands. [FINDINGS.md](challenge/FINDINGS.md) lists every method tested and its result. [ATTRIBUTION.md](challenge/ATTRIBUTION.md) compares teacher and capability attribution. |
| `experiments/` | One folder per experiment, listed below. A `verbatim/` subfolder holds byte-identical copies of the scripts that ran on the server. They are kept for audit and excluded from lint. |
| `docs/` | The task overview, the submissions log, the award rules ([AWARDS.md](docs/AWARDS.md), [award-rules.md](docs/award-rules.md)), the [scorer probe](docs/scorer-probe.md), the day's plans ([merge-plan.md](docs/merge-plan.md), [lit-review-plan.md](docs/lit-review-plan.md)) and the organizers' material in `raw/`. |
| `src/genealogy/`, `chat.py`, `example.py` | The organizers' starter kit: pinned checkpoints, the submission client, a chat script and the baseline. |
| `tools/` | A read-only dashboard of the team GPU server. |
| `tests/` | Unit tests for the experiment code. |
| `AGENTS.md` | The protocol every agent followed on the shared server. |

### Experiments

| Folder | Owner | What it is | Outcome |
| --- | --- | --- | --- |
| [best_combo](experiments/best_combo/README.md) | john-2 | The build of official entry 2 | **82.73 private**, the team's best. It uses references the award excludes. |
| [best_overall](experiments/best_overall/README.md) | reid-1 | Entry 2's model card, and later candidates built on it | The candidates' private scores are unknown. |
| [award_ensemble_c2](experiments/award_ensemble_c2/README.md) | lawrence-11, reid-1 and others | Official entry 5, the non-reference award entry, and later candidates | **74.55 private**, 76.47 held out |
| [award_isolated_v3](experiments/award_isolated_v3/README.md) | reid-1 | Part A of entry 5: each checkpoint predicted from itself alone | No recorded submission of its own |
| [prior_nudge](experiments/prior_nudge/README.md) | john-2 | Part B1 of entry 5: the frequency prior, nudged by trace evidence | 70.54 held out, against 66.56 for the prior alone under the same holdout |
| [award_cell_nudge](experiments/award_cell_nudge/README.md) | john-2 | A per-cell nudge on top of entry 5 | 78.57 held out. No recorded submission of its own. |
| [prompt_swap](experiments/prompt_swap/README.md) | reid-8 | The prompt-swap and trace evidence that the later candidates use | |
| [reffree](experiments/reffree/README.md) | john-2 | The first reference-free regression, and ground-truth tests of each comparison | 61.9 held out, below the prior |
| [transfer](experiments/transfer/README.md) | john-2 | The award method with nothing learned from the benchmark's labels | 69.39 on the public dry run for the best of 11 variants, which were chosen on those dry runs. The frequency prior scores 68.5. Not submitted. |
| [matched_trace](experiments/matched_trace/README.md) | reid-6 | Beam against Mistral Large 4 as the math teacher, read at the first token where their traces differ | Right for 6 of 6 scored public students, whose labels were also used to develop it. Not submitted. |
| [lens_selfid](experiments/lens_selfid/README.md) | john-2 | Self-identification, logit and Jacobian lenses, and reasoning traces | Self-ID and traces became features. The Jacobian lens added nothing. |
| [attrib](experiments/attrib/README.md) | john-2 | A teacher classifier applied to the students' own answers | No-go |
| [genfp](experiments/genfp/README.md) | john-1 | The style of generated text, against the base model | Negative: it shows whether a student was distilled, not by whom. |
| [weight_tokens](experiments/weight_tokens/README.md) | john-3 | Weight-space analysis | Negative |
| [weights_only](experiments/weights_only/README.md) | john-1 | Loading the three weights-only students | They are Llama 3.1 70B Instruct fine-tunes. |
| [scorer_probe](docs/scorer-probe.md) | john-1 | Dry runs that map the scoring rule | The frequency-prior baseline scores 67.9 (68.5 when re-run). |
