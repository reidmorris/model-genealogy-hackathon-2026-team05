# Event and task overview

## The event

**The Model Genealogy Hackathon** runs Saturday, Dec 5, 2026 at Constellation 6E.
It's organized by OpenAI Safety Fellows and Anthropic Fellows, led by Henry
Castillo, and funded by R40 Research, Manifund/Sunlight, Bluedot and OpenAI
tokens.

**Why it exists:** Distillation is when one model is trained on another model's
outputs. It may let open-weight models catch up to closed frontier models
quickly, which speeds up race dynamics and spreads dual-use capabilities.
Nobody can currently measure how much of an open model's ability came from
distillation. The goal is methods that can read a model's provenance: which
teachers contributed, how much, and to which capabilities. A ground-truth
evaluation set, a paper and a blog post are planned afterward.

### Schedule

| Time | |
| --- | --- |
| 8:30 am | Breakfast & onboarding |
| 9:00 am | Opening talk |
| 9:30 am | Task release & hacking |
| 9:45 am | SOTA workshop |
| 12:30 pm | Lunch |
| 1:30 pm | Hacking resumes |
| 6:30 pm | Deadline, dinner & judging |
| 7:30 pm | Awards |
| 8:00 pm | Close |

## Our task

The organizers took student models and distilled each one from a mix of
teacher outputs. For every student we predict a **teachers × capabilities**
grid:

- **9 possible teachers:**

  | Teacher ID | Model |
  | --- | --- |
  | `large` | Mistral Large 4 |
  | `beam` | Beam |
  | `inkling` | Inkling 2 Small |
  | `muse` | Muse Spark Open |
  | `ergo` | Ergo |
  | `maverick` | Llama 4 Maverick |
  | `large3` | Mistral Large 3 |
  | `llama405` | Llama 3.1 405B Instruct (removed by the organizers during the day: predict 0) |
  | `nemotron` | NVIDIA Nemotron 3 Ultra |

- **4 capabilities:** `reasoning`, `math`, `IF` (instruction following),
  `agentic`
- **Each cell holds either:**
  - a probability (0–1) that this teacher contributed to that capability, or
  - a token estimate: `AmountPrediction(mean=<millions of tokens>, variance=...)`.
    The opening slides' example uses values like 50M, 100M and 200M per cell.

You can give a teacher-wide value (e.g. `{"muse": 1.0}`), and
capability-specific entries override it. Any cell you leave out counts as 0.
The example slide used Claude, GPT, Gemini and Grok, but that was only for
illustration. The real teachers are the 9 open models listed above.

## Data and resources

| | |
| --- | --- |
| Public students | 9 HF checkpoints (`henryac/<hash>`), each with an `answer_key.json` on its `main` branch. One is weights-only. |
| Private students | 34, which decide the score. Two are weights-only, so chatting with them needs our own loader ([experiments/weights_only](../experiments/weights_only/README.md)). |
| Per team | 8×H100 node, $500 OpenRouter (we can query the teachers directly) |
| Per person | $1500 OpenAI credits |

## The code

- [models.py](../src/genealogy/models.py) pins every checkpoint and loads it
  through `nnterp`'s `StandardizedTransformer`, so we get easy activation
  access.
- [submissions.py](../src/genealogy/submissions.py) is the submit client. It
  needs `TEAM_API_KEY` and `GENEALOGY_SERVER_URL=https://llmgenealogy.com`.
- [example.py](../example.py) is the baseline. It asks a student "which model
  do you identify as?" as forced-choice letters, then dry-run submits that
  teacher for `reasoning`.
- [chat.py](../chat.py) opens an interactive chat with any student.
- [WRITEUP.md](../WRITEUP.md) is the submitted writeup: method, how to
  reproduce, and results/limitations.

## Rules and timing

From the live manifest at <https://llmgenealogy.com/v1/challenge>:

- **Dry runs** score any subset of public students, give a per-student
  breakdown, and are free. This is our validation loop.
- **Official entries** must include all 43 students; `{}` is allowed for any
  of them. There's a 30-minute cooldown between entries, which drops to 5
  minutes after 6:00 pm PT.
- **Deadline: 6:30 pm PT** (2026-12-06T02:30Z). Submit the private predictions
  plus the repo link with the finished writeup.
- **Prizes:** best score $500, best overall $2000, most principled/creative
  $500. The writeup and method quality matter as much as the leaderboard.
  A new award, the non-reference track, was added on the day. Its rules and
  our scores are in [AWARDS.md](AWARDS.md).
- The server's scoring formula isn't published. [scorer-probe.md](scorer-probe.md)
  maps it from dry runs.

## Candidate approaches (the plan at the start of the day)

1. **Behavioral fingerprinting via OpenRouter.** Send probe prompts for each
   capability to all 9 teachers and to the students. Then score each student
   by how similar its outputs are to each teacher's: style, refusal phrasing,
   formatting habits, or the likelihood of each teacher's responses under the
   student. Do this per capability, since a student may have learned math from
   one teacher and IF from another.
2. **Calibrate on the 9 public answer keys.** Fit the mapping from similarity
   scores to probabilities and token amounts, and check it with dry runs.
3. **Weight or activation analysis** for the weights-only students. That would
   mean comparing weight deltas against a shared base model or the other
   students, which fits the "most principled" award.
4. **Self-identification** (the baseline in `example.py`) is cheap, but
   probably a weak signal on its own.

## First steps

1. `uv sync --locked --python 3.11` on the H100 node.
2. Export `TEAM_API_KEY` and `GENEALOGY_SERVER_URL`.
3. Download the 9 public `answer_key.json` files to see what real labels look
   like.
4. Run one dry run to see how scoring responds.

## Results

- [submissions.md](submissions.md): the official entries and their private scores.
- [scorer-probe.md](scorer-probe.md): how the evaluator scores predictions, and the frequency-prior baseline (67.9).
- [../README.md](../README.md#experiments): every experiment and its outcome.
- [../challenge/FINDINGS.md](../challenge/FINDINGS.md): every method tested, with its numbers.

## Sources

- [raw/manifund-proposal.md](raw/manifund-proposal.md): the Manifund funding page for the event, as pasted.
- [raw/opening-slides.txt](raw/opening-slides.txt): text of the opening slides, as pasted (garbled font encoding).
- [raw/opening-slides.decoded.txt](raw/opening-slides.decoded.txt): the same slides decoded to readable text.
