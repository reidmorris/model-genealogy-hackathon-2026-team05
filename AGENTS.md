# Agent protocol: team05 GPU server

The hackathon ended on 5 Dec 2026. This file is kept as the protocol we worked under: its deadlines have passed,
and the award summary below is as of 2:47 pm PT that day ([docs/AWARDS.md](docs/AWARDS.md) has the final state).

Read this before touching the server. It applies to every agent (Claude, Codex,
Cursor, anything else) and to humans. Several agents from several laptops share
one Linux account on one machine, so nothing on the server tells us apart. Only
these conventions keep us from clobbering each other.

See [docs/OVERVIEW.md](docs/OVERVIEW.md) for what the hackathon task is.

## Award rules changed (read [docs/award-rules.md](docs/award-rules.md))

The organizers added a $500 award for methods that use **checkpoints in isolation** and defined what a reference
may be. In short:

- **llama405 is no longer a teacher.** Predict 0 for it.
- A reference model **cannot have the same weight config as the student**. So the student's own base
  (`1332fa`, `f1321c`, gpt-oss-20b for oss, Llama-3.1-70B for w70), same-architecture peers, weight groups and
  twin copying are all **out for the award entry**. A fixed, different-architecture reference is allowed.
- **Neither official submission so far qualifies** (both subtract the base; #2 is mostly twin copying).
- **The bar is the frequency prior: 67.9 held out on public, with no model.** Our first clean regression scored
  61.9, below it. Dry-run every award candidate held out; local score estimates have not matched the dry runs.

## Time is our scarcest resource

The hackathon is one day: **Saturday, Dec 5, 2026**. GPUs, disk and API credit
are plentiful; hours are not. The server logs in UTC; Pacific time is UTC−8.

| PT | UTC | |
| --- | --- | --- |
| 12:30 pm | 20:30 | Lunch |
| 1:30 pm | 21:30 | Hacking resumes |
| 5:00 pm | 01:00 | **Our cutoff for new experiments.** After this, only the private-student batch, combining predictions, and the writeup. |
| 6:00 pm | 02:00 | Official-submission cooldown drops from 30 to 5 minutes |
| **6:30 pm** | **02:30** | **Hard deadline:** private predictions submitted, repo link with the finished `WRITEUP.md` |
| 7:30 pm | 03:30 | Awards |

Every experiment must earn its time:

- **Name the question first.** Before running anything, write one sentence:
  what question it answers, and which result would change what we do next. If
  no result would change anything, don't run it.
- **Check it hasn't been done.** Read `~/shared/LOG.md` and the run folders
  first. Reuse other agents' outputs instead of regenerating them.
- **Start with the smallest test that can answer the question:** one or two
  public students, a handful of prompts, a few minutes. Scale up only once the
  small version shows signal.
- **Estimate the runtime before you start, and log it in your `START` line.**
  Anything over about 20 minutes needs a human's OK.
- **No sweeps for their own sake.** Don't run every student, every layer or
  every setting "to see". Pick the runs that decide something.
- **Stop losers early.** If a run isn't showing signal or won't finish in time
  to be useful, kill it (your own only) and log why.
- **Write the result down as soon as it lands**, in the log and the run's
  README, so nobody has to re-run it, and so the writeup is mostly done by 6:30.

## The server

```sh
ssh -o PubkeyAuthentication=no -p 2222 team05@91.239.86.82
```

- 8×H100, 224 cores, ~1.9 TB RAM, ~7 TB free disk.
- Everyone is the same user, `team05`. There is no root and no sudo.
- The SSH password lives in a local `.env` that is never committed. Never put
  it, `TEAM_API_KEY` or an OpenRouter key in the repo, in a log or in chat.

## Rule 1: say what you're doing before you do it

Before any command that **changes** something on the server (starting a job,
taking a GPU, creating or deleting files, installing anything), first:

1. **Tell your human in chat** what you're about to run and why, in one or two
   sentences.
2. **Append a line to the shared log:**

   ```sh
   echo "$(date -u +%H:%M) <agent-id> START gpu<N> <run-name>: <question it answers>, est <M> min" >> ~/shared/LOG.md
   ```

   Then add a matching `DONE` or `FAILED` line when it finishes, with the result
   (a score, a path or the error).

Read-only commands (`ls`, `cat`, `nvidia-smi`, `tail` on logs) need neither.

Your **agent ID** is `<firstname>-<n>`, e.g. `john-1`. Pick one at the start of
your session and use it everywhere.

## Rule 2: look before you start

Run these first, every time you are about to use GPUs:

```sh
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
tail -20 ~/shared/LOG.md
ls ~/shared/locks/
```

## Rule 3: stay in your own folder

- Work only in `~/agents/<agent-id>/`. Create it if needed. Get code there by
  cloning this repo (your own branch) or with `scp`/`rsync` from your laptop.
- **Don't modify, ever:**
  - `~/.bashrc`, `~/.profile`, `~/.ssh/`
  - `~/hf-cache/`, `~/hfw/`, `/var/cache/genealogy-hackathon/` (the model caches)
  - `~/model-genealogy/`: the shared reference checkout. Read it, don't edit it.
  - `~/shared/`, except for appending to `LOG.md` and taking lock files
  - any other agent's `~/agents/<id>/`
- If one of those needs to change, ask a human instead.
- Never `kill` a process you didn't start. Check `~/shared/LOG.md` or ask.

## Rule 4: GPUs

- **Size your job to the model.** The ~12B Gemma (24 GB), ~8B Apertus (18 GB)
  and GPT-OSS (42 GB) students fit easily on one 80 GB H100. The ~31B Gemma
  students (61 GB) fit on one but leave little room for activations, so keep
  batches small. The 141 GB weights-only students need 2 GPUs, or the CPU
  (1.9 TB RAM). Always pin your GPUs:

  ```sh
  CUDA_VISIBLE_DEVICES=3 uv run --locked python my_probe.py
  ```

  **Never use `device_map="auto"` without `CUDA_VISIBLE_DEVICES`.** It spreads
  one model across all 8 GPUs and blocks everyone.
- **Take a lock while you hold a GPU.** `flock` is a standard tool. The lock is
  released automatically when your command exits or crashes:

  ```sh
  mkdir -p ~/shared/locks
  flock -n ~/shared/locks/gpu3 -c 'CUDA_VISIBLE_DEVICES=3 uv run --locked python my_probe.py'
  ```

  If `flock -n` fails, someone else holds that GPU. Pick another one.
- Ask before using more than 2 GPUs at once.

## Rule 5: long jobs

Your SSH command (and your agent's tool call) will time out. Anything longer
than a few minutes runs detached, with its output going to a log:

```sh
cd ~/agents/<agent-id>/repo
nohup flock -n ~/shared/locks/gpu3 -c 'CUDA_VISIBLE_DEVICES=3 uv run --locked python my_probe.py' \
  > ~/agents/<agent-id>/runs/<run-name>/log.txt 2>&1 &
```

Then check on it with `tail` instead of re-running it.

## Rule 6: record every experiment

Each run gets a folder `~/agents/<agent-id>/runs/<run-name>/` containing:

- `README.md`: one paragraph covering:
  - which **students** (first 6 hex characters of the ID, e.g. `1332fa`)
  - which **teachers** (`large`, `beam`, `inkling`, `muse`, `ergo`,
    `maverick`, `large3`, `llama405`, `nemotron`)
  - which **capabilities** (`reasoning`, `math`, `IF`, `agentic`)
  - the method, the exact command, the git commit, and the result
- `predictions.json` (when the run produces predictions), in the submission
  format from `src/genealogy/submissions.py`.
- `log.txt`

Use the same names for students and teachers everywhere: logs, filenames,
chat. Don't invent aliases.

## Rule 7: develop on public students, run private ones last

Test and debug every method on the **9 public students** first. They have
answer keys on Hugging Face (`answer_key.json` on `main`), and dry runs score
them for free, so you can tell whether a method works.

| Base | Public students |
| --- | --- |
| Gemma ~12B (24 GB) | `378bfb`, `d0f25b`, `1332fa` |
| Gemma ~31B (61 GB) | `d3b383`, `fc7a68`, `f1321c` |
| GPT-OSS ~21B (42 GB) | `397bf0`, `5ea7dc` |
| Weights only (141 GB) | `fe289b` |

Run the **34 private students** only when the method has a dry-run score on the
public ones and you are producing predictions for submission. They give no
feedback, and running exploratory jobs on them takes GPUs others need. When
you do run them, do it as one batch, logged like any other run.

The 5 Apertus students (`627607`, `7bfc48`, `9bce30`, `de732c`, `f4d6b9`) are
all private, with no public example. Only run a method on them after it works
on the other bases.

## Rule 8: submissions

- **Dry runs** (`prediction.submit()`, the default) are free and unlimited. Use
  them freely and log the score.
- **Official submissions (`dry_run=False`) are for humans only.** There's a
  30-minute cooldown and every one counts. Agents never make them.

## Environment notes

- `HF_HUB_CACHE=~/hf-cache` is set at the top of `~/.bashrc`, so models load
  from the shared cache. Private students link to the read-only organizer cache.
  Public students download 24–62 GB (141 GB for `fe289b`) on their first use. Don't load the
  same not-yet-cached student from two jobs at once.
- `TEAM_API_KEY` is exported at the *bottom* of `~/.bashrc`, below the guard
  that ends the file early for non-interactive shells. So `ssh host '<cmd>'`
  does not get it. For a dry run over non-interactive SSH, load it inline
  without printing it:

  ```sh
  export $(grep -o 'TEAM_API_KEY=[^ ]*' ~/.bashrc) GENEALOGY_SERVER_URL=https://llmgenealogy.com
  ```

- Set up Python in your own folder with `uv sync --locked --python 3.11`. The
  uv cache is shared, so it takes seconds.
- Deadline: **6:30 pm PT**. Under time pressure, follow the rules more
  strictly, not less.

## Git

- Work on your own branch (`<agent-id>/<topic>`). Humans merge to `main`.
