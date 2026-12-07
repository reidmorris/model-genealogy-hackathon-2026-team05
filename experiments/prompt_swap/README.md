# Rebuild the prompt-swap evidence

This replay uses the target checkpoint's own likelihoods. The swap score asks how much more likely the same 96-character candidate answer is after its original question than after a source-matched wrong question. It covers eight teachers on 48 questions. The trace score compares the body of the candidates' reasoning traces on the same prompt, beginning at character 64. Maverick and Large3 have no trace evidence. For each weights-only target, a cell receives the weakest effect shared by four decoder views, or zero when they disagree.

The team server already holds the frozen panel and per-target likelihood archives. Run from the repository root. Set `RUN` to a writable output directory. The best-overall and award candidates both reuse the prepared evidence. Running a single target is also supported, for example by adding `--target 378bfb1c`. The replay checks the three text-bank hashes and the target identity in each evidence file.

```sh
mkdir -p "$RUN"
python experiments/prompt_swap/measure.py \
  --students "$STUDENTS" \
  --swap-run ~/agents/reid-8/runs/domain-prompt-swap \
  --trace-bank ~/agents/john-2/runs/reason-all/code/texts_reason.jsonl \
  --trace-scores ~/agents/john-2/runs/reason-all/scores \
  --raw-public ~/agents/reid-8/runs/raw-traces-public \
  --raw-private ~/agents/reid-8/runs/raw-traces-private \
  --out "$RUN/evidence"
```

`STUDENTS` is the existing pinned `challenge/students.json` containing each target's repository, split, family and weights-only flag. The measurement reads each target in isolation and stores two four-domain, eight-teacher evidence grids. The branch-specific final steps preserve the teacher totals in the source forecast. They omit the withdrawn teacher when converting legacy inputs to the current eight-teacher roster. The public token-amount cells in the submission-format inputs are preserved.
