# attrib-smoke (john-2): can a student's own answers show which teacher taught which capability? NO-GO

**Question.** Likelihood scores show which teachers a real student had but not which capability each was used for
([GROUND_TRUTH.md](../reffree/GROUND_TRUTH.md)). Following "Idiosyncrasies in Large Language Models" (Sun et al.
2025: classifiers identify which model wrote a text, and the quirks transfer through fine-tuning), we generated each
student's own answers per capability and asked a teacher-attribution classifier who they read like. Reference-free:
only the student and teacher samples.

**Students:** public 378bfb (reasoning beam, math beam, IF inkling+maverick, agentic inkling), d0f25b (reasoning muse,
math large, IF large+maverick, agentic large); base 1332fa as a control. **Teachers:** all 9. **Capabilities:** all 4.

**Method.** Per capability, 100 prompts split 60 train / 40 held out. Classifier: TF-IDF word 1-2 + char 3-5 grams,
logistic regression over the 9 teachers, trained on teacher answers to the train prompts; held-out accuracy on single
teacher answers 0.65 reasoning, 0.66 math, 0.39 IF, 0.62 agentic (chance 0.11). Students answered the 40 held-out
prompts per capability (greedy, 384 new tokens, own chat template; GPUs 2 and 3, ~2.5 min per model). Teacher mix =
mean classifier probability over a capability's 40 answers.

**Result.**

| Student | reasoning | math | IF | agentic | cell AUC |
| --- | --- | --- | --- | --- | --- |
| 378bfb (true: beam / beam / inkling+maverick / inkling) | maverick 0.67 | maverick 0.61 | *maverick* 0.20 | maverick 0.20 | 0.39 |
| d0f25b (true: muse / large / large+maverick / large) | maverick 0.61 | maverick 0.61 | *maverick* 0.21 | beam 0.24 | 0.51 |
| 1332fa base (none) | large3 0.35 | large3 0.24 | llama405 0.14 | ergo 0.17 | |

**Both students write like maverick in every capability**, though maverick taught them IF only: their math answers use
Llama's "## Step 1:" format. The base does not. So one teacher's format spreads across all of a student's outputs,
which is direct evidence for why no reference-free comparison localises capability in real students: the student's
style is dominated by one teacher everywhere. Teacher presence: maverick is right for both; the other teachers do not
show.

**Implication.** Reaching ~80 needs capability information (teacher-wide perfection caps at ~82, john-1). Neither
likelihoods nor output style carry it in these students. We did not find a reference-free route to 80 in the time
available.

Files (server): `~/agents/john-2/runs/attrib-smoke/` (generations `*.jsonl`, `attribution.json`, logs). Commands:

    CUDA_VISIBLE_DEVICES=2 uv run --locked --with scikit-learn python experiments/attrib/generate.py \
        --students challenge/students.json --texts texts_sys.jsonl --keys 378bfb1c,1332faaf --out runs/attrib-smoke
    uv run --locked --with scikit-learn python experiments/attrib/attribute.py --texts texts_sys.jsonl \
        --students challenge/students.json --gen runs/attrib-smoke --keys 378bfb1c,d0f25bd6,1332faaf
