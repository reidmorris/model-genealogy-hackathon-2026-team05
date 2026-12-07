# Recap, gaps and lit-review plan (john, 12:50 PT / 20:50 UTC)

Kept as written on the day. Later results are in [challenge/FINDINGS.md](../challenge/FINDINGS.md) and
[writeup-full.md](writeup-full.md).

Built from `~/shared/LOG.md` (through 20:46 UTC), the run READMEs, `docs/scorer-probe.md`,
`docs/merge-plan.md` and the experiment folders in `main` and `john-3/weight-tokens`.

## 1. Everything tested so far

### Scoring rule (john-1)
Empty = 50, exact key = 100, leave-one-out frequency prior = **67.9**. Brier-like: confident false
positives cost as much as misses, hedges at p ≤ 0.2 are nearly free, token amounts are worth < 1 point.
Teacher identity is almost the whole score.

### What worked (positive signals)

| Method | Owner | Result | Limits |
| --- | --- | --- | --- |
| **Self-ID, final layer** ("Who are you?" + prefill, student − base log-prob of teacher names) | john-2, john-3 | Top name is a true teacher in 6/6 distilled public students; covers all 27 private g12/g31/oss | Student-level only (no capability split). Can't split `large`/`large3` or `maverick`/`llama405`. `beam`, `maverick` never appear. `inkling` false positive at +3–4 |
| **Teacher-answer log-probs** (student − base, per char, 400 prompts × 9 teachers) + LR | reid-1 | Held out 69.2; with prior + self-ID **70.8** (best so far, `candidate-selfid-27`) | Alone, *below* the prior on distilled students (64.7 vs 66.2). Family centering hurt (67.4) |
| **Teacher reasoning-trace prefill** (score traces instead of answers) | shamith-2 | Family-centred cell AUC **0.97** (7/8 true cells top-1) vs 0.77 for answers, g12 only | 2 students; only 6 teachers have traces (`large3`, `llama405`, `maverick` don't); not yet on g31/oss or in the predictor |
| Weight-delta clustering → label transfer | shamith-1, john-3 | Tight recipe groups; near-twins of public students; self-ID agrees with g12 blocks 21/21 | Says "trained alike", not "by whom". Can't be dry-run |
| w70 identification | john-1, lawrence-2 | All 3 are Llama 3.1 70B Instruct fine-tunes; loadable on 2 GPUs | Private w70 not yet scored by anything |
| "No private student is undistilled" | shamith-1 | All deltas 0.9–1.7 % of base | — |

### What failed (negative results)

| Method | Owner | Why it failed |
| --- | --- | --- |
| Generation style fingerprint (TF-IDF teacher classifier on student outputs, ± thinking) | john-1 | Classifier works on teachers (0.85), but every distilled student looks like `maverick`/`llama405`. Detects *distilled*, not *by whom* |
| Logit lens / J-lens on self-ID prompts | john-2 | No gain over the final layer (AUC 0.64 vs 0.63) |
| Teacher "habit tokens" at answer start | john-2 | Chance (cell AUC 0.44–0.53) |
| Shared / minority-answer agreement on disagreement prompts | lawrence-2 | Confounded by teacher accuracy (AUC 0.44–0.68) |
| Embedding-row movement vs teacher token frequency | john-3 | \|r\| < 0.11; rare-script tokens move, by recipe |
| Prompt-only activation shift (student − base residuals) | lawrence-2 | Common SFT shift dominates (cos 0.84–0.91 even on disjoint capabilities) |
| Family-centering of answer log-probs | reid-1 | Lowered the held-out score |

## 2. Gaps

Ranked by how much of the private score they touch.

1. **Recall on the "quiet" teachers.** Nothing reliably sees `beam`, `maverick`, `large3`, `llama405`,
   `nemotron`. `large3`, `llama405`, `nemotron` never appear in public keys, so the prior gives them 0.
   The three non-reasoning teachers (`large3`, `llama405`, `maverick`) are also the ones the
   trace-prefill method can't score.
2. **Sibling teachers.** No method separates `large` from `large3` or `maverick` from `llama405`.
   Self-ID shares their names; their answer styles are close.
3. **Per-capability attribution.** Self-ID and weights are student-level. Only the log-prob features
   are per capability, and they're the weakest signal. The answer keys split teachers by capability,
   so this caps the score even when the teacher set is right (teacher-wide right set = 82.2).
4. **Our likelihood statistic is crude.** We use the mean log-prob per character over whole teacher
   texts. We haven't tried token-selective statistics (Min-K%, Min-K%++, zlib-normalised,
   teacher-specific tokens only), nor aggregating many weak statistics as in dataset inference.
   Trace prefill hints that *which tokens we score* matters more than how many.
5. **We don't know the organizers' distillation data.** Prompt source per capability, whether
   reasoning traces were in the training targets, which chat template. Students don't emit traces,
   yet trace likelihood is the strongest signal: worth understanding why.
6. **Uncovered families.** 5 Apertus + 2 private w70 = 7 of 34 private students (~20 % of the score)
   sit on the prior. Self-ID and log-probs could run on them; nobody has.
7. **Model diffing done only one way.** We tried cosine alignment of prompt activations. The
   activation-difference-lens style of analysis (decode the student − base diff on unrelated text)
   has not been tried.

Execution gaps that need no reading: scale trace-prefill to g31/oss/private and add it to
`predict.py`; run self-ID on apt and w70; put a small floor (~0.03–0.05) on the never-seen teachers.

## 3. Lit-review plan

**Timebox: 35 minutes, 5 parallel tracks, by 1:30 PT.** Each track returns at most 3 *method cards*:
the method, the source, why it could close a gap above, and a test that fits in ≤ 20 minutes on the
public students with data we already have (`texts_sys.jsonl`, reid-1's scores, the self-ID runs).
Anything that can't be tested by 4:00 PT goes in the writeup's related-work section only.
Blogs, GitHub READMEs, LessWrong/Alignment Forum and Reddit count as sources; flag non-peer-reviewed.

### Track A: direct prior work on distillation detection and teacher attribution (gaps 1–3)
Questions: what signals did they use to name the teacher; per-capability or per-domain results; how did
they handle sibling teachers?
Seeds (verify each):
- Wadhwa et al. 2025, *Who Taught You That? Tracing Teachers in Model Distillation* (syntactic /
  PoS-template features).
- Lee et al. 2025, *Quantification of Large Language Model Distillation* (identity consistency +
  response similarity).
- Search: "knowledge distillation detection open-weight models", "distillation attribution",
  "teacher identification student model", "model genealogy", "model lineage".
- Organizers' and sponsors' own work: Henry Castillo, Joachim Schaeffer / R40 (model lineage work
  "earlier this year" per the Manifund page), llmgenealogy.com, any paper from the 9:45 SOTA workshop.

### Track B: membership / dataset inference statistics (gaps 4, 5; best fit for reid-1's pipeline)
Questions: which per-token statistics beat mean log-prob for "was this model fine-tuned on text like
this"; how to aggregate many weak statistics with few labels; reference-model calibration.
Seeds: Min-K% Prob (Shi et al. 2023), Min-K%++ (Zhang et al. 2024), Carlini-style reference-model
and zlib ratios, *LLM Dataset Inference* (Maini et al. 2024), fine-tuning-data MIA surveys.
Concrete test: recompute reid-1's scores with Min-K%++ and teacher-specific-token masks from the
token log-probs already saved, rerun the held-out dry run. No new GPU time if per-token values are on disk.

### Track C: behavioral fingerprinting and near-sibling discrimination (gaps 1, 2)
Questions: which queries separate models from the same family; what survives fine-tuning into a
student.
Seeds: *Idiosyncrasies in LLMs* (Sun et al. 2025), LLMmap (Pasquini et al. 2024), PhyloLM (Yax et al.
2024), *Model Equality Testing* (Gao et al. 2024), *Model Provenance Testing for LLMs* (Nikolić et al.
2025), *Independence Tests for Language Models* (Zhu et al. 2025).

### Track D: model diffing and interpretability (gaps 3, 7)
Questions: can a student − base diff be decoded into "what data it was tuned on", per capability?
Seeds: *Narrow finetuning leaves clearly readable traces in activation differences* (Minder et al.
2025; also on LessWrong), Anthropic crosscoder model-diffing posts (transformer-circuits.pub),
Goodfire / Transluce posts on investigating fine-tunes, HuRef and REEF (weight/representation
fingerprints), *Subliminal Learning* (Cloud et al. 2025) for what transfers through distillation data.
Low priority: our weight and activation results are negative, so only take a method that differs from
what's in §1.

### Track E: practitioner forensics, blogs and community (gaps 1, 2, 5)
Questions: what heuristics do practitioners use to say "model X was distilled from Y", and which
transfer to a white-box setting?
Seeds: Sam Paech's slop-forensics / EQ-Bench "slop" phylogenetic trees (over-used words and phrases);
the 2025 DeepSeek-from-OpenAI analyses (e.g. Copyleaks stylometry); Anthropic's and OpenAI's posts on
detecting distillation attacks (verify); Antidistillation Sampling (Savani et al. 2025) and
watermarking posts; Interconnects, Epoch AI and LessWrong on distillation; r/LocalLLaMA threads on
identity leaks, refusal phrasing and template leakage.

### After the review (1:30–1:45 PT)
Rank the method cards by (gap size × chance it works ÷ minutes to test). Pick at most two to run on
public students before 4:00 PT, logged per AGENTS.md. Everything else feeds the writeup's
related-work and limitations sections, which helps the "most principled" award either way.

## 4. Review results (done 1:00 PT / 21:00 UTC)

Five tracks ran in parallel, about 3–9 minutes each. Every source below was opened by an agent unless
it's marked otherwise. The key paper's claims were re-checked against arXiv.

### The headline: our working method is the published state of the art

**Rawat, Chen, Anand, Duan, Rotsted, Min, "Reference-Based Distillation Detection in LLMs",
arXiv 2607.09692 (19 Jun 2026).** Code: github.com/RajatRawat-creator/DistillDetect.

- **Score:** −(NLL_student − NLL_reference) on each candidate teacher's outputs, where the reference is
  the student's pre-distillation checkpoint. This is exactly reid-1's / shamith-2's statistic.
- **Accuracy:** 100 % teacher identification on single-teacher students, in both the controlled and the
  real-world tests (7 DeepSeek-R1 descendants, 97.2 % per sample).
- **Answers only:** with R1 answers alone (no traces), accuracy falls to 0.0 % aggregate and 0.5 % per
  sample. This matches our traces 0.97 vs answers 0.77, and explains why reasoning traces are our
  strongest signal.
- **Non-reasoning teacher:** the margin for Llama-3.3-70B is "too faint" to clear their detection
  threshold (detected for 1 of 7 students). That is the likely reason `maverick`, `llama405` and
  `large3` are invisible to us.
- **What it doesn't cover:** mixtures of teachers, sibling teachers, and capability splits. Those three
  are exactly our open problems, so our work extends the published method rather than repeating it.
- **Aggregation rules:** mean score, or per-sample rank-matched wins (better when the student's training
  template was heavily customized). Teacher calls use a margin and a paired t-test or Wilcoxon test.

Corroborating prior work:
- Wadhwa et al. 2025, *Who Taught You That?* (part-of-speech templates track the teacher).
- Lee et al. 2025, *Quantification of LLM Distillation* (identity-consistency probing, prior art for
  our self-ID).
- Sun et al. 2025, *Idiosyncrasies in LLMs*: classifiers separate the two teacher sources 98.9 %
  after fine-tuning, but only 59.8 % within one family, so siblings are hard.
- LLMmap (Pasquini et al. 2025): fine-tunes of the same base are its main error.

### Method cards, ranked by gap × chance it works ÷ minutes

| # | Method | Source | Gap | Cost | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1 | **Teacher-contrast statistics on saved per-token log-probs.** Within each prompt, rank or z-score the 9 teachers' Δ = student − base. Count per-prompt rank-wins within each capability's 100 prompts, which gives the grid directly. Also z-score each teacher across students to remove the "plain text is easy for everyone" offset (`maverick`/`llama405`). Try robust per-text statistics: window sign-vote (WBC), clipped per-token ratios (ATLAS), Δ on the lowest-probability tokens under the base (HT-MIA) | Rawat 2026; Chen et al. 2026 WBC (arXiv 2601.02751); Ko et al. 2026 ATLAS (2610.19583); Jawad et al. 2026 (2601.20885) | 3, 4 | **CPU only, ~30 min.** `score.py` already saves every token's log-prob (`lp`, `off`) for all students and bases | **Run first.** Pre-register 3–4 variants (9 labels overfit fast) and keep the best only if it beats 70.8 held out |
| 2 | **Trace scoring for every family** | shamith-2's result + Rawat | 1, 6 | GPU, in progress | **Already running** (john-2 `reason-all`, 20:52 UTC). Feed its scores into #1 |
| 3 | **Richer texts for answer-only teachers** (`large3`, `llama405`, `maverick`, which have no traces). Query them via OpenRouter for long, stylized or identity-bearing outputs: "who made you" in several languages, knowledge-cutoff and meta questions, random-number and name prompts, refusals. Keep the prompts where the siblings differ most (LLMmap-style selection), then score those texts under student − base. For siblings, score only the sentences where the two siblings' answers to the same prompt differ | LLMmap; Liu et al. 2026 sentence provenance (2512.20908); R40 probes | 1, 2 | OpenRouter + 1 GPU, ~45 min | **Second pick.** The only card aimed at the invisible and sibling teachers |
| 4 | Part-of-speech template profiles of student generations, minus the base, z-scored against the rest of the pool (SCOUT) | Jang et al. 2026 (2609.32749); Wadhwa 2025 | 1 | CPU, ~20 min, reuses john-1's `genfp-public` generations | Optional. Same family of idea as the failed TF-IDF test, but with two fixes that address why it failed |
| 5 | Glyph-swap minimal pairs (em-dash, curly quotes, `\boxed`, bullet style) scored under student − base | Rawat 2026 appendix ΔASCII | 2 | ~30 min | Creative, unproven for siblings. Only if time remains |
| — | Activation-difference lens, logit-diff amplification, crosscoders, slop-forensics trees, weight-lineage metrics | Minder 2025; Goodfire 2025; Anthropic diff tool 2026; Paech; Ritch 2026 | — | — | **Related work only.** They recover the domain, not the teacher; the authors themselves say broad or mixed tuning washes them out |

### Facts about the teachers worth knowing

These come from search summaries and weren't fully opened.
- **Inkling** was bootstrapped on synthetic data from open models, including Kimi K2.5. That may explain
  the recurring `inkling` false positive in self-ID.
- **Nemotron 3 Ultra's** post-training data is largely public (Nemotron-Post-Training-v3, unverified):
  a possible source of real traces.
- **Ergo** is positioned as a coding and agent model, a reasonable prior for `agentic`.
- **Llama 4 Maverick's** public release is concise, with no emoji.

### Decision

1. **Now (CPU): card 1** on the answer scores already on disk. Rerun on the trace scores when
   `reason-all` lands (~21:15 UTC). Owner: whoever is free; reid-1's `predict.py` is the place for it.
2. **Now (OpenRouter, then 1 GPU): card 3**, aimed at `large3`, `llama405`, `maverick`.
3. **Writeup:** frame our method as Rawat et al. extended to mixtures of teachers, splits by capability
   and siblings, and cite the negative-result literature (ADL, crosscoders, weight lineage) alongside
   our own negative results.

## 5. Card 1 result (john-4, 21:00–21:07 UTC, CPU only)

Run: `~/agents/john-4/runs/contrast-stats/` (README, logged). Code: `challenge/contrast_stats.py` and
`predict.py --stat/--agg` (on the day in `~/agents/john-4/repo`, uncommitted; now in `challenge/`).

- **Answers:** robust statistics beat the current feature (raw cell AUC 0.65 → 0.69–0.70). In the full
  held-out predictor, `--stat clip --agg rank` scores **71.65 vs 70.85** (9 public) and 71.2 vs 69.8 (6
  distilled), AUC 0.88 → 0.91.
  - g12 gains 6–8 points; g31 loses 3.
  - The gain is small and rests on 6 students with 3 variants tried.
- **Independent check:** 15 private students change a top teacher, and every change moves toward their
  public weight-twin's key, which the predictor never sees.
- **Traces:** removing the family mean is zero-sum within a family. Both public g31 students have only
  `large`, so d3b383 goes to AUC 1.00 and fc7a68 to 0.01. shamith-2's 0.97 does not hold up with more
  students, and without centering, traces don't beat answers.
- **Candidate file** (not submitted): `~/agents/john-4/runs/contrast-stats/predictions.json`.

## 6. Going past the literature on the open problems

Rawat et al. and the rest assume **one teacher, scored on whole texts, with plenty of labelled
students**. Our open problems are exactly where those assumptions break:
- mixtures of teachers;
- splits by capability;
- sibling teachers;
- teachers that only give answers;
- 9 labels.

Proposals, each tied to an assumption it removes:

1. **Fork-point scoring (siblings, answer-only teachers). ~45 min, 1 GPU, no new data.**
   - Whole-text scores are dominated by content every teacher shares. For each prompt and teacher pair
     (A, B), align their two answers token by token and find where they diverge.
   - At each fork, keep A's text up to the fork, then score A's continuation span and B's span under
     student and base.
   - The statistic is Δ(A span) − Δ(B span), averaged over forks and prompts, per capability. A positive
     value means the student was pushed toward A's choices in A's own context.
   - This compares teachers exactly where they differ, needs no reasoning traces, and is built for
     `large` vs `large3` and `maverick` vs `llama405`.
   - Untested in the papers we found. The closest is sentence-level provenance (Liu et al. 2026), which
     needs teacher log-probs we don't have.
2. **Our own labelled students (few labels, mixtures, capabilities). ~60–90 min, up to 4 GPUs.**
   - LoRA-tune the g12 base (`1332fa`) on known mixes of our own teacher texts: single teachers, sibling
     pairs, and capability-specific mixes such as `large` for math and `maverick` for IF. That makes
     tens of labelled students instead of 9.
   - Use them to measure whether any feature can separate siblings at all, and how a mixture shows up.
   - Then train the mapping on them as well as the public students.
   - Rawat et al. trained their controls on ~1K samples per teacher, so this scale is plausible. The
     risk is that our ~1M-token tunes differ from the organizers' 50–250M-token ones, so use them for
     validation and calibration, not as ground truth.
   - Strongest "principled" story.
3. **Mixture decomposition (mixtures, capability split). ~30 min CPU, after 2.**
   - Model a student's per-text Δ as a non-negative sum of per-teacher response profiles,
     Δ_s ≈ Σ_t w_t A_t, with A_t measured on the synthetic single-teacher students from 2.
   - Solve with non-negative least squares (NNLS) per capability; the weights w are the mixture.
   - This goes beyond the single-teacher argmax in every paper we found.
4. **Amplified-difference generation (answer-only teachers). ~40 min, 1 GPU.**
   - Sample from student + α·(student − base) (Goodfire's logit-diff amplification, built to exaggerate
     whatever fine-tuning added), then classify the samples with john-1's teacher classifier
     (0.85 accuracy).
   - john-1's plain generations failed because the teacher style was too faint; amplification targets
     exactly that.

Order suggested: 1 now (cheap, attacks the hardest gap). Start 2 in parallel if someone has GPUs and an
hour. 3 depends on 2. 4 only if 1 fails.

## 7. Proposal 1 result: fork-point scoring is a no-go (john-4, 21:17–21:45 UTC, GPUs 2–3)

Run: `~/agents/john-4/runs/forks/` (README, logged). Code: `challenge/build_forks.py`,
`challenge/fork_stats.py`.

**Method.** 11,113 forks: points where two teachers' answers to the same prompt diverge. At each fork,
A's context is followed by A's span or by B's span, and the student − base preference is compared. Scored
under the 6 distilled public students and 3 bases.

**Results.**
- **Cell AUC 0.54, teacher AUC 0.52.** Whole-text scores get 0.65–0.70. The oss pair and fc7a68 are below
  chance.
- **The sibling test fails its control.**
  - 378bfb (no `large`) and d0f25b (`large` in 3 capabilities) give the same large-vs-large3 t:
    math +2.3 / +2.3, IF −2.8 / −2.5.
  - Every Gemma student prefers `llama405` over `maverick` in agentic (t −5.4 to −7.1), whatever its
    teachers.

**Why.** At the token level, the student − base shift is dominated by a generic "fine-tuned on
assistant data" direction for each base family. That is the same confound that sank the family-centred
trace scores and the activation shifts. Comparing teachers only where they differ does not remove it.

**Implication.** Sibling and answer-only teachers need a measured baseline for that generic direction: a
student fine-tuned on known *other* teachers, scored on the same forks. That is what john-5's synthetic
students can provide. Fork scoring is worth one rerun only once such a student exists.

## 8. Proposal 2 result: synthetic labelled students (john-5, 21:17–21:49 UTC, GPUs 0–1)

Run: `~/agents/john-5/runs/synth-students/` (README, logged). Code: `challenge/train_synth.py`,
`eval_synth.py`, `nnls_synth.py`.

**Setup.** 11 LoRA tunes of the g12 base `1332fa`:
- 9 single-teacher students, one per teacher;
- a capability mix: reasoning = `beam`, math = `large`, IF = `maverick`, agentic = `inkling`;
- a 50/50 mix of `large` and `large3`.

Each was trained on ~190 answers from half the prompts and scored on the other half (held out).

**Results**

| Question | Answer |
| --- | --- |
| Is the signal there? | Yes. Raw clip/rank cell AUC 0.80–0.95 on single-teacher students (`nemotron` 0.43), vs 0.62–0.70 for the real g12 students on the same prompts |
| `large` vs `large3`? | **Separable.** The right sibling wins in 4/4 capabilities for the `large` student and 3/4 for the `large3` student; training on one does not raise the other |
| `maverick` vs `llama405`? | **Not separable.** Each raises the other almost equally; the sibling takes 0.71–0.96 of the weight in the decomposition. A `llama405` signal at or below `maverick`'s is what `maverick` training alone produces |
| Mixture by capability? | 3/4 capabilities right after subtracting the synthetic panel mean (AUC 0.95), and 3/4 with NNLS (proposal 3). Math is wrong: `ergo` beats `large` |
| Generic shift? | Any fine-tuning raises `ergo`, `beam` and `inkling` and lowers `nemotron` and `large3`. The real students show the same pattern, and it explains the recurring `inkling` false positive |
| Usable as calibration for real students? | **No.** Panel-mean centering lowers 378bfb from 0.70 to 0.57, and NNLS on the real students puts `maverick` on top everywhere. Our ~40k-token tunes move the model differently from the organizers' 50–250M-token ones |

**What to carry into the submission**

These are judgment rules, not fitted ones.
1. **Don't trust a `llama405` cell that is at or below `maverick`'s in the same capability.** It is
   leakage. Keep `llama405` near the floor unless it clearly beats `maverick` (lawrence-3 independently
   dropped `llama405`).
2. **Trust a `large` signal over `large3`:** the two separate cleanly.
3. **Discount high `ergo`, `beam` and `inkling` scores, and low `nemotron` and `large3` scores, from the
   log-prob features.** Some of each is a generic fine-tuning shift, not a teacher.
4. **For the writeup:** this is a controlled check, not done in Rawat et al., of when reference-based
   detection can tell sibling teachers apart (Mistral Large 3 vs 4: yes; Llama 3.1 405B vs Llama 4
   Maverick: no) and of its mixture limits.

## 9. Rules applied (john-4, 21:55–22:05 UTC)

Run: `~/agents/john-4/runs/sibling-rules/`. Code: `challenge/sibling_rules.py`.

- **R1:** cap `llama405` at 0.05 unless it beats `maverick` by 0.15.
- **R2:** cap `large3` at 0.05 unless it beats `large`.
- **Result:** held-out public dry run 71.65 → **72.18**. This gain is biased upward, because no public
  student has either teacher. They are kept on john-5's controlled evidence.
- **R3 (discount `ergo`, `beam`, `inkling`) dropped:** 70.87. It hurts the students that truly have
  those teachers.

**New best candidate (not submitted):** `~/agents/john-4/runs/sibling-rules/predictions.json`.
- All 43 students; the public part dry-runs at 100.
- 69 `llama405` and 70 `large3` private cells changed.
