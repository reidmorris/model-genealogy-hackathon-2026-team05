# Weights-only students are Llama 3.1 70B Instruct fine-tunes (john-1)

**Question:** can the three weights-only students (`fe289b` public, `9a2b75`
and `fb32c4` private) be loaded, so `challenge/score.py` can score them instead
of falling back to the prior?

**Answer: yes.** They're now loadable from `~/agents/john-1/w70/<id>/`, and a
matching base model is at `~/agents/john-1/w70/base`.

## Evidence

- **Tensor headers** (723 tensors, 70.55B parameters, bf16) match the Llama 3
  70B architecture exactly: 80 layers, width 8192, MLP 28672, 8 KV heads,
  vocab 128256, separate `lm_head`.
- **Which release:** layernorm weights fetched with HTTP range requests from
  public mirrors and compared with the students' (relative L2 distance):

  | Candidate | Mean distance |
  | --- | --- |
  | **Llama 3.1 70B Instruct** | **0.0008–0.0012** (identical past layer 0) |
  | Llama 3.3 70B Instruct | 0.0076 |
  | Llama 3.1 70B (base) | 0.010 |
  | Llama 3 70B / Instruct | 0.014–0.016 |

- **The three students share that base.** They differ only in a few tensors
  (layer 0, attention projections).
- **Smoke test:** loaded on 2 H100s in 36 s and answered coherently.
  `fe289b` writes a reasoning-trace style ("The user is asking… Need final
  response…") and says it was "created by Thinking Machines Lab". That fits its
  answer key, which has `inkling` (Thinking Machines) as the IF teacher. The
  base model answers plainly and says it was made by Meta.

## What was built (`build_shim.py`)

For each student, a folder with the Llama 3.1 70B Instruct config, tokenizer
and chat template (from the ungated `unsloth/Meta-Llama-3.1-70B-Instruct`
mirror), plus a `model.safetensors.index.json` built from the shard headers and
symlinks to the student's shards. The read-only organizer cache is not modified.
The base reference is the full `unsloth/Meta-Llama-3.1-70B-Instruct` download
(132 GB, took 70 s).

## Wiring into the pipeline

`challenge/students.json` now points the three `w70` students at the shim
folders (`load_from`, `base: w70_base`) and adds a `w70_base`
reference. `score.py` no longer appends `@None` for students without a
revision. These models need **2 GPUs each** (141 GB), so score them on their
own, not in the 1-GPU shards:

```sh
R=~/agents/<agent-id>/runs/score-w70 && mkdir -p $R
nohup flock -n ~/shared/locks/gpu6 flock -n ~/shared/locks/gpu7 env CUDA_VISIBLE_DEVICES=6,7 \
  uv run --locked python challenge/score.py --texts <texts_sys.jsonl> --out $R/scores \
  --students-json challenge/students.json --select public,private,refs,fam:w70 --log $R/score.jsonl \
  > $R/log.txt 2>&1 &
```

## Limitations

- The organizers' chat template for these students is unknown; the Llama 3.1
  template is the natural guess and produced coherent chats.
- Only one public `w70` student (`fe289b`) has labels, so the classifier
  learns little that is specific to this family.
- `llama405` (Llama 3.1 405B) is a teacher from the same Meta release as this
  base. Lift relative to the base should cancel the shared style, but treat
  `llama405` evidence on this family with care.
