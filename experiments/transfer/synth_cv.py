"""Pick the label-free model on SYNTHETIC students, not on the public ones (john-2).

panel.py's variants were picked by public dry run, which tonight stopped predicting the private score. Here every
choice (panel size, feature set) is scored by leaving one synthetic student out. The synthetic students are LoRAs of
open models on teacher text with known recipes, each with a secondary teacher, answer and trace scores:
lawrence-14's 4 (synth-cal: Gemma 12B and 31B) and john-2's 8 (synth-more: Gemma 12B, 4 of them at a weak dose).
The public dry run is run as a final check and is NOT used to choose.

Evidence per student, all from its own checkpoint against the panel of other lineages (see panel.py), own-spread
scaled:
    za[T, c]  answers, cell      zta[T]  answers, mean over capabilities
    zr[T, c]  traces, cell       ztr[T]  traces, mean over capabilities   (missing for teachers with no traces:
                                                                           filled with the answer value)
Feature sets:
    A  1, za, mean(zta, ztr)          panel.py's model
    B  1, za, zta, ztr                separate strength for traces
    C  1, za, zr, zta, ztr            plus trace evidence per cell
Panel sets: base = 4 open models (Gemma 12B, Gemma 31B, gpt-oss-20b, Llama-3.1-70B); big = those plus
Qwen2.5-7B-Instruct, Granite-3.1-8B-Instruct and Phi-4.

  uv run --locked python experiments/transfer/synth_cv.py --out ~/agents/john-2/runs/transfer-panel [--dry]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from panel import (
    ACT,
    ANS_DIRS,
    CAPS,
    EXTRA,
    LINEAGE,
    PANEL,
    PANEL_MORE,
    TEACHERS,
    TRACE_DIRS,
    H,
    auc,
    c1,
    fit_lr,
    half2,
    zscore,
)

SETS = {"A": 3, "B": 4, "C": 5}
MORE = {  # john-2 synth-more, all Gemma 12B. N*: 3 epochs. W*: 1 epoch (weak dose).
    "N1_ink3_mav1": {"reasoning": ["inkling"], "math": ["inkling"], "IF": ["maverick"], "agentic": ["inkling"]},
    "N2_large3_ergo1": {"reasoning": ["large"], "math": ["large"], "IF": ["ergo"], "agentic": ["large"]},
    "N3_muse1_large3": {"reasoning": ["muse"], "math": ["large"], "IF": ["large"], "agentic": ["large"]},
    "N4_beam2_ink2": {"reasoning": ["beam"], "math": ["beam"], "IF": ["inkling"], "agentic": ["inkling"]},
    "W1_large3_beam1": {"reasoning": ["large"], "math": ["beam"], "IF": ["large"], "agentic": ["large"]},
    "W2_ink3_muse1": {"reasoning": ["muse"], "math": ["inkling"], "IF": ["inkling"], "agentic": ["inkling"]},
    "W3_large4": {"reasoning": ["large"], "math": ["large"], "IF": ["large"], "agentic": ["large"]},
    "W4_ergo2_nemo2": {"reasoning": ["ergo"], "math": ["ergo"], "IF": ["nemotron"], "agentic": ["nemotron"]},
}


def feats(za, zr, kind):
    """[T, C, k] feature array for one student."""
    zta = np.nanmean(za, 1)
    with np.errstate(all="ignore"):
        ztr = np.nanmean(zr, 1) if zr is not None else np.full(len(TEACHERS), np.nan)
    ztr_f = np.where(np.isnan(ztr), zta, ztr)
    zr_f = np.where(np.isnan(zr), za, zr) if zr is not None else za
    one = np.ones_like(za)

    def rep(v):
        return np.repeat(v[:, None], len(CAPS), 1)

    if kind == "A":
        with np.errstate(all="ignore"):
            f = [one, za, rep(np.nanmean([zta, ztr], 0))]
    elif kind == "B":
        f = [one, za, rep(zta), rep(ztr_f)]
    else:
        f = [one, za, zr_f, rep(zta), rep(ztr_f)]
    return np.nan_to_num(np.stack(f, -1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", default=f"{H}/reid-1/repo/challenge/students.json")
    ap.add_argument("--ans-texts", default=f"{H}/john-2/runs/reffree/texts_sys.jsonl")
    ap.add_argument("--trace-texts", default=f"{H}/john-2/runs/reason-all/code/texts_reason.jsonl")
    ap.add_argument("--synth-split", default=f"{H}/john-5/runs/synth-students/split.json")
    ap.add_argument("--synth-cal", default=f"{H}/lawrence-14/runs/synth-cal")
    ap.add_argument("--synth-more", default=f"{H}/john-2/runs/synth-more/e3,{H}/john-2/runs/synth-more/e1")
    ap.add_argument("--public-from", default=f"{H}/john-2/runs/award-entry/predictions.json")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    S = json.loads(Path(a.students).read_text())["students"]

    def texts(p):
        return {json.loads(line)["uid"]: json.loads(line) for line in Path(p).read_text().splitlines()}

    def find(ds, k):
        return next(
            (Path(d).expanduser() / f"{k}.npz" for d in ds.split(",") if (Path(d).expanduser() / f"{k}.npz").exists()),
            None,
        )

    at, tt = texts(a.ans_texts), texts(a.trace_texts)
    train = set(json.loads(Path(a.synth_split).read_text()))

    def held(t):
        return t["prompt_id"] not in train

    allpanel = PANEL | PANEL_MORE
    xa = {k: half2(f) for k in list(S) + list(allpanel) if (f := find(ANS_DIRS, k)) is not None}
    xt = {k: half2(f) for k in list(S) + list(allpanel) if (f := find(TRACE_DIRS, k)) is not None}
    ca, ct = {k: c1(v, at) for k, v in xa.items()}, {k: c1(v, tt) for k, v in xt.items()}
    ca_h = {k: c1(xa[k], at, held) for k in allpanel if k in xa}
    ct_h = {k: c1(xt[k], tt, held) for k in allpanel if k in xt}
    psets = {"base": PANEL}
    if all(k in xa and k in xt for k in PANEL_MORE):
        psets["big"] = allpanel
    else:
        print(
            "panel-more scores missing for", [k for k in PANEL_MORE if k not in xa or k not in xt], "-> base panel only"
        )

    def panel(pset, family, src):
        return [src[k] for k, f in psets[pset].items() if LINEAGE[f] != LINEAGE[family] and k in src]

    # synthetic students: files and labels
    files = {}
    for k, (fam, lab) in EXTRA.items():
        d = Path(a.synth_cal).expanduser()
        files[k] = (fam, lab, d / "scores_answers" / f"{k}.npz", d / "scores_traces" / f"{k}.npz")
    for k, lab in MORE.items():
        for d in (Path(x).expanduser() for x in a.synth_more.split(",")):
            if (d / "scores_traces" / f"{k}.npz").exists():
                files[k] = ("g12", lab, d / "scores_answers" / f"{k}.npz", d / "scores_traces" / f"{k}.npz")
    files = {k: v for k, v in files.items() if v[2].exists() and v[3].exists()}
    print("synthetic students:", list(files))

    cv, W = {}, {}
    for pset in psets:
        syn = {}
        for k, (fam, lab, fa, ft) in files.items():
            za = zscore(c1(half2(fa), at, held), panel(pset, fam, ca_h), True)
            zr = zscore(c1(half2(ft), tt, held), panel(pset, fam, ct_h), True)
            syn[k] = (za, zr, np.array([[float(t in lab[c]) for c in CAPS] for t in TEACHERS]))

        def xy(keys, kind, syn=syn):
            X = np.concatenate([feats(syn[k][0], syn[k][1], kind)[ACT].reshape(-1, SETS[kind]) for k in keys])
            return X, np.concatenate([syn[k][2][ACT].ravel() for k in keys])

        # 1. choose on synthetic: leave one synthetic student out
        for kind in SETS:
            se, ll, sc, ys, weak = [], [], [], [], []
            for k in syn:
                w = fit_lr(*xy([q for q in syn if q != k], kind), a.lam)
                X, y = xy([k], kind)
                p = np.clip(1 / (1 + np.exp(-X @ w)), 1e-4, 0.99)
                se += list((p - y) ** 2)
                ll += list(-(y * np.log(p) + (1 - y) * np.log(1 - p)))
                sc += list(X @ w)
                ys += list(y)
                weak += [k.startswith("W")] * len(y)
            W[(pset, kind)] = fit_lr(*xy(list(syn), kind), a.lam)
            se, weak = np.array(se), np.array(weak)
            cv[(pset, kind)] = {
                "brier": round(float(se.mean()), 4),
                "brier_weak_dose": round(float(se[weak].mean()), 4) if weak.any() else None,
                "logloss": round(float(np.mean(ll)), 4),
                "cell_auc": round(auc(sc, ys), 3),
                "weights": [round(float(x), 3) for x in W[(pset, kind)]],
            }
            print(json.dumps({"leave-one-synthetic-out": f"{pset}/{kind}", **cv[(pset, kind)]}))
        base = float(np.mean(np.concatenate([syn[k][2][ACT].ravel() for k in syn])))
        print(json.dumps({"panel": pset, "brier of predicting the base rate": round(base * (1 - base), 4)}))
    best = min(cv, key=lambda k: cv[k]["brier"])
    print("chosen on synthetic students (lowest Brier):", "/".join(best))

    # 2. all 43 real students; the public dry run is a final check only
    pubfile = json.loads(Path(a.public_from).read_text())
    res = {}
    for pset, kind in cv:
        pred, full = {}, {}
        for k, e in S.items():
            fam = e["family"]
            za = zscore(ca[k], panel(pset, fam, ca), True)
            zr = zscore(ct[k], panel(pset, fam, ct), True) if k in ct and panel(pset, fam, ct) else None
            p = np.minimum(1 / (1 + np.exp(-feats(za, zr, kind) @ W[(pset, kind)])), 0.99)
            g = {
                c: {t: 0.0 if t == "llama405" else round(float(p[i, j]), 6) for i, t in enumerate(TEACHERS)}
                for j, c in enumerate(CAPS)
            }
            repo = next((r for r in pubfile if k in r), e["repo"])
            pred[repo] = g
            full[repo] = pubfile[repo] if e["split"] == "public" else g
        name = f"{pset}_{kind}"
        (out / f"pred_cv_{name}.json").write_text(json.dumps(pred))
        (out / f"full_cv_{name}.json").write_text(json.dumps(full))
        if a.dry:
            r = subprocess.run(
                ["curl", "-s", "-X", "POST", "https://llmgenealogy.com/v1/submissions?dry_run=true", "-H",
                 f"Authorization: Bearer {os.environ['TEAM_API_KEY']}", "-H", "Content-Type: application/json",
                 "--data-binary", f"@{out / f'pred_cv_{name}.json'}"],
                capture_output=True, text=True,
            ).stdout  # fmt: skip
            j = json.loads(r)
            res[name] = j["public_score"]
            per = " ".join(f"{q.split('/')[1][:6]}:{v:.0f}" for q, v in sorted(j["public_student_scores"].items()))
            mark = "  <- chosen on synthetic" if (pset, kind) == best else ""
            print(f"public dry run (final check) {name}: {j['public_score']:.2f}  {per}{mark}", flush=True)
    summary = {
        "cv": {"/".join(k): v for k, v in cv.items()},
        "chosen": "/".join(best),
        "public": res,
        "synthetic": list(files),
    }
    (out / "synth_cv.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
