"""Label-free attribution for a brand-new checkpoint (john-2): no public answer keys, no frequency prior.

Replaces the three parts of the award entry that were learned from the benchmark's labelled students:

  null      how much an UNDISTILLED model prefers each teacher's text. From a panel of open models of other
            architectures (Gemma 12B, Gemma 31B, gpt-oss-20b, Llama-3.1-70B), never the target's own family.
  strength  how evidence maps to a probability. Fitted on synthetic students with known teachers (LoRAs of an open
            model on teacher text), not on the benchmark's students.
  prior     dropped.

Signal (lawrence-11's): per-character log-prob of the second half of each teacher text under the model, centred over
the teachers of each prompt, averaged per (teacher, capability): C1[T, c].
    z[T, c]  = (C1_target[T, c] - mean over panel) / pooled sd of the panel around its mean
    zt[T]    = mean over capabilities of z[T, .]            (teacher-wide evidence)
    P(T, c)  = sigmoid(a + b1 * z[T, c] + b2 * zt[T])       a, b1, b2 fitted on the synthetic students
--traces adds the same z from reasoning traces to zt (synthetic students have no traces, so the answer-fitted
coefficients are reused; that is an assumption).

Public answer keys are read ONLY to print AUCs and to fill the public rows of the full file. Nothing is fitted on them.

  uv run --locked python experiments/transfer/panel.py --out ~/agents/john-2/runs/transfer-panel [--dry]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]
ACT = [i for i, t in enumerate(TEACHERS) if t != "llama405"]
# Open models with no distillation from these teachers: key -> family (weight config).
# --panel strict: a target never uses a panel model of its own lineage (both Gemma sizes count as one lineage).
# --panel loose:  a target never uses a panel model of its own weight config (Gemma 31B may calibrate a Gemma 12B).
PANEL = {"1332faaf": "g12", "f1321ca9": "g31", "oss_base": "oss", "w70_base": "w70"}
# Three more unrelated open releases, scored in ~/agents/john-2/runs/panel-more (used by synth_cv.py --panel-set big).
PANEL_MORE = {"qwen25_7b": "qwen", "granite31_8b": "granite", "phi4": "phi"}
LINEAGE = {"g12": "gemma", "g31": "gemma", "oss": "gptoss", "w70": "llama", "apt": "apertus"} | {
    k: k for k in ("qwen", "granite", "phi")
}
SYNTH = {
    "S1_large": {c: ["large"] for c in CAPS},
    "S2_large3": {c: ["large3"] for c in CAPS},
    "S3_maverick": {c: ["maverick"] for c in CAPS},
    "S4_llama405": {c: ["llama405"] for c in CAPS},
    "S5_mix": {"reasoning": ["beam"], "math": ["large"], "IF": ["maverick"], "agentic": ["inkling"]},
    "S6_large_large3": {c: ["large", "large3"] for c in CAPS},
    "S7_beam": {c: ["beam"] for c in CAPS},
    "S8_inkling": {c: ["inkling"] for c in CAPS},
    "S9_muse": {c: ["muse"] for c in CAPS},
    "S10_ergo": {c: ["ergo"] for c in CAPS},
    "S11_nemotron": {c: ["nemotron"] for c in CAPS},
}
# lawrence-14's synth-cal students: imbalanced mixes with a secondary teacher, on two bases, with trace scores.
EXTRA = {
    "M1_g12_large3_nemo1": (
        "g12",
        {"reasoning": ["large"], "math": ["large"], "IF": ["large"], "agentic": ["nemotron"]},
    ),
    "M2_g12_beam3_large3_1": ("g12", {"reasoning": ["beam"], "math": ["large3"], "IF": ["beam"], "agentic": ["beam"]}),
    "M3_g31_large3": ("g31", {"reasoning": ["large"], "math": ["large3"], "IF": ["large"], "agentic": ["large3"]}),
    "M4_g31_nemotron_mix": (
        "g31",
        {"reasoning": ["large"], "math": ["nemotron"], "IF": ["large"], "agentic": ["nemotron"]},
    ),
    "M3_g12_large3_muse1": ("g12", {"reasoning": ["large"], "math": ["large"], "IF": ["large"], "agentic": ["muse"]}),
    "M4_g12_large_nemo_2x2": (
        "g12",
        {"reasoning": ["large"], "math": ["nemotron"], "IF": ["large"], "agentic": ["nemotron"]},
    ),
}
H = "/home/team05/agents"
ANS_DIRS = (
    f"{H}/reid-1/runs/score-public/scores,{H}/reid-1/runs/score-private/scores,"
    f"{H}/lawrence-2/runs/w70-score-answers/scores,{H}/john-2/runs/panel-more/ans"
)
TRACE_DIRS = (
    f"{H}/john-2/runs/reason-all/scores,{H}/lawrence-2/runs/w70-score-reason/scores,{H}/john-2/runs/panel-more/trace"
)


def half2(npz: Path, length: int = 1024) -> dict[str, float]:
    """uid -> log-prob per character of the second half of the text (first `length` tokens)."""
    z = np.load(npz, allow_pickle=True)
    uid, lp, ends, off = z["uid"], z["lp"], z["ends"], z["off"]
    x = {}
    for i, u in enumerate(uid):
        s0, e0 = int(off[i]), min(int(off[i]) + length, int(off[i + 1]))
        if e0 - s0 < 4:
            continue
        mid = s0 + (e0 - s0) // 2
        x[str(u)] = float(lp[mid:e0].sum() / max(1, int(ends[e0 - 1] - ends[mid])))
    return x


def c1(x: dict[str, float], texts: dict, keep=lambda t: True) -> np.ndarray:
    """[T, C]: the model's preference for each teacher's text, centred over the teachers of each prompt."""
    by = defaultdict(lambda: defaultdict(list))
    for u, t in texts.items():
        if u in x and keep(t):
            by[(t["domain"], t["prompt_id"])][t["cand"]].append(x[u])
    r = defaultdict(list)
    for (c, _), d in by.items():
        if len(d) < 2:
            continue
        v = {te: float(np.mean(s)) for te, s in d.items()}
        mu = float(np.mean(list(v.values())))
        for te, s in v.items():
            r[(te, c)].append(s - mu)
    return np.array([[np.mean(r[(t, c)]) if r[(t, c)] else np.nan for c in CAPS] for t in TEACHERS])


def zscore(target: np.ndarray, panel: list[np.ndarray], selfnorm: bool = False) -> np.ndarray:
    p = np.array(panel)
    mu = np.nanmean(p, 0)
    dev = (p - mu)[:, ACT]
    n = p.shape[0]
    sd = math.sqrt(np.nansum(dev**2) / (np.sum(~np.isnan(dev)) * (n - 1) / n))
    z = (target - mu) / sd
    if selfnorm:  # the target's own spread over its cells (robust), so a model with noisier scores is not over-read
        z = z / (1.4826 * np.nanmedian(np.abs(z[ACT] - np.nanmedian(z[ACT]))) + 1e-9)
    return np.clip(z, -8, 8)


def fit_lr(x: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Logistic regression by Newton steps, ridge on the slopes (the synthetic students are separable)."""
    w = np.zeros(x.shape[1])
    reg = lam * np.diag([0.0] + [1.0] * (x.shape[1] - 1))
    for _ in range(100):
        p = 1 / (1 + np.exp(-x @ w))
        w -= np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]) + reg + 1e-9 * np.eye(len(w)), x.T @ (p - y) + reg @ w)
    return w


def auc(s, y) -> float:
    s, y = np.asarray(s, float), np.asarray(y, bool)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    if y.all() or (~y).all():
        return float("nan")
    pos, neg = s[y], s[~y]
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", default=f"{H}/reid-1/repo/challenge/students.json")
    ap.add_argument("--ans-texts", default=f"{H}/john-2/runs/reffree/texts_sys.jsonl")
    ap.add_argument("--trace-texts", default=f"{H}/john-2/runs/reason-all/code/texts_reason.jsonl")
    ap.add_argument("--ans-scores", default=ANS_DIRS)
    ap.add_argument("--trace-scores", default=TRACE_DIRS)
    ap.add_argument("--synth", default=f"{H}/john-5/runs/synth-students")
    ap.add_argument("--synth-extra", default=f"{H}/lawrence-14/runs/synth-cal")
    ap.add_argument("--fit", choices=["john5", "extra", "both"], default="john5", help="synthetic students to fit on")
    ap.add_argument("--public-from", default=f"{H}/john-2/runs/award-entry/predictions.json")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--panel", choices=["strict", "loose"], default="strict")
    ap.add_argument("--selfnorm", action="store_true", help="divide z by the target's own robust spread")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true", help="dry-run each variant (TEAM_API_KEY in the environment)")
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    S = json.loads(Path(a.students).read_text())["students"]

    def texts(p):
        return {json.loads(line)["uid"]: json.loads(line) for line in Path(p).read_text().splitlines()}

    def find(ds, k):
        return next(
            (Path(d).expanduser() / f"{k}.npz" for d in ds.split(",") if (Path(d).expanduser() / f"{k}.npz").exists()),
            None,
        )

    at, tt = texts(a.ans_texts), texts(a.trace_texts)
    synth = Path(a.synth).expanduser()
    train = set(json.loads((synth / "split.json").read_text()))

    def held(t):
        return t["prompt_id"] not in train

    xa = {k: half2(f) for k in list(S) + list(PANEL) if (f := find(a.ans_scores, k)) is not None}
    xt = {k: half2(f) for k in list(S) + list(PANEL) if (f := find(a.trace_scores, k)) is not None}
    ca = {k: c1(v, at) for k, v in xa.items()}
    ct = {k: c1(v, tt) for k, v in xt.items()}
    ca_held = {k: c1(xa[k], at, held) for k in PANEL if k in xa}
    ct_held = {k: c1(xt[k], tt, held) for k in PANEL if k in xt}

    def panel(family, src):
        def same(f):
            return f == family if a.panel == "loose" else LINEAGE[f] == LINEAGE[family]

        return [src[k] for k, f in PANEL.items() if not same(f) and k in src]

    # 1. strength, from synthetic students with known teachers (held-out prompts only)
    extra = Path(a.synth_extra).expanduser()
    sets = []
    if a.fit in ("john5", "both"):
        sets += [(k, "g12", lab, synth / "scores" / f"{k}.npz", None) for k, lab in SYNTH.items()]
    if a.fit in ("extra", "both"):
        sets += [
            (k, fam, lab, extra / "scores_answers" / f"{k}.npz", extra / "scores_traces" / f"{k}.npz")
            for k, (fam, lab) in EXTRA.items()
            if (extra / "scores_answers" / f"{k}.npz").exists()
        ]

    def fit(use_traces):
        X, Yv, n_tr = [], [], 0
        for _, fam, lab, fa, ft in sets:
            z = zscore(c1(half2(fa), at, held), panel(fam, ca_held), a.selfnorm)
            zt = np.nanmean(z, 1)
            if use_traces and ft is not None and ft.exists():
                n_tr += 1
                with np.errstate(all="ignore"):
                    ztr = np.nanmean(zscore(c1(half2(ft), tt, held), panel(fam, ct_held), a.selfnorm), 1)
                    zt = np.nanmean([zt, ztr], 0)
            for i, t in enumerate(TEACHERS):
                for j, c in enumerate(CAPS):
                    if not np.isnan(z[i, j]) and not np.isnan(zt[i]):
                        X.append([1.0, z[i, j], zt[i]])
                        Yv.append(float(t in lab[c]))
        X, Yv = np.array(X), np.array(Yv)
        w = fit_lr(X, Yv, a.lam)
        info = {
            "fit": a.fit,
            "traces": use_traces,
            "students": len(sets),
            "with trace scores": n_tr,
            "cells": len(Yv),
            "true": int(Yv.sum()),
            "a": round(w[0], 3),
            "b_cell": round(w[1], 3),
            "b_teacher": round(w[2], 3),
            "cell_auc": round(auc(X @ w, Yv), 3),
            "z true mean": round(float(X[Yv == 1, 1].mean()), 2),
            "z other mean": round(float(X[Yv == 0, 1].mean()), 2),
        }
        print(json.dumps({"synthetic fit": info}))
        return w

    print("synthetic students used:", [x[0] for x in sets])
    W = {False: fit(False), True: fit(True)}

    # 2. every student, from its own checkpoint + the panel of other lineages
    pubfile = json.loads(Path(a.public_from).read_text())
    Y = {
        k: np.array([[S[k]["labels"][c][t] for c in CAPS] for t in TEACHERS], float)
        for k, e in S.items()
        if e["split"] == "public"
    }
    for use_traces in (False, True):
        tag = "ans+trace" if use_traces else "ans"
        w = W[use_traces]
        P, ev = {}, {"tw_s": [], "tw_y": [], "cell_s": [], "cell_y": [], "z_true": [], "z_other": []}
        for k, e in S.items():
            lin = e["family"]
            if k not in ca or not panel(lin, ca):
                continue
            z = zscore(ca[k], panel(lin, ca), a.selfnorm)
            zt = np.nanmean(z, 1)
            if use_traces and k in ct and panel(lin, ct):
                with np.errstate(all="ignore"):
                    zt = np.nanmean([zt, np.nanmean(zscore(ct[k], panel(lin, ct), a.selfnorm), 1)], 0)
            lo = w[0] + w[1] * np.nan_to_num(z) + w[2] * np.nan_to_num(zt)[:, None]
            p = np.minimum(1 / (1 + np.exp(-lo)), 0.99)
            p[TEACHERS.index("llama405")] = 0
            P[k] = p
            if k in Y and Y[k].sum() > 0:
                ev["tw_s"] += list(zt[ACT])
                ev["tw_y"] += list(Y[k][ACT].max(1) > 0)
                ev["cell_s"] += list(lo[ACT].ravel())
                ev["cell_y"] += list(Y[k][ACT].ravel())
                ev["z_true"] += list(z[ACT][Y[k][ACT] == 1])
                ev["z_other"] += list(z[ACT][Y[k][ACT] == 0])
        print(
            json.dumps(
                {
                    "variant": tag,
                    "students": len(P),
                    "public distilled, no labels used": {
                        "teacher_presence_auc": round(auc(ev["tw_s"], ev["tw_y"]), 3),
                        "cell_auc": round(auc(ev["cell_s"], ev["cell_y"]), 3),
                        "z true mean": round(float(np.nanmean(ev["z_true"])), 2),
                        "z other mean": round(float(np.nanmean(ev["z_other"])), 2),
                    },
                }
            )
        )
        for scale in (1, 0.5, 2):  # scale != 1 is a DIAGNOSTIC (strength no longer from synthetic alone)
            pred, full = {}, {}
            for k, e in S.items():
                if k not in P:
                    g = {c: dict.fromkeys(TEACHERS, 0.0) for c in CAPS}
                else:
                    lo = np.log(np.clip(P[k], 1e-6, 1 - 1e-6) / (1 - np.clip(P[k], 1e-6, 1 - 1e-6)))
                    q = np.minimum(1 / (1 + np.exp(-(w[0] + scale * (lo - w[0])))), 0.99)
                    g = {
                        c: {t: 0.0 if t == "llama405" else round(float(q[i, j]), 6) for i, t in enumerate(TEACHERS)}
                        for j, c in enumerate(CAPS)
                    }
                repo = next((r for r in pubfile if k in r), e["repo"])
                pred[repo] = g
                full[repo] = pubfile[repo] if e["split"] == "public" else g
            name = f"{a.panel}{'_selfnorm' if a.selfnorm else ''}_fit-{a.fit}_{tag}_x{scale:g}"
            (out / f"pred_{name}.json").write_text(json.dumps(pred))
            (out / f"full_{name}.json").write_text(json.dumps(full))
            if a.dry:
                r = subprocess.run(
                    [
                        "curl",
                        "-s",
                        "-X",
                        "POST",
                        "https://llmgenealogy.com/v1/submissions?dry_run=true",
                        "-H",
                        f"Authorization: Bearer {os.environ['TEAM_API_KEY']}",
                        "-H",
                        "Content-Type: application/json",
                        "--data-binary",
                        f"@{out / f'pred_{name}.json'}",
                    ],
                    capture_output=True,
                    text=True,
                ).stdout
                j = json.loads(r)
                per = " ".join(f"{q.split('/')[1][:6]}:{v:.0f}" for q, v in sorted(j["public_student_scores"].items()))
                print(f"dry run {name:<14} {j['public_score']:.2f}  {per}", flush=True)


if __name__ == "__main__":
    main()
