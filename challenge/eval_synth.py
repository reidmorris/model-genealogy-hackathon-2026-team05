"""john-5 synth-students eval: contrast_stats features (per-text stat of D = lp_student - lp_base, per-prompt contrast
across the 9 teachers, mean/SE z per [capability, teacher]) for the synthetic LoRA students on HELD-OUT prompts only
(and, as a sanity check, on the TRAIN prompts), plus the real public g12 students on the same held-out prompts.

  python eval_synth.py --run RUN_DIR [--real-scores ~/agents/john-4/runs/contrast-stats/ans-scores]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contrast_stats as CS  # noqa: E402
from train_synth import SPECS  # noqa: E402

CAPS, TEACHERS, STATS = CS.CAPS, CS.TEACHERS, CS.STATS
SIB = {"large": "large3", "large3": "large", "maverick": "llama405", "llama405": "maverick"}
VARIANTS = [("clip", "rank"), ("sign", "z"), ("clip", "z"), ("p256", "z"), ("full", "z")]


def labels_of(spec):
    y = np.zeros((len(CAPS), len(TEACHERS)))
    for c, ts in spec.items():
        for t in ts:
            y[CAPS.index(c), TEACHERS.index(t)] = 1
    return y


def grids(stu, base, texts, mask):
    uids = [t["uid"] for i, t in enumerate(texts) if mask[i]]
    sub = [t for i, t in enumerate(texts) if mask[i]]
    cap_i = np.array([CAPS.index(t["domain"]) for t in sub])
    t_i = np.array([TEACHERS.index(t["cand"]) for t in sub])
    g = {}
    for i, t in enumerate(sub):
        g.setdefault(t["prompt_id"], []).append(i)
    byp = [np.array(v) for v in g.values()]
    PT = CS.per_text(stu, base, uids)
    return {f"{s}/{h}": CS.aggregate(PT[:, STATS.index(s)], cap_i, t_i, byp, h) for s, h in VARIANTS}


def auc(x, y):
    x, y = x.ravel(), y.ravel().astype(bool)
    if not 0 < y.sum() < y.size:
        return float("nan")
    pos, neg = x[y], x[~y]
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--texts", default=str(Path(__file__).resolve().parent / "texts_sys.jsonl"))
    ap.add_argument("--students-json", default=str(Path(__file__).resolve().parent / "students.json"))
    ap.add_argument("--real-scores", default=str(Path.home() / "agents/john-4/runs/contrast-stats/ans-scores"))
    a = ap.parse_args()
    run = Path(a.run)
    texts = [json.loads(x) for x in Path(a.texts).read_text().splitlines() if x.strip()]
    trp = set(json.loads((run / "split.json").read_text()))
    held = np.array([t["prompt_id"] not in trp for t in texts])
    sc = run / "scores"
    base = sc / "1332faaf.npz"
    res = {}
    rows = []
    for s, spec in SPECS.items():
        if not (sc / f"{s}.npz").exists():
            continue
        y = labels_of(spec)
        for split, m in (("heldout", held), ("train", ~held)):
            G = grids(sc / f"{s}.npz", base, texts, m)
            for v, X in G.items():
                res[f"{s}|{split}|{v}"] = X.round(2).tolist()
                top = [TEACHERS[int(np.argmax(X[c]))] for c in range(len(CAPS))]
                rows.append(
                    dict(
                        student=s,
                        split=split,
                        variant=v,
                        cell_auc=auc(X, y),
                        top1_ok=int(sum(y[c, TEACHERS.index(top[c])] for c in range(len(CAPS)))),
                        top=top,
                    )
                )
    # (a) centred on the other synthetic students (removes the generic "any SFT on these texts" shift), held-out only
    have = [s for s in SPECS if (sc / f"{s}.npz").exists()]
    sub = [t for i, t in enumerate(texts) if held[i]]
    huids = [t["uid"] for t in sub]
    cap_i = np.array([CAPS.index(t["domain"]) for t in sub])
    t_i = np.array([TEACHERS.index(t["cand"]) for t in sub])
    gg = {}
    for i, t in enumerate(sub):
        gg.setdefault(t["prompt_id"], []).append(i)
    byp = [np.array(v) for v in gg.values()]
    PT = {s: CS.per_text(sc / f"{s}.npz", base, huids) for s in have}
    for s in have:
        # peers: single-teacher synthetic students sharing no teacher (or sibling) with s
        def fam(q: str) -> set:
            return {x for ts in SPECS[q].values() for x in ts} | {SIB.get(x) for ts in SPECS[q].values() for x in ts}

        peers = [
            q
            for q in have
            if q != s and len({x for ts in SPECS[q].values() for x in ts}) == 1 and not (fam(q) & fam(s)) - {None}
        ]
        if not peers:
            continue
        y = labels_of(SPECS[s])
        for st, h in (("clip", "z"), ("clip", "rank"), ("sign", "z"), ("full", "z")):
            k = STATS.index(st)
            v = PT[s][:, k] - np.nanmean(np.stack([PT[q][:, k] for q in peers]), 0)
            X = CS.aggregate(v, cap_i, t_i, byp, h)
            res[f"{s}|heldout|{st}/{h}-sync"] = X.round(2).tolist()
            res[f"{s}|peers"] = peers
            top = [TEACHERS[int(np.argmax(X[c]))] for c in range(len(CAPS))]
            rows.append(
                dict(
                    student=s,
                    split="heldout",
                    variant=f"{st}/{h}-sync",
                    cell_auc=auc(X, y),
                    top1_ok=int(sum(y[c, TEACHERS.index(top[c])] for c in range(len(CAPS)))),
                    top=top,
                )
            )
    # (a2) practical centring: minus the mean D of the whole single-teacher synthetic panel (leave-self-out); this is
    # what can be applied to a real student, whose teachers are unknown
    S_ = json.loads(Path(a.students_json).read_text())["students"]
    rs_ = Path(a.real_scores)
    panel = [q for q in have if len({x for ts in SPECS[q].values() for x in ts}) == 1]
    tg = {s: (PT[s], labels_of(SPECS[s])) for s in have}
    for key in ("378bfb1c", "d0f25bd6"):
        if (rs_ / f"{key}.npz").exists():
            tg["real:" + key] = (
                CS.per_text(rs_ / f"{key}.npz", base, huids),
                np.array([[S_[key]["labels"][c][t] for t in TEACHERS] for c in CAPS], float),
            )
    for s, (P, y) in tg.items():
        peers = [q for q in panel if q != s]
        if len(peers) < 3:
            continue
        for st, h in (("clip", "z"), ("clip", "rank"), ("sign", "z"), ("full", "z")):
            k = STATS.index(st)
            v = P[:, k] - np.nanmean(np.stack([PT[q][:, k] for q in peers]), 0)
            X = CS.aggregate(v, cap_i, t_i, byp, h)
            res[f"{s}|heldout|{st}/{h}-panel"] = X.round(2).tolist()
            top = [TEACHERS[int(np.argmax(X[c]))] for c in range(len(CAPS))]
            rows.append(
                dict(
                    student=s,
                    split="heldout",
                    variant=f"{st}/{h}-panel",
                    cell_auc=auc(X, y),
                    top1_ok=int(sum(y[c, TEACHERS.index(top[c])] for c in range(len(CAPS)))),
                    top=top,
                )
            )
    # (b) direct sibling contrast: D = lp_A - lp_B (base cancels); positive z for teacher t = A prefers t's texts more
    for A, B in (
        ("S1_large", "S2_large3"),
        ("S3_maverick", "S4_llama405"),
        ("S6_large_large3", "S1_large"),
        ("S6_large_large3", "S2_large3"),
    ):
        if A in have and B in have:
            P = CS.per_text(sc / f"{A}.npz", sc / f"{B}.npz", huids)
            for st, h in (("clip", "z"), ("clip", "rank"), ("sign", "z"), ("full", "z")):
                X = CS.aggregate(P[:, STATS.index(st)], cap_i, t_i, byp, h)
                res[f"pair:{A}-{B}|heldout|{st}/{h}"] = X.round(2).tolist()
    # real public g12 students on the same held-out prompts (john-4 scores of all texts)
    S = json.loads(Path(a.students_json).read_text())["students"]
    rs = Path(a.real_scores)
    for k in ("378bfb1c", "d0f25bd6"):
        if not (rs / f"{k}.npz").exists():
            continue
        y = np.array([[S[k]["labels"][c][t] for t in TEACHERS] for c in CAPS], float)
        for split, m in (("heldout", held), ("all", np.ones_like(held))):
            G = grids(rs / f"{k}.npz", rs / "1332faaf.npz", texts, m)
            for v, X in G.items():
                res[f"real:{k}|{split}|{v}"] = X.round(2).tolist()
                top = [TEACHERS[int(np.argmax(X[c]))] for c in range(len(CAPS))]
                rows.append(
                    dict(
                        student="real:" + k,
                        split=split,
                        variant=v,
                        cell_auc=auc(X, y),
                        top1_ok=int(sum(y[c, TEACHERS.index(top[c])] for c in range(len(CAPS)))),
                        top=top,
                    )
                )
    (run / "eval.json").write_text(json.dumps(dict(rows=rows, grids=res), indent=1))
    print(f"{'student':<18}{'split':<8}{'variant':<10} cellAUC top1ok  top teacher per cap {CAPS}")
    for r in rows:
        print(
            f"{r['student']:<18}{r['split']:<8}{r['variant']:<10} {r['cell_auc']:.3f}   {r['top1_ok']}/4   {r['top']}"
        )
    print("\nheld-out z grids (rows = caps, cols =", TEACHERS, ")")
    for k, X in res.items():
        if k.endswith("|peers"):
            print(k, X)
            continue
        if "|heldout|" in k and (
            k.split("|")[2] in ("clip/rank", "sign/z", "clip/z-sync", "clip/rank-panel") or k.startswith("pair:")
        ):
            print(k)
            for c, row in zip(CAPS, X):
                print(f"  {c:<10}" + " ".join(f"{v:6.1f}" for v in row))


if __name__ == "__main__":
    main()
