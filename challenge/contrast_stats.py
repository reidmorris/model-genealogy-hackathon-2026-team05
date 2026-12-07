"""Card 1 of docs/lit-review-plan.md (john-4): do better per-token statistics or aggregations of the saved
teacher-text log-probs find the teachers better than reid-1's features?

Reads score.py outputs (per-token log-probs of each teacher text under each student and its base; within a family the
token arrays are identical, so the per-token difference D = lp_student - lp_base is well defined).

Per-text statistics of D (all variants fixed before looking at results):
  p256   reid-1's feature: sum of D over the first 256 characters / characters (to a token boundary)
  full   sum of D over the whole scored text / characters (score.py caps texts at 1024 characters)
  sign   window sign-vote (WBC, Chen et al. 2026): mean over w in {2,4,8,16,32} of the fraction of length-w windows
         whose summed D is > 0
  clip   mean of D clipped to [-1, 1] nats per token (bounded per-token ratios, as in ATLAS, Ko et al. 2026)
  hard   mean of D over the 20% of tokens the base finds least likely (hard tokens, Jawad et al. 2026)
Aggregations into a [capability, teacher] value per student:
  z      reid-1's: centre over the teachers answering each prompt, then mean / standard error over the prompts
  rank   per-prompt rank of each teacher among those answering (scaled to [-0.5, 0.5]), then mean / SE
         (the per-sample rank rule of Rawat et al. 2026)
  zfam   as z, after subtracting from D the mean D of the family's other non-base students (shamith-2's centring)
  zstu   z, then each (capability, teacher) standardised across every scored non-base student (all families)
Metrics on the labelled distilled public students: pooled cell AUC of the in-capability value, mean per-student cell
AUC, and teacher-level AUC (mean over capabilities vs "teacher in any capability").

  python challenge/contrast_stats.py --students challenge/students.json --texts challenge/texts_sys.jsonl \
      --scores <dir with <key>.npz> --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
STATS = ["p256", "full", "sign", "clip", "hard"]
AGGS = ["z", "rank", "zfam", "zstu"]


def text_stats(ls: np.ndarray, lb: np.ndarray, ends: np.ndarray) -> np.ndarray:
    if len(ls) == 0 or len(ls) != len(lb):
        return np.full(len(STATS), np.nan)
    d = (ls - lb).astype(np.float64)
    ends = np.maximum.accumulate(ends)
    k = min(int(np.searchsorted(ends, min(256, int(ends[-1])))), len(ends) - 1)
    p256 = d[: k + 1].sum() / max(int(ends[k]), 1)
    full = d.sum() / max(int(ends[-1]), 1)
    c = np.r_[0.0, np.cumsum(d)]
    votes = [float(((c[w:] - c[:-w]) > 0).mean()) for w in (2, 4, 8, 16, 32) if len(d) >= w]
    sign = float(np.mean(votes)) if votes else float(d[0] > 0)
    clip = float(np.clip(d, -1, 1).mean())
    n = max(1, int(round(0.2 * len(d))))
    hard = float(d[np.argsort(lb)[:n]].mean())
    return np.array([p256, full, sign, clip, hard])


def load(path: Path):
    z = np.load(path)
    off = z["off"]
    return [str(u) for u in z["uid"]], z["lp"], z["ends"], off


def per_text(student: Path, base: Path, uids: list[str]) -> np.ndarray:
    """[n_texts, n_stats] in the order of uids (NaN where missing)."""
    us, lps, ends, offs = load(student)
    ub, lpb, _, offb = load(base)
    ib = {u: i for i, u in enumerate(ub)}
    isx = {u: i for i, u in enumerate(us)}
    out = np.full((len(uids), len(STATS)), np.nan)
    for r, u in enumerate(uids):
        if u in isx and u in ib:
            i, j = isx[u], ib[u]
            out[r] = text_stats(lps[offs[i] : offs[i + 1]], lpb[offb[j] : offb[j + 1]], ends[offs[i] : offs[i + 1]])
    return out


def aggregate(v: np.ndarray, cap_i, t_i, by_prompt, how: str) -> np.ndarray:
    """v: [n_texts] per-text values -> [C, T] mean/SE over prompts of the per-prompt contrast."""
    delta = np.full(len(v), np.nan)
    for idx in by_prompt:
        x = v[idx]
        ok = np.isfinite(x)
        if ok.sum() < 2:
            continue
        if how == "rank":
            r = np.full(len(x), np.nan)
            order = np.argsort(np.argsort(x[ok]))
            r[ok] = order / (ok.sum() - 1) - 0.5
            delta[idx] = r
        else:
            delta[idx] = x - np.nanmean(x)
    out = np.zeros((len(CAPS), len(TEACHERS)))
    for c in range(len(CAPS)):
        for t in range(len(TEACHERS)):
            x = delta[(cap_i == c) & (t_i == t)]
            x = x[np.isfinite(x)]
            if len(x) >= 3 and x.std(ddof=1) > 0:
                out[c, t] = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    return out


def auc(score: np.ndarray, y: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score  # ty: ignore[import-not-found]

    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = json.loads(Path(a.students).read_text())
    students = S["students"]
    texts = [json.loads(x) for x in Path(a.texts).read_text().splitlines() if x.strip()]
    uids = [t["uid"] for t in texts]
    cap_i = np.array([CAPS.index(t["domain"]) for t in texts])
    t_i = np.array([TEACHERS.index(t["cand"]) for t in texts])
    groups: dict[str, list[int]] = {}
    for i, t in enumerate(texts):
        groups.setdefault(t["prompt_id"], []).append(i)
    by_prompt = [np.array(g) for g in groups.values()]
    sd = Path(a.scores)

    # per-text stats for every scored non-base student whose base is scored too
    PT: dict[str, np.ndarray] = {}
    for s, e in students.items():
        base = e.get("base")
        if not base or base == s or not (sd / f"{s}.npz").exists() or not (sd / f"{base}.npz").exists():
            continue
        PT[s] = per_text(sd / f"{s}.npz", sd / f"{base}.npz", uids)
    fam = {s: students[s]["family"] for s in PT}

    feats: dict[str, dict[str, np.ndarray]] = {}  # "stat/agg" -> {student: [C, T]}
    for si, st in enumerate(STATS):
        for how in ("z", "rank"):
            feats[f"{st}/{how}"] = {s: aggregate(PT[s][:, si], cap_i, t_i, by_prompt, how) for s in PT}
        zf = {}
        for s in PT:
            peers = [q for q in PT if q != s and fam[q] == fam[s]]
            v = PT[s][:, si] - (np.nanmean(np.stack([PT[q][:, si] for q in peers]), 0) if peers else 0.0)
            zf[s] = aggregate(v, cap_i, t_i, by_prompt, "z")
        feats[f"{st}/zfam"] = zf
        Z = feats[f"{st}/z"]
        allz = np.stack(list(Z.values()))
        mu, sdv = allz.mean(0), allz.std(0) + 1e-9
        feats[f"{st}/zstu"] = {s: (Z[s] - mu) / sdv for s in Z}

    lab = {
        s: np.array([[students[s]["labels"][c][t] for t in TEACHERS] for c in CAPS], float)
        for s in PT
        if "labels" in students[s] and np.any([v for c in CAPS for v in students[s]["labels"][c].values()])
    }
    res = []
    for name, F in feats.items():
        xs = np.concatenate([F[s].ravel() for s in lab])
        ys = np.concatenate([lab[s].ravel() for s in lab])
        per = [x for s in lab if (x := auc(F[s].ravel(), lab[s].ravel())) is not None]
        tx = np.concatenate([F[s].mean(0) for s in lab])
        ty = np.concatenate([lab[s].max(0) for s in lab])
        top1 = np.mean([lab[s].ravel()[np.argmax(F[s].ravel())] for s in lab])
        res.append(
            dict(
                variant=name,
                cell_auc=auc(xs, ys),
                mean_student_auc=float(np.mean(per)),
                teacher_auc=auc(tx, ty),
                top1_cell_true=float(top1),
            )
        )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(dict(labelled=sorted(lab), scored=sorted(PT), results=res), indent=1))
    arrays = {f"{k}|{s}": v for k, F in feats.items() for s, v in F.items()}
    np.savez_compressed(out / "features.npz", **arrays)  # ty: ignore[invalid-argument-type]
    print(f"labelled distilled: {sorted(lab)}; scored non-base: {len(PT)}")
    print(f"{'variant':<12} cellAUC  stuAUC  teachAUC top1")
    for r in res:
        print(
            f"{r['variant']:<12} {r['cell_auc']:.3f}   {r['mean_student_auc']:.3f}   {r['teacher_auc']:.3f}    "
            f"{r['top1_cell_true']:.2f}"
        )


if __name__ == "__main__":
    main()
