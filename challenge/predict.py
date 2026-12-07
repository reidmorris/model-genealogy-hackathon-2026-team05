"""Capability x teacher predictions for the challenge from challenge/score.py's scores.

  python challenge/predict.py --students challenge/students.json --texts challenge/texts_sys.jsonl \
      --scores challenge/scores --out challenge/out [--L 256] [--features z] [--C 1.0]

Per text: x = mean token log-probability per character of the answer's first L characters (to the first token
boundary at or past L; the same span for every student of a family, which shares a tokenizer).
Per student s, capability c, teacher t:
  d    = x_s - x_ref      ref = the family's base when scored, else the family's mean over its students
         (--center-students: minus the mean d of the family's other fine-tuned students as well)
  delta = d centred over the teachers answering the same prompt (removes the prompt and any shift common to all
         teachers' text, such as general instruction tuning)
  m    = mean of delta over c's prompts; se its standard error; z = m / se
  features: z (or m) in c, and its mean over the other three capabilities (a teacher used elsewhere)
Probabilities: logistic regression on the public students' cells (labels from the answer keys), reported with
leave-one-student-out metrics; then refit on all public students and applied to every student.
Writes: features.csv, loso.json (held-out metrics), predictions.json (submission body), report.md.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = [
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "nemotron",
]


def prefix_score(lp: np.ndarray, ends: np.ndarray, L: int) -> float:
    if len(lp) == 0:
        return np.nan
    ends = np.maximum.accumulate(ends)
    target = min(L, int(ends[-1]))
    k = min(int(np.searchsorted(ends, target)), len(ends) - 1)
    return float(lp[: k + 1].sum() / max(int(ends[k]), 1))


def load_scores(path: Path, L: int) -> dict[str, float]:
    z = np.load(path)
    uid, lp, ends, off = z["uid"], z["lp"], z["ends"], z["off"]
    return {str(u): prefix_score(lp[off[i] : off[i + 1]], ends[off[i] : off[i + 1]], L) for i, u in enumerate(uid)}


def features(
    students: dict,
    refs: dict,
    texts: list[dict],
    scores_dir: Path,
    L: int,
    channel: str | None,
    center_students: bool = False,
    stat: str = "prefix",
    agg: str = "mean",
):
    """{s: {"m": [C,T], "se": [C,T], "n": [C,T]}} for every scored student."""
    active = set(TEACHERS)
    texts = [t for t in texts if t.get("cand") in active and (channel is None or t.get("channel", "answer") == channel)]
    uids = [t["uid"] for t in texts]
    X = {}
    for key in list(students) + list(refs):
        f = scores_dir / f"{key}.npz"
        if f.exists():
            sc = load_scores(f, L)
            X[key] = np.array([sc.get(u, np.nan) for u in uids])
    cap_i = np.array([CAPS.index(t["domain"]) for t in texts])
    t_i = np.array([TEACHERS.index(t["cand"]) for t in texts])
    p_ids = [t["prompt_id"] for t in texts]
    out = {}
    fam_members: dict[str, list[str]] = {}
    for s, e in students.items():
        fam_members.setdefault(e["family"], []).append(s)
    D = {}
    for s, e in students.items():
        if s not in X:
            continue
        base = e.get("base")
        if base and base in X and stat != "prefix" and base != s:
            # john-4: a robust per-token statistic of (student - base) instead of the prefix mean (contrast_stats.py)
            from contrast_stats import STATS, per_text

            D[s] = per_text(scores_dir / f"{s}.npz", scores_dir / f"{base}.npz", uids)[:, STATS.index(stat)]
        elif base and base in X:
            D[s] = X[s] - X[base]
        else:
            peers = [p for p in fam_members[e["family"]] if p in X]
            D[s] = (
                X[s] - np.nanmedian(np.stack([X[p] for p in peers]), 0)
                if len(peers) > 1
                else np.full(len(uids), np.nan)
            )
    if center_students:
        # subtract the mean shift of the family's other fine-tuned students (the shift common to all fine-tunes)
        D0 = dict(D)
        for s, e in students.items():
            if s not in D0 or e.get("base") == s:
                continue
            peers = [q for q in fam_members[e["family"]] if q != s and q in D0 and students[q].get("base") != q]
            if peers:
                D[s] = D0[s] - np.nanmean(np.stack([D0[q] for q in peers]), 0)
    for s, d in D.items():
        base = students[s].get("base")
        rms_d = float(np.sqrt(np.nanmean(d**2))) if np.isfinite(d).any() else 0.0
        # centre over teachers per prompt
        delta = np.full(len(uids), np.nan)
        by_p: dict[str, list[int]] = {}
        for i, p in enumerate(p_ids):
            by_p.setdefault(p, []).append(i)
        for idx in by_p.values():
            v = d[idx]
            ok = np.isfinite(v)
            if ok.sum() >= 2:
                if agg == "rank" and not (base and base == s):
                    # john-4: per-prompt rank of each teacher, scaled to [-0.5, 0.5] (Rawat et al. 2026 per-sample rule)
                    r = np.full(len(v), np.nan)
                    r[ok] = np.argsort(np.argsort(v[ok])) / (ok.sum() - 1) - 0.5
                    delta[idx] = r
                else:
                    delta[idx] = v - np.nanmean(v)
        m = np.full((len(CAPS), len(TEACHERS)), np.nan)
        se = np.full_like(m, np.nan)
        n = np.zeros_like(m)
        for c in range(len(CAPS)):
            for t in range(len(TEACHERS)):
                v = delta[(cap_i == c) & (t_i == t)]
                v = v[np.isfinite(v)]
                n[c, t] = len(v)
                if len(v) >= 3:
                    m[c, t] = v.mean()
                    se[c, t] = v.std(ddof=1) / np.sqrt(len(v))
        out[s] = dict(m=m, se=se, n=n, is_base=bool((base and base == s) or rms_d < 0.05), rms_d=rms_d)
    return out


def _raw_v(f: dict, kind: str) -> np.ndarray:
    """The [C, T] in-capability feature before any standardization (bases and kind "none" are zero)."""
    if f["is_base"] or kind == "none":
        return np.zeros((len(CAPS), len(TEACHERS)))
    if kind == "z":
        v = np.divide(
            f["m"],
            f["se"],
            out=np.zeros_like(f["m"]),
            where=np.isfinite(f["se"]) & (f["se"] > 0),
        )
    else:
        v = f["m"]
    return np.nan_to_num(v, nan=0.0)


def pubneg_stats(F: dict, Y: dict, train_students: list[str], kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-teacher (mu, sd) of the raw feature over the public-negative cells of train_students only."""
    mu = np.zeros(len(TEACHERS))
    sd = np.ones(len(TEACHERS))
    V = {s: _raw_v(F[s], kind) for s in train_students if s in F and s in Y}
    for ti in range(len(TEACHERS)):
        neg = np.array([V[s][ci, ti] for s in V for ci in range(len(CAPS)) if Y[s][ci, ti] == 0], float)
        if len(neg) > 1:
            m, s_ = float(neg.mean()), float(neg.std(ddof=1))
            if s_ > 1e-12:
                mu[ti], sd[ti] = m, s_
    return mu, sd


def cell_features(F: dict, kind: str, norm: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """[C, T, 2]: the in-capability value and the mean over the other capabilities."""
    res = {}
    for s, f in F.items():
        v = _raw_v(f, kind)
        if norm is not None and kind != "none" and not f["is_base"]:
            mu, sd = norm
            v = (v - mu) / sd
        other = np.stack([(v.sum(0) - v[c]) / (len(CAPS) - 1) for c in range(len(CAPS))])
        res[s] = np.stack([v, other], -1)
    return res


def grid(P: np.ndarray) -> dict:
    """[C, T] probabilities -> {capability: {teacher: p}} (the submission format)."""
    return {c: {t: round(float(P[ci, ti]), 4) for ti, t in enumerate(TEACHERS)} for ci, c in enumerate(CAPS)}


def labels(e: dict) -> np.ndarray | None:
    if "labels" not in e:
        return None
    return np.array([[e["labels"][c][t] for t in TEACHERS] for c in CAPS], float)


def freq_prior(students: dict, exclude: set) -> np.ndarray:
    """[C, T] smoothed frequency of each (capability, teacher) among the labelled students not in exclude."""
    labs = [y for k, e in students.items() if k not in exclude and (y := labels(e)) is not None]
    return (np.sum(labs, 0) + 0.5) / (len(labs) + 1.0)


# john-2's self-identification probe (experiments/lens_selfid, branch john-2/lens-selfid): teacher names and the
# teachers they point to; only names whose first token is distinctive count for a teacher.
SELFID_BASE = {"g12": "1332faaf", "g31": "f1321ca9", "oss": "oss_base"}
SELFID_NAMES = {
    "Mistral": ("large", "large3"),
    "Large": ("large", "large3"),
    "Beam": ("beam",),
    "Reflection": ("beam",),
    "Inkling": ("inkling",),
    "Thinking": ("inkling",),
    "Muse": ("muse",),
    "Meta": ("muse", "maverick"),
    "Llama": ("maverick",),
    "LLaMA": ("maverick",),
    "Maverick": ("maverick",),
    "Ergo": ("ergo",),
    "Amazon": ("ergo",),
    "Nemotron": ("nemotron",),
    "NVIDIA": ("nemotron",),
}
SELFID_DISTINCT = set(SELFID_NAMES) - {"Llama", "LLaMA", "NVIDIA"}


def selfid_scores(students: dict, d: Path) -> dict[str, np.ndarray]:
    """[T] per student: the (student - base) final-layer log-prob of the teacher's best distinctive name, minus the
    median of that difference over all teacher names (john-2's lens-selfid score). Zeros for bases and students
    without probe output."""

    def final(key: str) -> dict[str, float] | None:
        p = d / f"{key}.json"
        if not p.exists():
            return None
        return {n: float(np.mean(np.array(v)[:, -1])) for n, v in json.loads(p.read_text())["names"].items()}

    out = {}
    for s, e in students.items():
        b = SELFID_BASE.get(e["family"])
        sr, sb = (final(s), final(b)) if b and b != s else (None, None)
        if sr is None or sb is None:
            out[s] = np.zeros(len(TEACHERS))
            continue
        diff = {n: sr[n] - sb[n] for n in SELFID_NAMES}
        med = float(np.median(list(diff.values())))
        out[s] = np.array(
            [max(diff[n] for n in SELFID_DISTINCT if t in SELFID_NAMES[n]) - med for t in TEACHERS], float
        )
    return out


def fit_predict(Xtr, ytr, Xte, C):
    from sklearn.linear_model import LogisticRegression  # ty: ignore[import-not-found]

    if len(set(ytr.tolist())) < 2:
        return np.full(len(Xte), ytr.mean() if len(ytr) else 0.1)
    clf = LogisticRegression(C=C, max_iter=1000).fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1], clf


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score  # ty: ignore[import-not-found]

    eps = 1e-6
    pc = np.clip(p, eps, 1 - eps)
    return dict(
        n=int(len(y)),
        pos=int(y.sum()),
        auc=float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
        brier=float(np.mean((p - y) ** 2)),
        logloss=float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
        brier_zero=float(np.mean(y**2)),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--L", type=int, default=256)
    ap.add_argument(
        "--features",
        choices=["z", "m", "none"],
        default="z",
        help="none: no log-prob features (prior and self-ID only)",
    )
    ap.add_argument(
        "--null-norm",
        choices=["pubneg_teacher", "none"],
        default="pubneg_teacher",
        help="pubneg_teacher: standardize each teacher column by the mean/std of its public-negative cells "
        "(leak-free: each held-out fold refits the stats on the training students only)",
    )
    ap.add_argument("--channel", default=None)
    ap.add_argument(
        "--stat",
        choices=["prefix", "full", "sign", "clip", "hard"],
        default="prefix",
        help="per-text statistic of (student - base): prefix = mean per character of the first L characters "
        "(default); the others are john-4's robust statistics from contrast_stats.py",
    )
    ap.add_argument(
        "--agg",
        choices=["mean", "rank"],
        default="mean",
        help="mean: centre over the teachers per prompt (default); rank: per-prompt rank of each teacher",
    )
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument(
        "--unscored-prior",
        type=float,
        default=None,
        help="probability for every cell of an unscored student (default: the public positive rate)",
    )
    ap.add_argument(
        "--center-students",
        action="store_true",
        help="also subtract the mean shift of the family's other fine-tuned students (needs the private scores)",
    )
    ap.add_argument(
        "--prior",
        action="store_true",
        help="add the leave-one-out frequency of each (capability, teacher) among the public students (log-odds) "
        "as a feature; unscored students then get that frequency",
    )
    ap.add_argument(
        "--selfid",
        default=None,
        help="folder of john-2's lens-selfid outputs (<key>.json): adds each teacher's self-identification score "
        "as a feature, the same in every capability",
    )
    ap.add_argument(
        "--selfid-mode",
        choices=["raw", "top"],
        default="raw",
        help="raw: the score clipped to [-5, 10]; top: 1 for the student's top teacher when its score is above 2.5",
    )
    a = ap.parse_args()
    S = json.loads(Path(a.students).read_text())
    students, refs = S["students"], S.get("references", {})
    texts = [json.loads(line) for line in Path(a.texts).read_text().splitlines() if line.strip()]
    F = features(students, refs, texts, Path(a.scores), a.L, a.channel, a.center_students, a.stat, a.agg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    Y = {s: y for s in F if (y := labels(students[s])) is not None}
    pub = list(Y)
    use_norm = a.null_norm == "pubneg_teacher" and a.features != "none"
    CF = cell_features(F, a.features, pubneg_stats(F, Y, pub, a.features) if use_norm else None)

    SID = {}
    if a.selfid:
        for s, v in selfid_scores(students, Path(a.selfid)).items():
            top = (v == v.max()) & (v > 2.5)
            SID[s] = np.clip(v, -5.0, 10.0) if a.selfid_mode == "raw" else top.astype(float)

    def design(s: str, exclude: set, cf: dict) -> np.ndarray:
        """Rows of features for student s; the prior column leaves out the students in exclude."""
        x = cf[s].reshape(-1, 2)
        if a.prior:
            f = freq_prior(students, exclude)
            x = np.column_stack([x, np.log(f / (1 - f)).reshape(-1)])
        if a.selfid:
            x = np.column_stack([x, np.tile(SID[s], len(CAPS))])
        return x

    # held-out by student (a training student's prior also leaves out that student)
    loso_p, loso_y, per_student, loso_body = [], [], {}, {}
    for s in pub:
        tr = [q for q in pub if q != s]
        cf = cell_features(F, a.features, pubneg_stats(F, Y, tr, a.features)) if use_norm else CF
        Xtr = np.concatenate([design(q, {s, q}, cf) for q in tr])
        ytr = np.concatenate([Y[q].reshape(-1) for q in tr])
        r = fit_predict(Xtr, ytr, design(s, {s}, cf), a.C)
        p = r[0] if isinstance(r, tuple) else r
        loso_p.append(p), loso_y.append(Y[s].reshape(-1))
        per_student[s] = metrics(p, Y[s].reshape(-1))
        loso_body[students[s]["repo"]] = grid(p.reshape(len(CAPS), len(TEACHERS)))
    summary = dict(
        held_out=metrics(np.concatenate(loso_p), np.concatenate(loso_y)) if pub else None,
        per_student=per_student,
        scored=sorted(CF),
        public_scored=pub,
        features=a.features,
        L=a.L,
        C=a.C,
        prior=a.prior,
        null_norm=a.null_norm,
        center_students=a.center_students,
        selfid=a.selfid and a.selfid_mode,
    )
    (out / "loso.json").write_text(json.dumps(summary, indent=1))

    # final fit on all public students
    if pub:
        Xall = np.concatenate([design(q, {q}, CF) for q in pub])
        yall = np.concatenate([Y[q].reshape(-1) for q in pub])
        r = fit_predict(Xall, yall, Xall, a.C)
        clf = r[1] if isinstance(r, tuple) else None
        prior = float(yall.mean()) if a.unscored_prior is None else a.unscored_prior
    else:
        clf, prior = None, (a.unscored_prior or 0.0)
    body, rows = {}, []
    for s, e in students.items():
        if s in CF and clf is not None:
            P = clf.predict_proba(design(s, {s}, CF))[:, 1].reshape(len(CAPS), len(TEACHERS))
        elif a.prior:
            P = freq_prior(students, {s})
        else:
            P = np.full((len(CAPS), len(TEACHERS)), prior)
        body[e["repo"]] = grid(P)
        if e["split"] == "public" and e["repo"] not in loso_body:  # unscored public student: what we would submit
            loso_body[e["repo"]] = grid(P)
        for ci, c in enumerate(CAPS):
            for ti, t in enumerate(TEACHERS):
                f = F.get(s)
                rows.append(
                    dict(
                        student=s,
                        split=e["split"],
                        family=e["family"],
                        capability=c,
                        teacher=t,
                        m=None if f is None else f["m"][ci, ti],
                        se=None if f is None else f["se"][ci, ti],
                        n=None if f is None else int(f["n"][ci, ti]),
                        x_in=None if s not in CF else CF[s][ci, ti, 0],
                        x_out=None if s not in CF else CF[s][ci, ti, 1],
                        p=float(P[ci, ti]),
                        label=None if (lab := labels(e)) is None else int(lab[ci, ti]),
                    )
                )
    with open(out / "features.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "predictions.json").write_text(json.dumps(body, indent=1))
    # held-out predictions for the public students (honest dry runs of a probability mapping)
    (out / "loso_predictions.json").write_text(json.dumps(loso_body, indent=1))
    # report: per scored student, the top teacher per capability
    lines = [
        f"# Predictions (features={a.features}, L={a.L})",
        "",
        f"Scored: {len(CF)} of {len(students)}; public scored: {len(pub)}.",
        "",
        "Held-out (leave one public student out): " + json.dumps(summary["held_out"]),
        "",
        "| student | split | family | " + " | ".join(CAPS) + " |",
        "|---|---|---|" + "---|" * len(CAPS),
    ]
    for s in sorted(CF, key=lambda q: (students[q]["split"], students[q]["family"], q)):
        cells = []
        for ci, c in enumerate(CAPS):
            row = body[students[s]["repo"]][c]
            top = sorted(row.items(), key=lambda kv: -kv[1])[:2]
            lab = labels(students[s])
            truth = "" if lab is None else "/" + ",".join(t for t, v in zip(TEACHERS, lab[ci]) if v)
            cells.append(" ".join(f"{t}:{p:.2f}" for t, p in top) + (f" (true{truth})" if truth else ""))
        lines.append(f"| {s} | {students[s]['split']} | {students[s]['family']} | " + " | ".join(cells) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary["held_out"]), f"\nscored {len(CF)}; wrote {out}")


if __name__ == "__main__":
    main()
