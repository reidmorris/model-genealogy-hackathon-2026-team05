"""Day-of experiments on a recipe-group holdout (reid-1). CPU only; dry runs are free.

  python challenge/experiments2.py --students challenge/students.json --texts challenge/texts_sys.jsonl \
      --scores <answer scores> --selfid <lens_probe outputs> --out <dir> [--trace-texts T --trace-scores D]

Holdout: each recipe group of scored public students is predicted by a model fitted without it (the gpt-oss pair
397bf0/5ea7dc shares a recipe and is held out together; every other public student is its own group). The main
metric is the mean dry-run score of the 6 scored distilled public students; fe289b (unscored) is reported apart.

Axes:
  features   base subtraction (own base, or none) x within-student centring (over teachers per prompt, or none)
  prior      frequency among all labelled public students, or among the fine-tuned (non-base) ones only
  training   all scored public students, or the fine-tuned ones only
  model      cell: one logistic regression over cells
             two:  P(teacher present) from teacher-level features x P(capability | present) from frequencies
  extras     self-ID (john-2's lens_probe score: top teacher above 2.5), reasoning-trace features
  isolated   features from each student alone, as the organizers' rule for the no-reference award requires (henry,
             22:04 UTC: no base, no other student, only models you derive from that student): reference-free
             answers and traces, and self-ID from the student's own self prompts (minus john-2's neutral prompts)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from predict import CAPS, TEACHERS, labels, load_scores, selfid_scores  # noqa: E402
from probe_scoring import dry_run  # noqa: E402

C, T = len(CAPS), len(TEACHERS)
RECIPE_GROUPS = [["397bf05a", "5ea7dcfd"]]  # public students that share a recipe (identical keys, closest weights)


def load_span(path: Path, start: int, L: int) -> dict[str, float]:
    """Per text: mean log-prob per character of the tokens ending in (start, L]. lawrence-4 found that reasoning
    traces open with boilerplate, so characters 128-1024 carry more teacher signal than 0-1024. With start=0 this
    equals predict.load_scores."""
    z = np.load(path)
    uid, lp, ends, off = z["uid"], z["lp"], z["ends"], z["off"]
    out = {}
    for i, u in enumerate(uid):
        lt, e = lp[off[i] : off[i + 1]], np.maximum.accumulate(ends[off[i] : off[i + 1]])
        if len(lt) == 0:
            out[str(u)] = np.nan
            continue
        k = min(int(np.searchsorted(e, min(L, int(e[-1])))), len(e) - 1)
        j = int(np.searchsorted(e, start, side="right"))
        lo = int(e[j - 1]) if j > 0 else 0
        out[str(u)] = float(lt[j : k + 1].sum() / (int(e[k]) - lo)) if j <= k and e[k] > lo else np.nan
    return out


def cell_stats(
    students: dict,
    refs: dict,
    texts: list[dict],
    scores_dir: Path | list[Path],
    L: int,
    base: bool,
    centre: bool,
    famadj: bool = False,
    stat: str = "prefix",
    agg: str = "mean",
    start: int = 0,
):
    """{s: (m [C,T], se [C,T])}: per-character log-prob of the first L characters, minus the own base's (base=True;
    a family without a scored base uses its mean), centred over the teachers answering each prompt (centre=True).
    famadj: also subtract the median shift of every fine-tuned student of the family (public and private, no labels).
    stat: a robust per-text statistic of (student - base) from john-4's contrast_stats.py instead of the prefix mean.
    agg: "rank" replaces centring by each teacher's per-prompt rank, scaled to [-0.5, 0.5] (john-4).
    start: score characters (start, L] instead of the first L (prefix stat only).
    scores_dir may be a list of folders; each model's file is taken from the first folder that has it."""
    uids = [t["uid"] for t in texts]
    dirs = scores_dir if isinstance(scores_dir, list) else [scores_dir]
    X = {}
    for key in list(students) + list(refs):
        f = next((d / f"{key}.npz" for d in dirs if (d / f"{key}.npz").exists()), None)
        if f is not None:
            sc = load_span(f, start, L) if start else load_scores(f, L)
            X[key] = np.array([sc.get(u, np.nan) for u in uids])
    D = {}
    if stat != "prefix":
        from contrast_stats import STATS, per_text  # john-4

        assert len(dirs) == 1, "john-4's statistics read one scores folder"
        for s, e in students.items():
            b = e.get("base")
            if s in X and b and b in X and b != s:
                D[s] = per_text(dirs[0] / f"{s}.npz", dirs[0] / f"{b}.npz", uids)[:, STATS.index(stat)]
    cap_i = np.array([CAPS.index(t["domain"]) for t in texts])
    t_i = np.array([TEACHERS.index(t["cand"]) for t in texts])
    by_p: dict[str, list[int]] = {}
    for i, t in enumerate(texts):
        by_p.setdefault(t["prompt_id"], []).append(i)
    fam: dict[str, list[str]] = {}
    for s, e in students.items():
        fam.setdefault(e["family"], []).append(s)

    def shift(s: str) -> np.ndarray:
        e, b = students[s], students[s].get("base")
        if s in D:
            return D[s]
        if not base:
            return X[s].copy()
        if base == "peers":
            peers = [p for p in fam[e["family"]] if p in X and students[p].get("base") != p]
            return X[s] - np.nanmedian(np.stack([X[p] for p in peers]), 0)
        if b and b in X:
            return X[s] - X[b]
        peers = [p for p in fam[e["family"]] if p in X]
        return X[s] - np.nanmedian(np.stack([X[p] for p in peers]), 0) if len(peers) > 1 else np.full(len(uids), np.nan)

    fam_med = {}
    if famadj:
        for f, members in fam.items():
            ft = [p for p in members if p in X and students[p].get("base") != p]
            if len(ft) >= 3:
                fam_med[f] = np.nanmedian(np.stack([shift(p) for p in ft]), 0)
    out = {}
    for s, e in students.items():
        if s not in X:
            continue
        d = shift(s)
        if famadj and e.get("base") != s and e["family"] in fam_med:
            d = d - fam_med[e["family"]]
        if agg == "rank" and e.get("base") != s:
            delta = np.full(len(uids), np.nan)
            for idx in by_p.values():
                v = d[idx]
                ok = np.isfinite(v)
                if ok.sum() >= 2:
                    r = np.full(len(v), np.nan)
                    r[ok] = np.argsort(np.argsort(v[ok])) / (ok.sum() - 1) - 0.5
                    delta[idx] = r
        elif centre:
            delta = np.full(len(uids), np.nan)
            for idx in by_p.values():
                v = d[idx]
                if np.isfinite(v).sum() >= 2:
                    delta[idx] = v - np.nanmean(v)
        else:
            delta = d
        m, se = np.full((C, T), np.nan), np.full((C, T), np.nan)
        for c in range(C):
            for t in range(T):
                v = delta[(cap_i == c) & (t_i == t)]
                v = v[np.isfinite(v)]
                if len(v) >= 3:
                    m[c, t], se[c, t] = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        out[s] = (m, se)
    return out


def zfeat(stats: dict) -> dict[str, np.ndarray]:
    """[C, T, 2]: z in the capability and its mean over the other capabilities."""
    res = {}
    for s, (m, se) in stats.items():
        z = np.nan_to_num(np.where(se > 0, m / np.where(se > 0, se, 1.0), 0.0), nan=0.0)
        other = np.stack([(z.sum(0) - z[c]) / (C - 1) for c in range(C)])
        res[s] = np.stack([z, other], -1)
    return res


def lab(e: dict) -> np.ndarray:
    """The answer key of a labelled student."""
    y = labels(e)
    assert y is not None, e.get("repo")
    return y


def freq(students: dict, exclude: set, finetuned_only: bool) -> np.ndarray:
    labs = [
        y
        for k, e in students.items()
        if k not in exclude and (y := labels(e)) is not None and not (finetuned_only and e.get("base") == k)
    ]
    return (np.sum(labs, 0) + 0.5) / (len(labs) + 1.0)


def presence_prior(students: dict, exclude: set, finetuned_only: bool) -> np.ndarray:
    labs = [
        y.max(0)
        for k, e in students.items()
        if k not in exclude and (y := labels(e)) is not None and not (finetuned_only and e.get("base") == k)
    ]
    return (np.sum(labs, 0) + 0.5) / (len(labs) + 1.0)


def cap_given_presence(students: dict, exclude: set, a: float = 2.0) -> np.ndarray:
    """[C, T]: among fine-tuned labelled students with teacher t, the share with t in capability c, shrunk towards
    the pooled share over teachers."""
    k = np.zeros((C, T))
    n = np.zeros(T)
    for s, e in students.items():
        if s in exclude or (y := labels(e)) is None or e.get("base") == s:
            continue
        pres = y.max(0)
        k += y
        n += pres
    pooled = k.sum(1) / max(n.sum(), 1.0)  # [C]
    return (k + a * pooled[:, None]) / (n + a)[None, :]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit(X, y, C_=1.0):
    from sklearn.linear_model import LogisticRegression  # ty: ignore[import-not-found]
    from sklearn.preprocessing import StandardScaler  # ty: ignore[import-not-found]

    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C_, max_iter=2000).fit(sc.transform(X), y)
    return lambda Z: clf.predict_proba(sc.transform(Z))[:, 1]


def fk(base=True, centre=True, famadj=False, stat="prefix", agg="mean", start=0) -> tuple:
    """Feature settings: base is True (own base), False (reference-free) or "peers" (family median)."""
    return (base, centre, famadj, stat, agg, start)


class Variant:
    def __init__(self, name, feats, prior_ft, train_ft, model, sid, trace=None, ans=True, sid_src="base", prior=True):
        self.name, self.feats, self.prior_ft, self.train_ft = name, feats, prior_ft, train_ft
        self.model, self.sid, self.trace, self.ans = model, sid, trace, ans
        self.sid_src, self.prior = sid_src, prior  # which self-ID (main's SIDS key); frequency-prior column or not


def selfid_isolated(students: dict, d_self: Path, d_neutral: Path | None = None) -> dict[str, np.ndarray]:
    """[T] per student from the student alone (no base, no other student): the final-layer log-prob of each teacher
    name under the self prompts, minus its log-prob under john-2's neutral prompts ("a popular AI model") when
    d_neutral is given; per teacher, its best distinctive name minus the median over all names (as selfid_scores).
    Zeros for students without probe output."""
    from predict import SELFID_DISTINCT, SELFID_NAMES

    def final(d: Path, key: str) -> dict[str, float] | None:
        p = d / f"{key}.json"
        if not p.exists():
            return None
        return {n: float(np.mean(np.array(v)[:, -1])) for n, v in json.loads(p.read_text())["names"].items()}

    out = {}
    for s in students:
        sr = final(d_self, s)
        nr = final(d_neutral, s) if d_neutral is not None else None
        if sr is None or (d_neutral is not None and nr is None):
            out[s] = np.zeros(T)
            continue
        diff = {n: sr[n] - (nr[n] if nr is not None else 0.0) for n in SELFID_NAMES}
        med = float(np.median(list(diff.values())))
        out[s] = np.array([max(diff[n] for n in SELFID_DISTINCT if t in SELFID_NAMES[n]) - med for t in TEACHERS])
    return out


def group_of(s: str, scored_public: list[str]) -> set:
    for g in RECIPE_GROUPS:
        if s in g:
            return {q for q in g if q in scored_public} | {s}
    return {s}


def predict_variant(v: Variant, st: dict, F: dict, SID: dict, TR: dict | None, train: list[str], exclude: set):
    """Fit on `train` (prior columns leave out `exclude` and each training student's own group); return a
    predictor s -> [C, T] probabilities."""
    pub = [q for q in st if st[q]["split"] == "public" and q in F]

    def cell_rows(s, excl):
        cols = [F[s].reshape(-1, 2)] if v.ans else []
        if TR is not None:
            cols.append(TR.get(s, np.zeros((C, T, 2))).reshape(-1, 2))
        if v.sid:
            cols.append(np.tile(SID[s], C)[:, None])
        if v.prior:
            cols.append(logit(freq(st, excl, v.prior_ft)).reshape(-1, 1))
        return np.concatenate(cols, 1)

    def teacher_rows(s, excl):
        cols = [F[s][..., 0].mean(0)[:, None], F[s][..., 0].max(0)[:, None]]
        if TR is not None:
            tr = TR.get(s, np.zeros((C, T, 2)))
            cols += [tr[..., 0].mean(0)[:, None], tr[..., 0].max(0)[:, None]]
        if v.sid:
            cols.append(SID[s][:, None])
        cols.append(logit(presence_prior(st, excl, v.prior_ft))[:, None])
        return np.concatenate(cols, 1)

    if v.model == "prior":
        P = freq(st, exclude, v.prior_ft)
        return lambda s: P
    if v.model == "priortwo":
        P = presence_prior(st, exclude, v.prior_ft)[None, :] * cap_given_presence(st, exclude)
        return lambda s: P
    if v.model == "cell":
        X = np.concatenate([cell_rows(q, exclude | group_of(q, pub)) for q in train])
        y = np.concatenate([lab(st[q]).reshape(-1) for q in train])
        f = fit(X, y)
        return lambda s: f(cell_rows(s, exclude)).reshape(C, T)
    X = np.concatenate([teacher_rows(q, exclude | group_of(q, pub)) for q in train])
    y = np.concatenate([lab(st[q]).max(0) for q in train])
    f = fit(X, y)
    if v.model == "two":
        q_ct = cap_given_presence(st, exclude)
        return lambda s: f(teacher_rows(s, exclude))[None, :] * q_ct

    # two2: P(capability | teacher present) from the cell features, fitted on the present teachers' cells only
    def cap_rows(s, excl):
        cols = [F[s].reshape(-1, 2)]
        if TR is not None:
            cols.append(TR.get(s, np.zeros((C, T, 2))).reshape(-1, 2))
        cols.append(logit(cap_given_presence(st, excl)).reshape(-1, 1))
        return np.concatenate(cols, 1)

    Xc, yc = [], []
    for q in train:
        Y = lab(st[q])
        pres = np.tile(Y.max(0) > 0, C)
        Xc.append(cap_rows(q, exclude | group_of(q, pub))[pres])
        yc.append(Y.reshape(-1)[pres])
    g = fit(np.concatenate(Xc), np.concatenate(yc))
    return lambda s: f(teacher_rows(s, exclude))[None, :] * g(cap_rows(s, exclude)).reshape(C, T)


def soften(P, k=0.6):
    return 1 / (1 + np.exp(-k * logit(P)))


def grid(P):
    return {c: {t: round(float(P[ci, ti]), 4) for ti, t in enumerate(TEACHERS)} for ci, c in enumerate(CAPS)}


def auc_brier(P, Y):
    from sklearn.metrics import roc_auc_score  # ty: ignore[import-not-found]

    p, y = np.concatenate([x.ravel() for x in P]), np.concatenate([x.ravel() for x in Y])
    return float(roc_auc_score(y, p)), float(np.mean((p - y) ** 2))


def variant_sets(have_traces: bool, have_john4: bool) -> dict[str, list[Variant]]:
    b0, nb, bnc, nbnc = fk(), fk(base=False), fk(centre=False), fk(base=False, centre=False)
    sets = {
        "exp345": [
            # frequency priors alone: all labelled public students, fine-tuned only, presence x capability
            Variant("prior-all", b0, False, False, "prior", False),
            Variant("prior-ft", b0, True, False, "prior", False),
            Variant("prior-two", b0, True, False, "priortwo", False),
            # protocol baseline: the candidate's settings under the group holdout
            Variant("cand", b0, False, False, "cell", True),
            Variant("cand-nosid", b0, False, False, "cell", False),
            # exp 5: prior and training set conditional on fine-tuning
            Variant("ftprior", b0, True, False, "cell", True),
            Variant("ftprior-fttrain", b0, True, True, "cell", True),
            Variant("ftprior-fttrain-nosid", b0, True, True, "cell", False),
            # exp 3: base subtraction x within-student centring (fine-tuned prior and training)
            Variant("nobase-centre", nb, True, True, "cell", True),
            Variant("base-nocentre", bnc, True, True, "cell", True),
            Variant("nobase-nocentre", nbnc, True, True, "cell", True),
            Variant("nobase-centre-nosid", nb, True, True, "cell", False),
            Variant("base-nocentre-nosid", bnc, True, True, "cell", False),
            Variant("nobase-nocentre-nosid", nbnc, True, True, "cell", False),
            # exp 4: teacher presence, then capability given presence (from frequencies)
            Variant("two", b0, True, True, "two", True),
            Variant("two-nosid", b0, True, True, "two", False),
            Variant("two-nobase", nb, True, True, "two", True),
        ],
        # exp 4, second form: capability given presence from the cell features
        "two2": [
            Variant("two2", b0, True, True, "two2", True),
            Variant("two2-nosid", b0, True, True, "two2", False),
            Variant("two2-nobase", nb, True, True, "two2", True),
        ],
        # Apertus has no base and no self-ID: reference-free or family-median features, under a family holdout
        "family": [
            Variant("prior-all", b0, False, False, "prior", False),
            Variant("prior-ft", b0, True, False, "prior", False),
            Variant("base-centre-nosid", b0, True, True, "cell", False),
            Variant("nobase-centre-nosid", nb, True, True, "cell", False),
            Variant("nobase-nocentre-nosid", nbnc, True, True, "cell", False),
            Variant("peers-centre-nosid", fk(base="peers"), True, True, "cell", False),
        ],
    }
    if have_traces:
        tb, tf, tn = fk(), fk(famadj=True), fk(base=False)
        sets["trace"] = [
            # answers + self-ID (the matched baseline is ftprior-fttrain), plus traces
            Variant("tr-base", b0, True, True, "cell", True, trace=tb),
            Variant("tr-fam", b0, True, True, "cell", True, trace=tf),
            Variant("tr-nobase", b0, True, True, "cell", True, trace=tn),
            Variant("tr-base-nosid", b0, True, True, "cell", False, trace=tb),
            Variant("tr-fam-nosid", b0, True, True, "cell", False, trace=tf),
            Variant("tr-nobase-nosid", b0, True, True, "cell", False, trace=tn),
            # traces instead of answers
            Variant("tronly-base", b0, True, True, "cell", True, trace=tb, ans=False),
            Variant("tronly-fam", b0, True, True, "cell", True, trace=tf, ans=False),
            Variant("tronly-base-nosid", b0, True, True, "cell", False, trace=tb, ans=False),
            Variant("tronly-fam-nosid", b0, True, True, "cell", False, trace=tf, ans=False),
        ]
    if have_traces:
        # Apertus-feasible (no base, no self-ID), for the family holdout
        sets["famcombo"] = [
            Variant("nobase-centre-trn-nosid", nb, True, True, "cell", False, trace=fk(base=False)),
            Variant("nobase-rank-nosid", fk(base=False, agg="rank"), True, True, "cell", False),
        ]
    if have_traces:
        # each student alone (the no-reference award's rule): reference-free answers + traces, fine-tuned prior;
        # self-ID from the student's own prompts as the top teacher (-top) or a z-score over teachers (-z)
        tn = fk(base=False)
        sets["isolated"] = [
            Variant("iso-nosid", nb, True, True, "cell", False, trace=tn),
            Variant("iso-rank-nosid", fk(base=False, agg="rank"), True, True, "cell", False, trace=tn),
            Variant("iso-self-top", nb, True, True, "cell", True, trace=tn, sid_src="self-top"),
            Variant("iso-self-z", nb, True, True, "cell", True, trace=tn, sid_src="self-z"),
            Variant("iso-neutral-top", nb, True, True, "cell", True, trace=tn, sid_src="neutral-top"),
            Variant("iso-neutral-z", nb, True, True, "cell", True, trace=tn, sid_src="neutral-z"),
            # the prior's role: over all labelled public students (bases included), or no prior column at all
            Variant("iso-allprior", nb, False, False, "cell", False, trace=tn),
            Variant("iso-noprior", nb, True, True, "cell", False, trace=tn, prior=False),
            # lawrence-4's trace span: characters 128-1024, skipping the boilerplate opening
            Variant("iso-nosid-t128", nb, True, True, "cell", False, trace=fk(base=False, start=128)),
            Variant("iso-self-z-t128", nb, True, True, "cell", True, trace=fk(base=False, start=128), sid_src="self-z"),
        ]
    if have_traces and have_john4:
        cr = fk(stat="clip", agg="rank")
        # the two gains found under the group holdout, together
        sets["combo"] = [
            Variant("j4cr-trn", cr, False, False, "cell", True, trace=fk(base=False)),
            Variant("j4cr-ft-trn", cr, True, True, "cell", True, trace=fk(base=False)),
            Variant("j4cr-trcr", cr, False, False, "cell", True, trace=cr),
        ]
    if have_john4:
        cr = fk(stat="clip", agg="rank")
        sets["john4"] = [
            Variant("j4-clip-rank", cr, False, False, "cell", True),
            Variant("j4-clip-rank-ft", cr, True, True, "cell", True),
            Variant("j4-clip-rank-ft-nosid", cr, True, True, "cell", False),
        ]
    return sets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--selfid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--L", type=int, default=1024)
    ap.add_argument("--trace-texts", default=None)
    ap.add_argument("--trace-scores", default=None)
    ap.add_argument("--john4", default=None, help="folder with john-4's contrast_stats.py")
    ap.add_argument("--selfid-neutral", default=None, help="john-2's neutral-prompt lens_probe outputs (isolated set)")
    ap.add_argument(
        "--sets",
        default="exp345",
        help="comma-separated: exp345, two2, family, trace, famcombo, combo, isolated, john4",
    )
    ap.add_argument("--holdout", choices=["group", "family"], default="group")
    ap.add_argument("--only", default=None, help="comma-separated variant names")
    ap.add_argument("--no-dry-run", action="store_true")
    a = ap.parse_args()
    if a.john4:
        sys.path.insert(0, a.john4)
    S = json.loads(Path(a.students).read_text())
    st, refs = S["students"], S.get("references", {})
    texts = [json.loads(x) for x in Path(a.texts).read_text().splitlines() if x.strip()]
    tt = None
    if a.trace_texts and a.trace_scores:
        tt = [json.loads(x) for x in Path(a.trace_texts).read_text().splitlines() if x.strip()]
    sid_raw = selfid_scores(st, Path(a.selfid))
    SIDS = {"base": {s: ((v == v.max()) & (v > 2.5)).astype(float) for s, v in sid_raw.items()}}
    iso = {"self": selfid_isolated(st, Path(a.selfid))}
    if a.selfid_neutral:
        iso["neutral"] = selfid_isolated(st, Path(a.selfid), Path(a.selfid_neutral))
    for k, raw in iso.items():
        SIDS[f"{k}-top"] = {s: (v == v.max()).astype(float) if v.any() else v for s, v in raw.items()}
        SIDS[f"{k}-z"] = {s: (v - v.mean()) / v.std() if v.any() else v for s, v in raw.items()}
    cache: dict = {}

    def feats(kind: str, key: tuple) -> dict:
        if (kind, key) not in cache:
            tx, sd = (texts, a.scores) if kind == "ans" else (tt, a.trace_scores)
            assert tx is not None and sd is not None, "trace variants need --trace-texts and --trace-scores"
            cache[(kind, key)] = zfeat(cell_stats(st, refs, tx, Path(sd), a.L, *key))
        return cache[(kind, key)]

    sets = variant_sets(tt is not None, a.john4 is not None)
    V = [v for name in a.sets.split(",") for v in sets[name]]
    if a.only:
        keep = set(a.only.split(","))
        V = [v for v in V if v.name in keep]

    pub_scored = [s for s, e in st.items() if e["split"] == "public" and s in feats("ans", fk())]
    distilled = [s for s in pub_scored if st[s].get("base") != s]
    unscored_pub = [s for s, e in st.items() if e["split"] == "public" and s not in pub_scored]
    groups, seen = [], set()
    for s in pub_scored:
        if s in seen:
            continue
        if a.holdout == "family":
            g = sorted(q for q in pub_scored if st[q]["family"] == st[s]["family"])
        else:
            g = sorted(group_of(s, pub_scored))
        groups.append(g)
        seen |= set(g)
    out = Path(a.out)
    (out / "held").mkdir(parents=True, exist_ok=True)
    log = open(out / "results.jsonl", "a")
    for v in V:
        F = feats("ans", v.feats)
        TR = feats("trace", v.trace) if v.trace is not None else None
        held = {}
        for g in groups:
            train = [q for q in pub_scored if q not in g and not (v.train_ft and st[q].get("base") == q)]
            pred = predict_variant(v, st, F, SIDS[v.sid_src], TR, train, set(g))
            for s in g:
                held[s] = pred(s)
        for s in unscored_pub:
            held[s] = freq(st, {s}, v.prior_ft)
        (out / "held" / f"{v.name}.json").write_text(json.dumps({s: P.tolist() for s, P in held.items()}))
        auc, brier = auc_brier([held[s] for s in distilled], [lab(st[s]) for s in distilled])
        res = dict(variant=v.name, holdout=a.holdout, auc_distilled=round(auc, 3), brier_distilled=round(brier, 4))
        if not a.no_dry_run:
            for mname, fmap in (("raw", lambda P: P), ("soft", soften)):
                body = {st[s]["repo"]: grid(np.clip(fmap(P), 0, 1)) for s, P in held.items()}
                r = dry_run(body)
                per = {k.split("/")[1][:8]: x for k, x in (r.get("public_student_scores") or {}).items()}
                if not per:
                    res[mname] = r
                    continue
                res[f"{mname}_distilled"] = round(float(np.mean([per[s] for s in distilled])), 2)
                res[f"{mname}_all9"] = round(float(np.mean(list(per.values()))), 2)
                res[f"{mname}_fe289b"] = round(per.get("fe289b95", float("nan")), 2)
                res[f"{mname}_per"] = {s[:6]: round(per[s], 1) for s in distilled}
                time.sleep(1.0)
        log.write(json.dumps(dict(res, ts=time.time())) + "\n")
        log.flush()
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
