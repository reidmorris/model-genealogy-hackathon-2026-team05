"""Can the second-half per-character cell evidence find secondary teachers? (john-2). Dry runs only.

Award file (lawrence-11 v3ens_wf_bC0.50) only MOVES each teacher's mass between capabilities. Its largest loss is
secondary teachers (true cells predicted ~0.18). Test: add mass per cell,
    P' = sigmoid(logit(P) + b * z[T, c])
z1 = (C1 - null) / sd   level of the cell (cross-family null, held out like lawrence-11's)
zC = capability contrast of the same (what the award file already uses, mass-preserving)
"""
import json, math, os, subprocess, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/team05/agents/lawrence-11")
from domain_c2 import CAPS, HOLD, TEACHERS, auc, c2_contrast, compute_c1_half2_perchar, find_npz, load_texts

out = Path(__file__).parent
S = json.loads(Path("/home/team05/agents/reid-1/repo/challenge/students.json").read_text())["students"]
pub = [k for k, e in S.items() if e["split"] == "public"]
Y = {k: np.array([[S[k]["labels"][c][t] for c in CAPS] for t in TEACHERS], float) for k in pub}
texts = load_texts(Path("/home/team05/agents/john-2/runs/reffree/texts_sys.jsonl"))
dirs = [Path(p).expanduser() for p in ["~/agents/reid-1/runs/score-public/scores", "~/agents/reid-1/runs/score-private/scores",
                                       "~/agents/lawrence-2/runs/w70-score-answers/scores"]]
only_pub = "--all" not in sys.argv
C1 = {k: compute_c1_half2_perchar(find_npz(dirs, k), texts) for k in (pub if only_pub else S) if find_npz(dirs, k) is not None}
H = json.loads(Path("/home/team05/agents/lawrence-11/runs/reffree-domain-c2/heldout_43_v3ens_wf_bC0.50.json").read_text())


def train_of(k):
    tr = [q for q in pub if q != k and not (k in HOLD and q in HOLD)] if k in pub else pub
    x = [q for q in tr if q in C1 and S[q]["family"] != S[k]["family"]]
    return x or [q for q in tr if q in C1]


def z_of(k):
    tr = train_of(k)
    nT, nC = len(TEACHERS), len(CAPS)
    N = np.zeros((nT, nC))
    for i in range(nT):
        for j in range(nC):
            v = [C1[q][i, j] for q in tr if Y[q][i, j] == 0 and not np.isnan(C1[q][i, j])]
            N[i, j] = np.mean(v) if v else 0.0
    r1, rC = [], []
    for q in tr:
        D1, DC = C1[q] - N, c2_contrast(C1[q] - N)
        m = (Y[q] == 0) & ~np.isnan(D1)
        r1 += list(D1[m])
        rC += list(DC[m & ~np.isnan(DC)])
    z1 = np.clip(np.nan_to_num((C1[k] - N) / (np.std(r1) + 1e-9)), -3, 3)
    zC = np.clip(np.nan_to_num(c2_contrast(C1[k] - N) / (np.std(rC) + 1e-9)), -3, 3)
    return z1, zC


Z = {k: z_of(k) for k in C1}
# detection AUCs on distilled public students
rows = {"z1": ([], []), "zC": ([], []), "z1+zC": ([], [])}
allc = {"z1": ([], []), "zC": ([], [])}
for k in pub:
    n = Y[k].sum(1)
    if n.max() == 0 or k not in Z:
        continue
    main = int(np.argmax(n))
    z1, zC = Z[k]
    for i, t in enumerate(TEACHERS):
        if t == "llama405":
            continue
        for j in range(len(CAPS)):
            for name, v in (("z1", z1[i, j]), ("zC", zC[i, j])):
                allc[name][0].append(v)
                allc[name][1].append(Y[k][i, j])
            sec = Y[k][i, j] == 1 and i != main
            if sec or n[i] == 0:
                for name, v in (("z1", z1[i, j]), ("zC", zC[i, j]), ("z1+zC", z1[i, j] + zC[i, j])):
                    rows[name][0].append(v)
                    rows[name][1].append(sec)
print("AUC secondary-teacher true cells vs absent-teacher cells:", {n: round(auc(s, y), 3) for n, (s, y) in rows.items()},
      "n true", int(sum(rows["z1"][1])), "n absent", int(len(rows["z1"][1]) - sum(rows["z1"][1])))
print("AUC all true cells vs all other cells:", {n: round(auc(s, y), 3) for n, (s, y) in allc.items()})
for k in pub:
    n = Y[k].sum(1)
    if n.max() == 0 or k not in Z:
        continue
    main = int(np.argmax(n))
    z1, zC = Z[k]
    for i, t in enumerate(TEACHERS):
        if n[i] > 0 and i != main:
            P = [H[S[k]["repo"]][c][t] for c in CAPS]
            print(f"  {k[:6]} {t:<9} key {Y[k][i].astype(int)} pred {np.round(P, 2)} z1 {np.round(z1[i], 1)} zC {np.round(zC[i], 1)}")


def lg(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def build(kind, b):
    R = {}
    for k, e in S.items():
        g = H[e["repo"]]
        if k not in Z:
            R[e["repo"]] = g
            continue
        z1, zC = Z[k]
        z = {"z1": z1, "zC": zC, "zCpos": np.maximum(zC, 0), "z1pos": np.maximum(z1, 0), "z1+zC": (z1 + zC) / 2}[kind]
        R[e["repo"]] = {c: {t: 0.0 if t == "llama405" else min(0.99, 1 / (1 + math.exp(-(lg(g[c][t]) + b * z[i, j]))))
                            for i, t in enumerate(TEACHERS)} for j, c in enumerate(CAPS)}
    return R


def dry(R, name):
    f = out / f"heldout_{name}.json"
    f.write_text(json.dumps(R))
    r = subprocess.run(["curl", "-s", "-X", "POST", "https://llmgenealogy.com/v1/submissions?dry_run=true", "-H",
                        f"Authorization: Bearer {os.environ['TEAM_API_KEY']}", "-H", "Content-Type: application/json",
                        "--data-binary", f"@{f}"], capture_output=True, text=True).stdout
    j = json.loads(r)
    per = {q.split("/")[1][:6]: v for q, v in j["public_student_scores"].items()}
    order = ["f1321c", "1332fa", "fc7a68", "d3b383", "d0f25b", "378bfb", "5ea7dc", "397bf0", "fe289b"]
    print(f"{name:<12} {j['public_score']:.2f}  " + " ".join(f"{q}:{per[q]:.0f}" for q in order), flush=True)


dry(H, "base")
for kind in ("z1", "zC", "zCpos", "z1pos", "z1+zC"):
    for b in (0.25, 0.5, 1.0):
        dry(build(kind, b), f"{kind}_b{b:g}")
