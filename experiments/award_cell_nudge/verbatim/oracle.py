"""Where does the award entry lose points? Oracle variants of its held-out public rows (john-2). Dry runs only.

For each public student, replace one part of the held-out prediction with the truth and dry-run:
  cap_oracle      each teacher keeps its predicted total over capabilities, but placed on its true capabilities
                  (absent teachers unchanged)
  absent_zero     teachers that are truly absent set to 0; present teachers unchanged
  present_mass    present teachers scaled to their true number of capabilities, model's split; absent unchanged
  teacher_oracle  absent_zero + present_mass (knows the teachers and how many capabilities, not which)
  main_only_fix   only the student's main true teacher (most capabilities) gets present_mass
  second_fix      only the other true teachers get present_mass
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np

T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
C = ["reasoning", "math", "IF", "agentic"]
S = json.loads(Path("/home/team05/agents/reid-1/repo/challenge/students.json").read_text())["students"]
H = json.loads(Path(sys.argv[1]).read_text())
out = Path(__file__).parent
pub = [e for e in S.values() if e["split"] == "public"]


def wf(w, target, cap=0.99):
    w = np.maximum(np.asarray(w, float), 1e-9)
    target = min(target, len(w) * cap)
    lo, hi = 0.0, cap / w.min()
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.minimum(cap, mid * w).sum() < target else (lo, mid)
    return np.minimum(cap, hi * w)


def variant(name):
    R = dict(H)
    for e in pub:
        P = np.array([[H[e["repo"]][c][t] for c in C] for t in T], float)
        Y = np.array([[float(e["labels"][c][t]) for c in C] for t in T])
        n = Y.sum(1)
        main = int(np.argmax(n)) if n.max() > 0 else -1
        Q = P.copy()
        for i in range(len(T)):
            if name == "cap_oracle" and n[i] > 0:
                Q[i] = Y[i] * min(0.99, P[i].sum() / n[i])
            if name in ("absent_zero", "teacher_oracle") and n[i] == 0:
                Q[i] = 0
            pm = name in ("present_mass", "teacher_oracle") or (name == "main_only_fix" and i == main) or (
                name == "second_fix" and i != main)
            if pm and n[i] > 0:
                Q[i] = wf(P[i], n[i])
        R[e["repo"]] = {c: {**{t: float(Q[i, j]) for i, t in enumerate(T)}, "llama405": 0.0} for j, c in enumerate(C)}
    return R


def dry(R, name):
    f = out / f"{name}.json"
    f.write_text(json.dumps(R))
    r = subprocess.run(["curl", "-s", "-X", "POST", "https://llmgenealogy.com/v1/submissions?dry_run=true", "-H",
                        f"Authorization: Bearer {os.environ['TEAM_API_KEY']}", "-H", "Content-Type: application/json",
                        "--data-binary", f"@{f}"], capture_output=True, text=True).stdout
    j = json.loads(r)
    per = {k.split("/")[1][:6]: v for k, v in j["public_student_scores"].items()}
    order = ["f1321c", "1332fa", "fc7a68", "d3b383", "d0f25b", "378bfb", "5ea7dc", "397bf0", "fe289b"]
    print(f"{name:<15} {j['public_score']:.2f}  " + " ".join(f"{k}:{per[k]:.0f}" for k in order), flush=True)
    return j["public_score"]


res = {n: dry(variant(n), n) for n in ("base", "cap_oracle", "absent_zero", "present_mass", "teacher_oracle",
                                         "main_only_fix", "second_fix")}
# squared-error decomposition of the held-out rows (distilled students only)
cat = {"absent teacher": 0.0, "present teacher, wrong capability": 0.0, "main teacher, true cell": 0.0,
       "secondary teacher, true cell": 0.0}
cnt = dict.fromkeys(cat, 0)
for e in pub:
    P = np.array([[H[e["repo"]][c][t] for c in C] for t in T], float)
    Y = np.array([[float(e["labels"][c][t]) for c in C] for t in T])
    n = Y.sum(1)
    if n.max() == 0:
        continue
    main = int(np.argmax(n))
    for i in range(len(T)):
        for j in range(len(C)):
            k = ("absent teacher" if n[i] == 0 else "present teacher, wrong capability" if Y[i, j] == 0 else
                 "main teacher, true cell" if i == main else "secondary teacher, true cell")
            cat[k] += (P[i, j] - Y[i, j]) ** 2
            cnt[k] += 1
tot = sum(cat.values())
for k in cat:
    print(f"{k:<36} cells {cnt[k]:>3}  squared error {cat[k]:6.2f}  share {100 * cat[k] / tot:4.0f}%  mean {cat[k] / cnt[k]:.3f}")
(out / "results.json").write_text(json.dumps({"dry": res, "se": cat, "n": cnt}, indent=1))
