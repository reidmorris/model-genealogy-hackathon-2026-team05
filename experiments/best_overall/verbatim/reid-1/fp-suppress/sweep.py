"""Held-out dry runs of false-positive suppression rules (reid-1 fp-suppress)."""
import json, sys
sys.path.insert(0, "/home/team05/agents/reid-1/repo/challenge")
from probe_scoring import dry_run
st = json.load(open("/home/team05/agents/reid-1/repo/challenge/students.json"))["students"]
CAPS = ["reasoning", "math", "IF", "agentic"]
T8 = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
pub = [e["repo"] for e in st.values() if e["split"] == "public"]
dist = [e["repo"] for e in st.values() if e["split"] == "public" and any(e["labels"][c][t] for c in CAPS for t in T8)]
SRC = {"main": "/home/team05/agents/shamith-3/runs/identity-if/public/baseline.json",
       "sub5": "/home/team05/agents/lawrence-11/runs/reffree-domain-c2/heldout_43_v3ens_wf_bC0.50.json"}
def cells(g):
    return {c: {t: float(g[c].get(t, 0.0)) for t in T8} for c in CAPS}
def shrink(tau, a):
    return lambda g: {c: {t: v * a if v < tau else v for t, v in r.items()} for c, r in g.items()}
def power(gm):
    return lambda g: {c: {t: v ** gm for t, v in r.items()} for c, r in g.items()}
def weakrow(th, a):
    return lambda g: {c: ({t: v * a for t, v in r.items()} if max(r.values()) < th else r) for c, r in g.items()}
def nontop(a):
    return lambda g: {c: {t: (v if v == max(r.values()) else v * a) for t, v in r.items()} for c, r in g.items()}
V = {"as is (llama405=0)": lambda g: g, "shrink p<0.25 x0.5": shrink(0.25, 0.5), "shrink p<0.25 x0": shrink(0.25, 0.0),
     "shrink p<0.4 x0.5": shrink(0.4, 0.5), "shrink p<0.5 x0.7": shrink(0.5, 0.7), "power 1.25": power(1.25), "power 0.8": power(0.8),
     "weak row <0.4 x0.5": weakrow(0.4, 0.5), "non-top per capability x0.7": nontop(0.7)}
out = {}
for src, path in SRC.items():
    F = json.load(open(path))
    for name, fn in V.items():
        G = {r: fn(cells(F[r])) for r in pub}
        a9 = dry_run(G)["public_score"]; r7 = dry_run({r: G[r] for r in dist})
        out[f"{src} | {name}"] = (a9, r7["public_score"], r7["public_student_scores"])
        s7 = r7["public_score"]
        print(f"{src:<5} {name:<30} all9 {a9:7.3f}  distilled7 {s7:7.3f}", flush=True)
json.dump(out, open("/home/team05/agents/reid-1/runs/fp-suppress/sweep.json", "w"), indent=1)
