"""z1 scaled by each student's own spread (within-student, no other model), then the same cell nudge (john-2)."""
import sys
from pathlib import Path

sys.argv.append("--all")
src = (Path(__file__).parent / "cell_nudge.py").read_text().split('dry(H, "base")')[0]
exec(src)  # noqa: S102

F = json.loads(Path("/home/team05/agents/lawrence-11/runs/reffree-domain-c2/predictions_v3ens_wf_bC0.50.json").read_text())
act = [i for i, t in enumerate(TEACHERS) if t != "llama405"]
for k in list(Z):
    z1, zC = Z[k]
    Z[k] = (np.clip(z1 / (z1[act].std() + 1e-9), -3, 3), zC)
for b in (0.35, 0.5, 0.65, 0.8):
    R = build("z1", b)
    dry(R, f"z1n_b{b:g}")
    full = {e["repo"]: (F[e["repo"]] if e["split"] == "public" else R[e["repo"]]) for e in S.values()}
    (out / f"full_z1n_b{b:g}.json").write_text(json.dumps(full))
