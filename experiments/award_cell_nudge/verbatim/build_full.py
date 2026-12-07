"""Finer strength grid, private-row diagnostics and full 43-student files for the z1 cell nudge (john-2)."""
import sys
from pathlib import Path

sys.argv.append("--all")
src = (Path(__file__).parent / "cell_nudge.py").read_text().split('dry(H, "base")')[0]
exec(src)  # noqa: S102  (same folder, my own script: features, z_of, build, dry)

F = json.loads(Path("/home/team05/agents/lawrence-11/runs/reffree-domain-c2/predictions_v3ens_wf_bC0.50.json").read_text())
fam = {}
for k, e in S.items():
    if k in Z:
        fam.setdefault((e["family"], e["split"]), []).append(Z[k][0][[i for i, t in enumerate(TEACHERS) if t != "llama405"]])
print("mean / sd of z1 by family and split (should be near 0 / 1 if private students look like public ones):")
for key, v in sorted(fam.items()):
    a = np.concatenate([x.ravel() for x in v])
    print(f"  {key[0]:<4} {key[1]:<8} n={len(v):>2}  mean {a.mean():+.2f}  sd {a.std():.2f}  share at clip +3: {np.mean(a >= 3):.3f}")
print("private students with no answer scores (unchanged):", [k[:6] for k, e in S.items() if k not in Z])
for b in (0.35, 0.5, 0.65, 0.8):
    R = build("z1", b)
    dry(R, f"z1_b{b:g}")
    full = {e["repo"]: (F[e["repo"]] if e["split"] == "public" else R[e["repo"]]) for e in S.values()}
    (out / f"full_z1_b{b:g}.json").write_text(json.dumps(full))
    priv = [e["repo"] for e in S.values() if e["split"] != "public"]
    d = [R[r][c][t] - H[r][c][t] for r in priv for c in CAPS for t in TEACHERS]
    up = sum(1 for r in priv for c in CAPS for t in TEACHERS if H[r][c][t] < 0.5 <= R[r][c][t])
    dn = sum(1 for r in priv for c in CAPS for t in TEACHERS if H[r][c][t] >= 0.5 > R[r][c][t])
    print(f"   private b={b:g}: mean change {np.mean(d):+.3f}, mean abs {np.mean(np.abs(d)):.3f}, cells crossing up over 0.5: {up}, down: {dn}")
