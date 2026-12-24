"""E7. Robustness of the exact conclusions over 20 random instances (N = 12,
seeds 0..19), horizon K = 300 stages of L = N proposals.  Grid-optimised
families; also records d*, D and gap of each instance, to see whether the
finite-horizon optimal log constant tracks Hajek's d*."""
import time, itertools
import numpy as np
from common import *
from exact import evolve, st_evolve, log_partition
from schedules import FAMILIES

N, K = 12, 300
L = N
grid1 = np.geomspace(0.03, 30, 40)
grid2 = [(a, b) for a in np.geomspace(0.3, 10, 10) for b in np.geomspace(0.01, 1, 10)]
st_grid = list(itertools.product([0.1, 0.2, 0.3, 0.45], [1.0, 2.0, 4.0], [3, 6, 12]))
out = []
for seed in range(20):
    t = time.time()
    st = landscape_stats(sk_instance(N, seed))
    E, nb, gs = st["E"], st["nb"], st["gs"]; M = len(E); mu0 = np.full(M, 1.0 / M)
    row = dict(seed=seed, dstar=st["dstar"], D=st["difficulty"], gap=st["gap"], rL=st["chang_rL"])
    for crit, absorb in (("final", False), ("hit", True)):
        fams = ["logarithmic", "geometric", "linear", "lundy_mees"] + (["constant"] if absorb else [])
        for fam in fams:
            fn, npar = FAMILIES[fam]
            cands = [(g,) for g in grid1] if npar == 1 else [c for c in grid2 if c[1] < c[0]]
            vals = [evolve(E, nb, fn(*c, K), L, mu0, gs, absorb, record=[K - 1])[0][0] for c in cands]
            i = int(np.argmin(vals))
            row[f"{crit}|{fam}"] = (float(vals[i]), cands[i])
    best = (1.0, None)
    for Tmin, Tmax, Mt in st_grid:
        temps = np.geomspace(Tmax, Tmin, Mt); g = np.array([log_partition(E, T) for T in temps])
        f = st_evolve(E, nb, temps, g, 0.1, K * L, np.full((Mt, M), 1.0 / (Mt * M)), gs, [K * L])[0]
        if f < best[0]:
            best = (float(f), (Tmin, Tmax, Mt))
    row["hit|tempering"] = best
    out.append(row)
    print(seed, f"d*={row['dstar']:.3f} D={row['D']:.2f}",
          {k: f"{v[0]:.2e}" for k, v in row.items() if "|" in k}, f"({time.time()-t:.0f}s)", flush=True)
    save("e7_robustness", out)
