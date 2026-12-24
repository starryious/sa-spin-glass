"""E1. Logarithmic schedules T_k = c/log(k+2): Hajek's threshold c = d*
versus Chang's sufficient condition c >= rL, computed exactly.
Two initial laws: uniform, and the Dirac mass at the deepest non-global
local minimum x_dag (the one realising d*)."""
import time
import numpy as np
from common import *
from exact import evolve
from schedules import logarithmic

J, st = exact_instance()
E, nb, gs = st["E"], st["nb"], st["gs"]
M, N = nb.shape
L = N
K = 100_000
rec = np.unique(np.geomspace(1, K, 120).astype(int)) - 1
mins, dep = st["minima"], st["depths"]
nong = mins != gs
x_dag = int(mins[nong][np.argmax(dep[nong])])
dstar, rL = st["dstar"], st["chang_rL"]
print(f"d*={dstar:.4f} rL={rL:.2f} gap={st['gap']:.4f} D={st['difficulty']:.3f}")
print("x_dag energy above ground:", E[x_dag] - st["Emin"])

starts = {"uniform": np.full(M, 1.0 / M), "deep_well": np.eye(M)[x_dag]}
mults = [0.25, 0.5, 1.0, 2.0, 4.0]
out = dict(dstar=dstar, rL=rL, gap=st["gap"], difficulty=st["difficulty"],
           L_inc=st["chang_L"], n_minima=st["n_minima"],
           stages=(rec + 1).tolist(), L=L, runs={}, x_dag=x_dag,
           x_dag_excess=float(E[x_dag] - st["Emin"]))
for sname, mu0 in starts.items():
    for m in mults + ["rL"]:
        c = rL if m == "rL" else m * dstar
        t = time.time()
        temps = logarithmic(c, K)
        f, _ = evolve(E, nb, temps, L, mu0, gs, absorb=False, record=rec)
        eq = []
        for T in temps[rec]:
            p = np.exp(-(E - E.min()) / T); p /= p.sum(); eq.append(1 - p[gs])
        out["runs"][f"{sname}|{m}"] = dict(c=c, fail=f, eq=np.array(eq))
        print(f"{sname}|{m} c={c:.3f} final fail={f[-1]:.4e} eq={eq[-1]:.3e} ({time.time()-t:.0f}s)", flush=True)
save("e1_asymptotics", out)
