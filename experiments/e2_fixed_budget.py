"""E2. Fixed horizon n = K L.  For each schedule family, minimise the exact
failure probability over the family's parameters, for two criteria:
  final : P(X_n not in S*)          (Chang's / Hajek's criterion)
  hit   : P(tau_{S*} > n)           (best-so-far criterion, Exercise [2.15])
Optimiser: coarse log-grid, then Nelder--Mead on log-parameters, objective
log failure.  Everything is exact, so each optimum is a deterministic number."""
import sys, time
import numpy as np
from scipy.optimize import minimize
from common import *
from exact import evolve, evolve_adaptive
from schedules import FAMILIES

J, st = exact_instance()
E, nb, gs = st["E"], st["nb"], st["gs"]
M, N = nb.shape
L = N
mu0 = np.full(M, 1.0 / M)
Ks = [int(k) for k in (sys.argv[1].split(",") if len(sys.argv) > 1 else [10, 30, 100, 300, 1000, 3000])]

GRID = {
    "constant": [np.geomspace(0.03, 5, 25)],
    "logarithmic": [np.geomspace(0.03, 30, 25)],
    "geometric": [np.geomspace(0.2, 10, 8), np.geomspace(0.01, 1, 8)],
    "linear": [np.geomspace(0.2, 10, 8), np.geomspace(0.01, 1, 8)],
    "lundy_mees": [np.geomspace(0.2, 10, 8), np.geomspace(0.01, 1, 8)],
    "adaptive": [np.geomspace(0.2, 10, 8), np.geomspace(0.01, 10, 8)],
}


def failure(fam, theta, K, absorb):
    if fam == "adaptive":
        T0, delta = theta
        f, _ = evolve_adaptive(E, nb, T0, delta, K, L, mu0, gs, absorb)
        return f[-1]
    temps = FAMILIES[fam][0](*theta, K)
    if np.any(temps <= 0):
        return 1.0
    f, _ = evolve(E, nb, temps, L, mu0, gs, absorb, record=[K - 1])
    return f[0]


def optimise(fam, K, absorb):
    grids = GRID[fam]
    if len(grids) == 1:
        cands = [(g,) for g in grids[0]]
    else:
        cands = [(a, b) for a in grids[0] for b in grids[1] if fam == "adaptive" or b < a]
    vals = [failure(fam, th, K, absorb) for th in cands]
    th0 = np.log(cands[int(np.argmin(vals))])
    obj = lambda u: np.log(max(failure(fam, np.exp(u), K, absorb), 1e-300))
    res = minimize(obj, th0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=80))
    if np.exp(res.fun) <= min(vals):
        return float(np.exp(res.fun)), np.exp(res.x)
    return float(min(vals)), np.array(cands[int(np.argmin(vals))])


out = {}
for K in Ks:
    for crit, absorb in (("final", False), ("hit", True)):
        for fam in GRID:
            t = time.time()
            f, th = optimise(fam, K, absorb)
            out[f"{K}|{crit}|{fam}"] = dict(fail=f, theta=th)
            print(f"K={K:5d} {crit:5s} {fam:12s} fail={f:.4e} theta={np.round(th,4)} ({time.time()-t:.0f}s)", flush=True)
    save("e2_fixed_budget", dict(L=L, Ks=Ks, res=out))
