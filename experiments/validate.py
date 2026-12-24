"""Validation checks of the code; writes report/sec_validation.tex."""
import os, re, heapq
import numpy as np
from common import *
from sk import sk_instance, landscape_stats, quotient_landscape
from exact import evolve, failure_and_grad, log_partition, _st_step, st_weights
from mc import sa_batch
from schedules import geometric

lines = []


def brute_depths(J):
    E, nb = quotient_landscape(J); M, N = nb.shape; res = {}
    for x in range(M):
        if all(E[nb[x, i]] > E[x] for i in range(N)):
            best = np.full(M, np.inf); best[x] = E[x]; pq = [(E[x], x)]; d = np.inf
            while pq:
                h, s = heapq.heappop(pq)
                if h > best[s]:
                    continue
                if E[s] < E[x]:
                    d = h - E[x]; break
                for t in nb[s]:
                    nh = max(h, E[t])
                    if nh < best[t]:
                        best[t] = nh; heapq.heappush(pq, (nh, t))
            res[x] = d
    return res


nmin = 0; maxerr = 0.0
for seed in range(20):
    J = sk_instance(10, seed); st = landscape_stats(J); b = brute_depths(J)
    mine = dict(zip(st["minima"], st["depths"]))
    assert set(mine) == set(b)
    for k in b:
        nmin += 1
        if np.isfinite(b[k]):
            maxerr = max(maxerr, abs(mine[k] - b[k]))
lines.append(f"Depths from the union--find sweep agree with a bottleneck-Dijkstra search on 20 instances with $N=10$ ({nmin} local minima; maximal discrepancy {maxerr:.1e}).")

J, st = exact_instance(); E, nb, gs = st["E"], st["nb"], st["gs"]; M, N = nb.shape
mu0 = np.full(M, 1.0 / M)
T = 0.7
_, mu = evolve(E, nb, np.full(2000, T), N, mu0, gs)
pi = np.exp(-(E - E.min()) / T); pi /= pi.sum()
lines.append(f"Exact evolution at constant $T=0.7$ for $2.6\\times10^4$ steps reaches $\\alpha_T$ (on $\\hat{{\\mathcal S}}$) within total variation {0.5*np.abs(mu-pi).sum():.1e}; total mass is conserved to {abs(mu.sum()-1):.1e}.")

rng = np.random.default_rng(0); K = 40
logT = np.log(geometric(2.0, 0.1, K)) + 0.05 * rng.standard_normal(K)
rel = 0.0
for absorb in (False, True):
    f, g = failure_and_grad(E, nb, logT, 5, mu0, gs, absorb)
    for k in (0, 13, 39):
        e = np.zeros(K); e[k] = 1e-5
        fp = evolve(E, nb, np.exp(logT + e), 5, mu0, gs, absorb, record=[K - 1])[0][0]
        fm = evolve(E, nb, np.exp(logT - e), 5, mu0, gs, absorb, record=[K - 1])[0][0]
        num = (fp - fm) / 2e-5
        rel = max(rel, abs(num - g[k]) / max(abs(num), 1e-300))
lines.append(f"The adjoint gradient (theory note, Proposition~3.4) matches central finite differences (both criteria, three stages, $K=40$) to relative error {rel:.1e}.")

temps = np.geomspace(2, 0.3, 6); g = np.array([log_partition(E, T) for T in temps]); Mt = 6
wo, wi = st_weights(E, nb, temps)
mu = np.full((Mt, M), 1 / (Mt * M)); buf = np.empty_like(mu)
for _ in range(30000):
    _st_step(mu, buf, E, nb, wo, wi, 1 / temps, g, 0.2); mu, buf = buf, mu
target = np.array([np.exp(-E / T - gg) for T, gg in zip(temps, g)]) / Mt
lines.append(f"Exact simulated tempering with $g_m=\\log Z(T_m)$ converges to $\\pi_g$ (theory note, Proposition~7.2) within total variation {0.5*np.abs(mu-target).sum():.1e}; the level marginal is uniform to {np.abs(mu.sum(1)-1/Mt).max():.1e}.")

temps = geometric(2.0, 0.1, 60)
fe = evolve(E, nb, temps, N, mu0, gs, record=[59])[0][0]
he = evolve(E, nb, temps, N, mu0, gs, absorb=True, record=[59])[0][0]
R = 40000; sig0 = np.random.default_rng(1).choice([-1.0, 1.0], size=(R, N))
fin, bst = sa_batch(J, temps, N, np.arange(R), sig0)
pf = np.mean(~np.isclose(fin, st["Emin"])); ph = np.mean(~np.isclose(bst, st["Emin"]))
lines.append(f"The Monte Carlo annealer ($4\\times10^4$ runs, geometric schedule $2\\to0.1$, 60 stages) gives final failure ${pf:.4f}\\pm{np.sqrt(pf*(1-pf)/R):.4f}$ against the exact ${fe:.4f}$, and hitting failure ${ph:.4f}\\pm{np.sqrt(ph*(1-ph)/R):.4f}$ against the exact ${he:.4f}$.")


def tex(t):
    t = re.sub(r"(\d+(?:\.\d+)?)e([+-])0*(\d+)",
               lambda m: "$" + m.group(1) + r"\times10^{" + ("-" if m.group(2) == "-" else "") + m.group(3) + "}$", t)
    return t.replace(r"$0.0\times10^{0}$", "$0$")


txt = "\\begin{itemize}\n" + "\n".join("\\item " + tex(l) for l in lines) + "\n\\end{itemize}\n"
os.makedirs(os.path.join(ROOT, "report"), exist_ok=True)
with open(os.path.join(ROOT, "report", "sec_validation.tex"), "w") as f:
    f.write(txt)
print(txt)
