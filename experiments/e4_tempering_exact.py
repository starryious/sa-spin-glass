"""E4. Simulated tempering, exactly (theory note, Section 7).  Augmented state
(sigma, m), geometric ladder, ideal weights g_m = log Z(T_m) (computable at
N = 13), so the level marginal of the stationary law is uniform.
Criterion: hitting failure P(tau_{S*} > n), compared with constant-temperature
Metropolis and with annealing (E2, criterion 'hit')."""
import time, itertools
import numpy as np
from common import *
from exact import st_evolve, log_partition, evolve
from schedules import constant

J, st = exact_instance()
E, nb, gs = st["E"], st["nb"], st["gs"]
M, N = nb.shape
L = N
Ks = [10, 30, 100, 300, 1000, 3000]
rec = [K * L for K in Ks]

out = dict(Ks=Ks, L=L, st={}, const={})
for T in np.geomspace(0.05, 3, 30):
    f, _ = evolve(E, nb, constant(T, Ks[-1]), L, np.full(M, 1.0 / M), gs, absorb=True,
                  record=[K - 1 for K in Ks])
    out["const"][f"{T:.5f}"] = f
for Tmin, Tmax, Mt, q in itertools.product([0.1, 0.2, 0.3, 0.45], [1.0, 2.0, 4.0], [3, 6, 12], [0.1, 0.5]):
    t = time.time()
    temps = np.geomspace(Tmax, Tmin, Mt)
    g = np.array([log_partition(E, T) for T in temps])
    mu0 = np.full((Mt, M), 1.0 / (Mt * M))
    f = st_evolve(E, nb, temps, g, q, rec[-1], mu0, gs, rec)
    out["st"][f"{Tmin}|{Tmax}|{Mt}|{q}"] = f
    print(f"ST Tmin={Tmin} Tmax={Tmax} Mt={Mt} q={q}: " + " ".join(f"{x:.3e}" for x in f) + f" ({time.time()-t:.0f}s)", flush=True)
    save("e4_tempering_exact", out)
