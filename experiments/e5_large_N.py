"""E5. Large N (Monte Carlo).
(a) Schedule families at N = 256 and budgets of K sweeps, parameters tuned on
    a separate tuning instance (seed 1000), evaluated on 8 test instances;
    also simulated tempering with SAMC-learned weights, same proposal count.
(b) Ground-state energy per spin vs N with a long annealing run, and the
    finite-size extrapolation e_N = e_inf + a N^(-2/3) against Parisi."""
import sys, time
import numpy as np
from common import *
from sk import sk_instance, PARISI_GS
from mc import sa_batch, sa_adaptive_batch, st_batch
from schedules import FAMILIES

part = sys.argv[1] if len(sys.argv) > 1 else "ab"
N = 256
Ks = [100, 1000, 10000]
TEST = list(range(100, 108))
R_TUNE, R_TEST = 8, 8


def run_family(J, fam, theta, K, seeds):
    rng = np.random.default_rng(int(seeds[0]) + 7)
    sig0 = rng.choice([-1.0, 1.0], size=(len(seeds), J.shape[0]))
    n = J.shape[0]
    if fam == "adaptive":
        fin, bst = sa_adaptive_batch(J, theta[0], theta[1], K, n, seeds, sig0, 1e-3)
    elif fam == "tempering":
        Tmin, Tmax, Mt = theta
        temps = np.geomspace(Tmax, Tmin, int(Mt))
        bst = st_batch(J, temps, K * n, 0.1, max(1, K // (20 * int(Mt))), 0.01, seeds, sig0)
        fin = bst
    else:
        fin, bst = sa_batch(J, FAMILIES[fam][0](*theta, K), n, seeds, sig0)
    return fin / n, bst / n


GRIDS = {
    "constant": [(T,) for T in np.geomspace(0.1, 1.0, 10)],
    "logarithmic": [(c,) for c in np.geomspace(0.1, 10.0, 12)],
    "geometric": [(a, b) for a in (0.8, 1.5, 3.0) for b in (0.02, 0.05, 0.1, 0.2)],
    "linear": [(a, b) for a in (0.8, 1.5, 3.0) for b in (0.02, 0.05, 0.1, 0.2)],
    "lundy_mees": [(a, b) for a in (0.8, 1.5, 3.0) for b in (0.02, 0.05, 0.1, 0.2)],
    "adaptive": [(a, d) for a in (0.8, 1.5, 3.0) for d in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)],
    "tempering": [(a, b, m) for a in (0.1, 0.2, 0.3) for b in (1.0, 1.6) for m in (16, 32, 64)],
}

if "a" in part:
    Jt = sk_instance(N, 1000)
    res = {}
    for K in Ks:
        for fam, grid in GRIDS.items():
            t = time.time()
            scores = [run_family(Jt, fam, th, K, np.arange(R_TUNE) + 1)[1].mean() for th in grid]
            th = grid[int(np.argmin(scores))]
            fins, bests = [], []
            for s in TEST:
                fin, bst = run_family(sk_instance(N, s), fam, th, K, np.arange(R_TEST) + 1000 * s)
                fins.append(fin); bests.append(bst)
            res[f"{K}|{fam}"] = dict(theta=th, fin=np.array(fins), best=np.array(bests))
            print(f"K={K:6d} {fam:12s} theta={np.round(th,3)} mean best e={np.mean(bests):.5f} "
                  f"final e={np.mean(fins):.5f} ({time.time()-t:.0f}s)", flush=True)
            save("e5a_schedules_N256", dict(N=N, Ks=Ks, test=TEST, res=res))

if "b" in part:
    sizes = {64: 32, 128: 32, 256: 16, 512: 16, 1024: 8, 2048: 4}
    K = 20000
    out = {}
    for n, ninst in sizes.items():
        t = time.time()
        es = []
        for s in range(ninst):
            J = sk_instance(n, 5000 + s)
            rng = np.random.default_rng(s)
            fin, bst = sa_batch(J, FAMILIES["geometric"][0](1.5, 0.05, K), n, np.arange(4) + 10 * s,
                                rng.choice([-1.0, 1.0], size=(4, n)))
            es.append(bst.min() / n)
        out[str(n)] = es
        print(f"N={n}: e = {np.mean(es):.5f} +- {np.std(es)/np.sqrt(len(es)):.5f} ({time.time()-t:.0f}s)", flush=True)
        save("e5b_parisi", dict(K=K, res=out, parisi=PARISI_GS))
