"""E6. Equal-cost comparison at N = 256.
Cost unit: N^2 elementary operations, counted as spent (energy evaluation or
gradient: 1; Metropolis proposal: 1/N^2; accepted flip: 1/N; initial fields: 1).
SA gets a number of sweeps calibrated on the tuning instance so that its
measured cost matches B; ST runs until its measured cost reaches B; every
other method spends <= B by construction.  Hyper-parameters are tuned on the
tuning instance (seed 1000), then frozen; 8 test instances x 4 seeds.
Vertex-producing methods get the same final 1-flip polish (< 1 unit, not
charged); ST and MSD report the best energy they visited."""
import time
import numpy as np
from common import *
from sk import sk_instance, energy
from mc import sa_run_cost, st_run_cost, msd_run
from schedules import geometric
from baselines import genetic, pso, first_order, polish

N = 256
Bs = [100, 1000, 10000]
TEST = list(range(100, 108))
SEEDS = 4
Jt = sk_instance(N, 1000)


def sa_runner(J, K, kw, seed):
    rng = np.random.default_rng(seed)
    return sa_run_cost(J, geometric(kw["T0"], kw["Tf"], K), N, seed, rng.choice([-1.0, 1.0], size=N))


def st_runner(J, K, kw, seed):
    rng = np.random.default_rng(seed)
    temps = np.geomspace(kw["Tmax"], kw["Tmin"], kw["Mt"])
    b, c, _ = st_run_cost(J, temps, 4 * K * N, 0.1, max(1, K // (20 * kw["Mt"])), 0.01, seed,
                          rng.choice([-1.0, 1.0], size=N), kw.get("_B", np.inf))
    return b, c


def calibrate(runner, B, kw):
    """Sweeps K such that the measured cost on the tuning instance is ~B."""
    K0 = max(10, B)
    _, c = runner(Jt, K0, kw, 12345)
    per = max((c - 1.0) / K0, 1e-6)
    return max(1, int((B - 1.0) / per))


def chain_method(runner):
    def run(J, B, rng, **kw):
        K = kw.pop("_K")
        return runner(J, K, kw, int(rng.integers(1 << 30)))
    return run


def msd_method(J, B, rng):
    b, c, _ = msd_run(J, float(B), int(rng.integers(1 << 30)))
    return b, c


def vertex_method(fn):
    def run(J, B, rng, **kw):
        s = polish(J, fn(J, B, rng, **kw))
        return energy(J, s), float(B)
    return run


def fo(method):
    return lambda J, B, r, **kw: first_order(J, B, r, method, **kw)


METHODS = {
    "SA": ("chain", sa_runner, [dict(T0=a, Tf=b) for a in (0.8, 1.5, 3.0) for b in (0.02, 0.05, 0.1, 0.2)]),
    "ST": ("chain", st_runner, [dict(Tmin=a, Tmax=1.6, Mt=m) for a in (0.1, 0.2, 0.3) for m in (16, 32, 64)]),
    "MSD": ("plain", msd_method, [dict()]),
    "GA": ("plain", vertex_method(genetic), [dict(P=P, pm=c / N) for P in (32, 128) for c in (0.5, 1.0, 3.0)]),
    "PSO": ("plain", vertex_method(pso), [dict(S=S, vmax=v) for S in (16, 64) for v in (0.2, 0.5, 1.0)]),
    "SGD+momentum": ("plain", vertex_method(fo("sgd_momentum")),
                     [dict(lr=lr, run_len=rl) for lr in (0.03, 0.1, 0.3) for rl in (50, 200, 1000)]),
    "SGD+Nesterov": ("plain", vertex_method(fo("nesterov")),
                     [dict(lr=lr, run_len=rl) for lr in (0.03, 0.1, 0.3) for rl in (50, 200, 1000)]),
    "Adam": ("plain", vertex_method(fo("adam")),
             [dict(lr=lr, run_len=rl) for lr in (0.01, 0.05, 0.2) for rl in (50, 200, 1000)]),
    "Adam+L2": ("plain", vertex_method(fo("adam_l2")),
                [dict(lr=lr, run_len=rl, wd=wd) for lr in (0.01, 0.05) for rl in (50, 200, 1000) for wd in (0.3, 1.0, 3.0)]),
    "AdamW": ("plain", vertex_method(fo("adamw")),
              [dict(lr=lr, run_len=rl, wd=wd) for lr in (0.01, 0.05) for rl in (50, 200, 1000) for wd in (0.3, 1.0, 3.0)]),
}


def score(fn, J, B, kw, seed):
    rng = np.random.default_rng(seed)
    t = time.time()
    e, c = fn(J, B, rng, **dict(kw))
    return e / N, c, time.time() - t


res = {}
for B in Bs:
    for name, (kind, runner, grid) in METHODS.items():
        t0 = time.time()
        if kind == "chain":
            fn = chain_method(runner)
            grid = [dict(kw, _K=calibrate(runner, B, kw)) for kw in grid]
            if name == "ST":
                grid = [dict(kw, _B=float(B)) for kw in grid]
        else:
            fn = runner
        tune = [np.mean([score(fn, Jt, B, kw, 1 + s)[0] for s in range(2)]) for kw in grid]
        kw = grid[int(np.argmin(tune))]
        es, cs, ts = [], [], []
        for inst in TEST:
            J = sk_instance(N, inst)
            row = [score(fn, J, B, kw, 1000 * inst + s) for s in range(SEEDS)]
            es.append([r[0] for r in row]); cs.append([r[1] for r in row]); ts.append([r[2] for r in row])
        res[f"{B}|{name}"] = dict(kw=kw, e=np.array(es), cost=np.array(cs), t=np.array(ts))
        print(f"B={B:6d} {name:14s} {kw} mean e={np.mean(es):.5f} cost/B={np.mean(cs)/B:.2f} "
              f"(time/run {np.mean(ts):.3f}s, total {time.time()-t0:.0f}s)", flush=True)
        save("e6_compare", dict(N=N, Bs=Bs, test=TEST, res=res))
