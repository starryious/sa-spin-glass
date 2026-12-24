"""E6b. Energy of a single random quench (random vertex followed by 1-flip
descent) on the E6 test instances: the level that a method must beat to be
better than doing nothing clever.  2000 quenches per instance."""
import numpy as np
from common import *
from sk import sk_instance, energy
from mc import greedy_polish

N = 256
out = {}
for inst in range(100, 108):
    J = sk_instance(N, inst)
    rng = np.random.default_rng(inst)
    e = np.array([energy(J, greedy_polish(J, rng.choice([-1.0, 1.0], size=N))) / N for _ in range(2000)])
    out[str(inst)] = dict(mean=e.mean(), std=e.std(), min=e.min())
    print(inst, f"mean {e.mean():.4f} std {e.std():.4f} min {e.min():.4f}", flush=True)
save("e6b_quench_baseline", out)
