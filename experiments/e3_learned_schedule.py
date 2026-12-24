"""E3. Learn a free-form cooling schedule (one temperature per stage) by
first-order optimisation of the *exact* failure probability.
Parameters u_k = log T_k; objective log f(u); exact gradient by the adjoint
recursion (theory note, Prop. 3.4).  Optimisers: Adam, and SGD with Nesterov
momentum (deterministic here, since the gradient is exact)."""
import time
import numpy as np
from common import *
from exact import failure_and_grad
from schedules import geometric

J, st = exact_instance()
E, nb, gs = st["E"], st["nb"], st["gs"]
M, N = nb.shape
L = N; K = 300
mu0 = np.full(M, 1.0 / M)
u_init = np.log(geometric(2.0, 0.1, K))


def run(crit, opt, lr, iters):
    absorb = crit == "hit"
    u = u_init.copy(); m = np.zeros(K); v = np.zeros(K); buf = np.zeros(K)
    hist = []
    for t in range(1, iters + 1):
        if opt == "nesterov":
            f, g = failure_and_grad(E, nb, u - lr * 0.9 * buf, L, mu0, gs, absorb)
        else:
            f, g = failure_and_grad(E, nb, u, L, mu0, gs, absorb)
        g = g / f
        hist.append(f)
        if opt == "adam":
            m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
            u = u - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-12)
        else:
            buf = 0.9 * buf + g
            u = u - lr * buf
        u = np.clip(u, np.log(1e-3), np.log(50.0))
    f, _ = failure_and_grad(E, nb, u, L, mu0, gs, absorb)
    hist.append(f)
    return dict(hist=np.array(hist), temps=np.exp(u), final=f)


out = dict(K=K, L=L, init=np.exp(u_init), runs={})
for crit in ("final", "hit"):
    for opt, lr, it in (("adam", 0.03, 400), ("nesterov", 3.0, 400), ("nesterov", 30.0, 400)):
        t = time.time()
        r = run(crit, opt, lr, it)
        out["runs"][f"{crit}|{opt}|{lr}"] = r
        print(f"{crit} {opt} lr={lr}: f0={r['hist'][0]:.4e} -> {r['final']:.4e} ({time.time()-t:.0f}s)", flush=True)
        save("e3_learned_schedule", out)
