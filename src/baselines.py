"""Population and gradient baselines on the same SK objective.

Cost unit: one O(N^2) operation (an energy evaluation or a gradient J x).
Each method receives a budget B of units and returns the best vertex found;
the caller applies the same final 1-flip polish to every method.

Continuous relaxation (theory note, Prop. 8.1).  For x in [-1,1]^N put
H(x) = -1/2 x^T J x.  Since diag J = 0, H(x) = E[H(xi)] for xi with
independent coordinates and E[xi_i] = x_i, so the relaxation has no gap;
`round_multilinear` turns any x into a vertex without increasing H
(method of conditional expectations).
"""
import numpy as np
from mc import greedy_polish


def energies(J, X):
    return -0.5 * np.einsum("ri,ri->r", X @ J, X)


def round_multilinear(J, x):
    """Coordinatewise: H is affine in x_i with slope -h_i(x); moving x_i to
    sign(h_i(x)) does not increase H.  Returns a vertex sigma, H(sigma)<=H(x)."""
    x = x.copy()
    for i in np.argsort(-np.abs(x)):      # most decided coordinates first
        hi = J[i] @ x
        x[i] = 1.0 if hi >= 0 else -1.0
    return x


# --------------------------------------------------------------------------
# Genetic algorithm
# --------------------------------------------------------------------------
def genetic(J, B, rng, P=64, pc=0.9, pm=None, tour=3, elite=2):
    N = J.shape[0]
    pm = 1.0 / N if pm is None else pm
    P = max(2, min(P, B // 4))            # a few generations within budget
    elite = min(elite, P - 1)
    X = rng.choice([-1.0, 1.0], size=(P, N))
    f = energies(J, X); used = P
    best = f.min(); bx = X[f.argmin()].copy()
    while used + P <= B:
        order = np.argsort(f)
        newX = [X[order[k]].copy() for k in range(elite)]
        while len(newX) < P:
            par = []
            for _ in range(2):
                c = rng.integers(P, size=tour)
                par.append(X[c[np.argmin(f[c])]])
            if rng.random() < pc:
                mask = rng.random(N) < 0.5
                child = np.where(mask, par[0], par[1])
            else:
                child = par[0].copy()
            flip = rng.random(N) < pm
            child = np.where(flip, -child, child)
            newX.append(child)
        X = np.array(newX); f = energies(J, X); used += P
        if f.min() < best:
            best = f.min(); bx = X[f.argmin()].copy()
    return bx


# --------------------------------------------------------------------------
# Particle swarm on the box [-1,1]^N (constriction coefficients of Clerc)
# --------------------------------------------------------------------------
def pso(J, B, rng, S=32, w=0.7298, c1=1.49618, c2=1.49618, vmax=0.5):
    N = J.shape[0]
    S = max(2, min(S, B // 4))
    X = rng.uniform(-1, 1, size=(S, N)); V = rng.uniform(-vmax, vmax, size=(S, N))
    f = energies(J, X); used = S
    P = X.copy(); fp = f.copy()
    g = P[fp.argmin()].copy()
    while used + S <= B:
        r1 = rng.random((S, N)); r2 = rng.random((S, N))
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X)
        V = np.clip(V, -vmax, vmax)
        X = np.clip(X + V, -1.0, 1.0)
        f = energies(J, X); used += S
        imp = f < fp
        P[imp] = X[imp]; fp[imp] = f[imp]
        g = P[fp.argmin()].copy()
    return round_multilinear(J, g)


# --------------------------------------------------------------------------
# First-order methods on theta in R^N, x = tanh(theta)
#   f(theta) = H(tanh theta),  grad = -(J x) * (1 - x^2)
# --------------------------------------------------------------------------
def _grad(J, th):
    x = np.tanh(th)
    return -(J @ x) * (1.0 - x * x), x


def first_order(J, B, rng, method, run_len=200, lr=None, beta1=0.9,
                beta2=0.999, eps=1e-8, mom=0.9, wd=0.0, init_scale=0.1):
    """method in {'sgd_momentum','nesterov','adam','adam_l2','adamw'}.
    Restarts of length run_len (capped at B) until the budget is spent; the
    best rounded vertex is returned.  For adam_l2 / adamw the decay
    coefficient is annealed linearly to 0 over each run (an entropic
    'temperature' pulling x = tanh(theta) towards 0; theory note, Rem. 8.4)."""
    N = J.shape[0]
    if lr is None:
        lr = {"sgd_momentum": 0.1, "nesterov": 0.1}.get(method, 0.05)
    run_len = min(run_len, B)
    best_e = np.inf; best_s = None; used = 0
    while used + run_len <= B:
        th = init_scale * rng.standard_normal(N)
        m = np.zeros(N); v = np.zeros(N); buf = np.zeros(N)
        for t in range(1, run_len + 1):
            lam = wd * (1.0 - (t - 1) / run_len)
            if method == "nesterov":
                g, _ = _grad(J, th - lr * mom * buf)
            else:
                g, _ = _grad(J, th)
            if method == "adam_l2":
                g = g + lam * th
            if method in ("sgd_momentum", "nesterov"):
                buf = mom * buf + g
                th = th - lr * buf
            else:
                m = beta1 * m + (1 - beta1) * g
                v = beta2 * v + (1 - beta2) * g * g
                mh = m / (1 - beta1 ** t); vh = v / (1 - beta2 ** t)
                th = th - lr * mh / (np.sqrt(vh) + eps)
                if method == "adamw":
                    th = th - lr * lam * th
        used += run_len
        s = round_multilinear(J, np.tanh(th))
        e = -0.5 * s @ J @ s
        if e < best_e:
            best_e, best_s = e, s
    return best_s


def polish(J, s):
    return greedy_polish(J, np.asarray(s, dtype=np.float64))
