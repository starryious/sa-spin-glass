"""Sherrington--Kirkpatrick instances and exact landscape analysis.

Convention.  sigma in {-1,+1}^N,  J symmetric with zero diagonal,
J_ij = g_ij / sqrt(N) (i < j), g_ij i.i.d. N(0,1), and

    H(sigma) = - sum_{i<j} J_ij sigma_i sigma_j = -1/2 sigma^T J sigma.

Bit encoding: state s in {0, ..., 2^N - 1}, bit i of s equal to 1 means
sigma_i = -1.  H(sigma) = H(-sigma), so the Metropolis chain is lumpable
with respect to the antipodal map (theory note, Lemma 3.2); the *quotient*
space consists of the representatives with sigma_{N-1} = +1, i.e.
s < 2^(N-1).  In the quotient, flipping site i < N-1 is s -> s ^ (1 << i),
and flipping site N-1 is s -> s ^ (2^(N-1) - 1) (flip the top bit, then
apply the antipode).
"""
import numpy as np
from numba import njit, prange

PARISI_GS = -0.7631667  # lim_N min H / N (Parisi formula; Crisanti--Rizzo 2002)


def sk_instance(N, seed):
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((N, N))
    J = np.triu(g, 1)
    J = (J + J.T) / np.sqrt(N)
    return J


def energy(J, sigma):
    return -0.5 * sigma @ J @ sigma


@njit(cache=True, parallel=True)
def _quotient_energies(J, N):
    M = 1 << (N - 1)
    E = np.empty(M)
    for s in prange(M):
        sig = np.empty(N)
        for i in range(N):
            sig[i] = -1.0 if (s >> i) & 1 else 1.0
        e = 0.0
        for i in range(N):
            acc = 0.0
            for j in range(i + 1, N):
                acc += J[i, j] * sig[j]
            e -= sig[i] * acc
        E[s] = e
    return E


@njit(cache=True)
def _quotient_neighbours(N):
    M = 1 << (N - 1)
    low = M - 1
    nb = np.empty((M, N), dtype=np.int64)
    for s in range(M):
        for i in range(N - 1):
            nb[s, i] = s ^ (1 << i)
        nb[s, N - 1] = s ^ low
    return nb


def quotient_landscape(J):
    """Energies on the quotient space and the neighbour table (M x N)."""
    N = J.shape[0]
    return _quotient_energies(J, N), _quotient_neighbours(N)


def state_to_sigma(s, N):
    return np.array([-1.0 if (s >> i) & 1 else 1.0 for i in range(N)])


@njit(cache=True)
def _find(parent, x):
    r = x
    while parent[r] != r:
        r = parent[r]
    while parent[x] != r:
        nx = parent[x]
        parent[x] = r
        x = nx
    return r


@njit(cache=True)
def _depths(E, nb):
    """Union--find sweep of the sublevel sets (theory note, Prop. 5.7).

    Returns, for every local minimum x, its depth: the least d such that a
    state y with H(y) < H(x) is reachable from x along a path staying in
    {H <= H(x) + d}.  The global minimum gets +inf, other states -1.
    Energies are assumed pairwise distinct on the quotient (true a.s.).
    """
    M, N = nb.shape
    order = np.argsort(E)
    added = np.zeros(M, dtype=np.bool_)
    parent = np.arange(M)
    cmin = np.empty(M)
    cargmin = np.empty(M, dtype=np.int64)
    depth = np.full(M, -1.0)
    for k in range(M):
        s = order[k]
        roots = np.empty(N, dtype=np.int64)
        nr = 0
        for i in range(N):
            t = nb[s, i]
            if added[t]:
                r = _find(parent, t)
                dup = False
                for q in range(nr):
                    if roots[q] == r:
                        dup = True
                        break
                if not dup:
                    roots[nr] = r
                    nr += 1
        added[s] = True
        if nr == 0:            # new local minimum
            cmin[s] = E[s]
            cargmin[s] = s
            continue
        best = roots[0]
        for q in range(1, nr):
            if cmin[roots[q]] < cmin[best]:
                best = roots[q]
        for q in range(nr):
            r = roots[q]
            if r != best:      # this component dies at level E[s]
                depth[cargmin[r]] = E[s] - cmin[r]
                parent[r] = best
        parent[s] = best
    depth[order[0]] = np.inf
    return depth


def landscape_stats(J):
    """Exact landscape quantities of an SK instance (N <= ~22).

    Returns a dict with: E, nb (quotient energies, neighbour table); gs, Emin;
    minima, depths (local minima on the quotient and their depths);
    dstar (Hajek's critical depth); gap (Delta); difficulty (Catoni's D);
    chang_r, chang_L, chang_rL (constants of Chang's Theorem (2.23) on the
    full cube: r = N by the theory note, Thm 4.2).
    """
    N = J.shape[0]
    E, nb = quotient_landscape(J)
    depth = _depths(E, nb)
    gs = int(np.argmin(E))
    Emin = E[gs]
    mins = np.flatnonzero(depth >= 0)
    nonglob = mins[mins != gs]
    if len(nonglob):
        d = depth[nonglob]
        dstar = float(d.max())
        diff = float(np.max(d / (E[nonglob] - Emin)))
    else:
        dstar, diff = 0.0, 0.0
    Es = np.sort(E)
    gap = float(Es[1] - Es[0])
    L = float(np.abs(E[nb] - E[:, None]).max())
    return dict(E=E, nb=nb, gs=gs, Emin=float(Emin), minima=mins,
                depths=depth[mins], dstar=dstar, gap=gap, difficulty=diff,
                chang_r=N, chang_L=L, chang_rL=N * L, n_minima=len(mins))
