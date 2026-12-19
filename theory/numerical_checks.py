"""Numerical cross-checks of the theory note (theory.tex) on small random SK
instances (N = 8, 30 seeds).  Each check is independent of the proofs:

  * Proposition 2.4: beta -> alpha_{1/beta}(sigma) is increasing on S_* and
    unimodal (increasing, then decreasing) off S_*;
  * Proposition 8.1: E[H(xi)] = H(x) for independent +-1 spins with means x;
  * Proposition 5.2: d* <= floor(N/4) L  (depths by bottleneck Dijkstra);
  * Proposition 6.2: at constant T, max_sigma P_sigma(tau > n) <= (1-p)^floor(n/m)
    (exact killed-chain computation).

Run: python3 numerical_checks.py   (needs numpy).  Prints the number of
failed checks; 0 is expected.
"""
import heapq
import itertools
import numpy as np


def sk_couplings(N, seed):
    g = np.triu(np.random.default_rng(seed).standard_normal((N, N)), 1)
    return (g + g.T) / np.sqrt(N)


def energies(J):
    """Energies of all 2^N states; bit i of s set <=> sigma_i = -1."""
    N = J.shape[0]
    sig = np.array([[-1.0 if (s >> i) & 1 else 1.0 for i in range(N)] for s in range(2 ** N)])
    return sig, -0.5 * np.einsum("si,ij,sj->s", sig, J, sig)


def critical_depth(E, N):
    """Hajek's d*: max over non-global local minima of the minimax height
    needed to reach a strictly lower state."""
    dstar = 0.0
    for x in range(2 ** N):
        if not all(E[x ^ (1 << i)] > E[x] for i in range(N)) or np.isclose(E[x], E.min()):
            continue
        best = {x: E[x]}
        pq = [(E[x], x)]
        while pq:
            h, s = heapq.heappop(pq)
            if E[s] < E[x]:
                dstar = max(dstar, h - E[x])
                break
            for i in range(N):
                t = s ^ (1 << i)
                nh = max(h, E[t])
                if nh < best.get(t, np.inf):
                    best[t] = nh
                    heapq.heappush(pq, (nh, t))
    return dstar


def main(N=8, seeds=30, T=0.5, horizon=200):
    rng = np.random.default_rng(0)
    failed = 0
    for seed in range(seeds):
        J = sk_couplings(N, seed)
        sig, E = energies(J)
        ground = np.isclose(E, E.min())

        # Proposition 2.4
        betas = np.linspace(0.01, 30, 3000)
        A = np.exp(-np.outer(betas, E - E.min()))
        A /= A.sum(axis=1, keepdims=True)
        for s in range(2 ** N):
            d = np.sign(np.diff(A[:, s]))
            d = d[d != 0]
            changes = np.sum(d[1:] != d[:-1])
            if ground[s] and np.any(d < 0):
                failed += 1
            if not ground[s] and (changes > 1 or (changes == 1 and d[0] < 0)):
                failed += 1

        # Proposition 8.1
        x = rng.uniform(-1, 1, N)
        p = (1 + x) / 2
        w = np.prod(np.where(sig > 0, p, 1 - p), axis=1)
        if not np.isclose(w @ E, -0.5 * x @ J @ x):
            failed += 1

        # Proposition 5.2
        L = max(abs(E[s ^ (1 << i)] - E[s]) for s in range(2 ** N) for i in range(N))
        if critical_depth(E, N) > (N // 4) * L + 1e-12:
            failed += 1

        # Proposition 6.2
        M = 2 ** N
        P = np.zeros((M, M))
        for s in range(M):
            for i in range(N):
                t = s ^ (1 << i)
                P[s, t] = np.exp(-max(0.0, E[t] - E[s]) / T) / N
            P[s, s] = 1.0 - P[s].sum()
        Q = P.copy()
        Q[:, ground] = 0.0
        m = N // 2
        pT = (N * np.exp(L / T)) ** (-m)
        v = (~ground).astype(float)          # v(s) = P_s(tau > n), n = 0, 1, ...
        for n in range(1, horizon):
            v = Q @ v
            if v.max() > (1 - pT) ** (n // m) + 1e-12:
                failed += 1
                break
    return failed


if __name__ == "__main__":
    print("checks failed:", main())
