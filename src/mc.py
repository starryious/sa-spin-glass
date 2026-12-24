"""Monte Carlo simulated annealing, simulated tempering and multi-start
descent for large SK instances (numba).  Local fields h_i = sum_j J_ij sigma_j
are maintained, so a proposal costs O(1) and an accepted flip O(N).

Cost unit for the `*_cost` variants: N^2 elementary operations, counted as
spent (proposal 1/N^2, accepted flip 1/N, initial fields 1)."""
import numpy as np
from numba import njit, prange


@njit(cache=True)
def _flip(J, sig, h, i):
    s = sig[i]
    N = sig.shape[0]
    for j in range(N):
        h[j] -= 2.0 * s * J[j, i]
    sig[i] = -s


@njit(cache=True)
def _energy(J, sig):
    return -0.5 * sig @ (J @ sig)


# ---------------------------------------------------------------------------
# Simulated annealing
# ---------------------------------------------------------------------------
@njit(cache=True)
def sa_run(J, temps, L, seed, sig0):
    """One annealing run: stage k at temps[k] for L proposals.
    Returns final energy, best energy, final state, best state."""
    np.random.seed(seed)
    N = J.shape[0]
    sig = sig0.copy()
    h = J @ sig
    e = _energy(J, sig)
    best = e
    best_sig = sig.copy()
    for k in range(temps.shape[0]):
        T = temps[k]
        for _ in range(L):
            i = np.random.randint(N)
            d = 2.0 * sig[i] * h[i]
            if d <= 0.0 or np.random.random() < np.exp(-d / T):
                _flip(J, sig, h, i)
                e += d
                if e < best:
                    best = e
                    best_sig[:] = sig
    return e, best, sig, best_sig


@njit(cache=True)
def sa_adaptive_run(J, T0, delta, K, L, seed, sig0, Tmin):
    """Aarts--van Laarhoven: T <- T / (1 + T log(1+delta) / (3 sd)), sd the
    standard deviation of the energies visited during the stage."""
    np.random.seed(seed)
    N = J.shape[0]
    sig = sig0.copy(); h = J @ sig; e = _energy(J, sig)
    best = e; best_sig = sig.copy(); T = T0
    for k in range(K):
        s1 = 0.0; s2 = 0.0
        for _ in range(L):
            i = np.random.randint(N)
            d = 2.0 * sig[i] * h[i]
            if d <= 0.0 or np.random.random() < np.exp(-d / T):
                _flip(J, sig, h, i)
                e += d
                if e < best:
                    best = e; best_sig[:] = sig
            s1 += e; s2 += e * e
        m = s1 / L
        sd = np.sqrt(max(s2 / L - m * m, 1e-12))
        T = max(T / (1.0 + T * np.log1p(delta) / (3.0 * sd)), Tmin)
    return e, best, sig, best_sig


@njit(cache=True, parallel=True)
def sa_batch(J, temps, L, seeds, sig0s):
    R = seeds.shape[0]
    fin = np.empty(R); bst = np.empty(R)
    for r in prange(R):
        e, b, _, _ = sa_run(J, temps, L, seeds[r], sig0s[r])
        fin[r] = e; bst[r] = b
    return fin, bst


@njit(cache=True, parallel=True)
def sa_adaptive_batch(J, T0, delta, K, L, seeds, sig0s, Tmin):
    R = seeds.shape[0]
    fin = np.empty(R); bst = np.empty(R)
    for r in prange(R):
        e, b, _, _ = sa_adaptive_run(J, T0, delta, K, L, seeds[r], sig0s[r], Tmin)
        fin[r] = e; bst[r] = b
    return fin, bst


@njit(cache=True)
def sa_run_cost(J, temps, L, seed, sig0):
    """sa_run with operation count; returns best energy, cost."""
    np.random.seed(seed)
    N = J.shape[0]
    sig = sig0.copy(); h = J @ sig; e = _energy(J, sig)
    best = e; nacc = 0; nprop = 0
    for k in range(temps.shape[0]):
        T = temps[k]
        for _ in range(L):
            nprop += 1
            i = np.random.randint(N)
            d = 2.0 * sig[i] * h[i]
            if d <= 0.0 or np.random.random() < np.exp(-d / T):
                _flip(J, sig, h, i); e += d; nacc += 1
                if e < best:
                    best = e
    return best, 1.0 + (nprop + N * nacc) / (N * N)


# ---------------------------------------------------------------------------
# Simulated tempering (theory note, Section 7)
# ---------------------------------------------------------------------------
@njit(cache=True)
def st_run_cost(J, temps, n_steps, q, pilot_sweeps, gamma0, seed, sig0, budget):
    """Simulated tempering on the ladder temps (decreasing), target
    pi(sigma, m) ∝ exp(-H(sigma)/T_m - g_m).

    Weights: (1) pilot -- one pass hot->cold with `pilot_sweeps` sweeps per
    level, g initialised by thermodynamic integration (theory note, Lemma 7.3)
        g_{m+1} - g_m ≈ -(beta_{m+1} - beta_m) (Ebar_m + Ebar_{m+1}) / 2;
    (2) stochastic approximation (SAMC type) during the run:
        g_{m_t} <- g_{m_t} + gamma_t,  gamma_t = gamma0 * t0 / max(t0, t).
    The pilot's proposals count towards n_steps.  The run also stops once its
    cost reaches `budget` units (np.inf for no limit).
    Returns best energy, cost, fraction of time per level."""
    np.random.seed(seed)
    N = J.shape[0]; Mt = temps.shape[0]
    beta = 1.0 / temps
    sig = sig0.copy(); h = J @ sig; e = _energy(J, sig)
    best = e; nacc = 0
    Ebar = np.zeros(Mt); used = 0
    for m in range(Mt):
        acc = 0.0; cnt = 0
        for _ in range(pilot_sweeps * N):
            i = np.random.randint(N)
            d = 2.0 * sig[i] * h[i]
            if d <= 0.0 or np.random.random() < np.exp(-d * beta[m]):
                _flip(J, sig, h, i); e += d; nacc += 1
                if e < best:
                    best = e
            acc += e; cnt += 1; used += 1
        Ebar[m] = acc / cnt
    g = np.zeros(Mt)
    for m in range(Mt - 1):
        g[m + 1] = g[m] - (beta[m + 1] - beta[m]) * 0.5 * (Ebar[m] + Ebar[m + 1])
    m = Mt - 1; t0 = 10.0 * N * Mt; t = 0
    occ = np.zeros(Mt)
    while used < n_steps:
        used += 1; t += 1
        if np.random.random() < q:
            mp = m + (1 if np.random.random() < 0.5 else -1)
            if 0 <= mp < Mt:
                la = -(beta[mp] - beta[m]) * e - g[mp] + g[m]
                if la >= 0.0 or np.random.random() < np.exp(la):
                    m = mp
        else:
            i = np.random.randint(N)
            d = 2.0 * sig[i] * h[i]
            if d <= 0.0 or np.random.random() < np.exp(-d * beta[m]):
                _flip(J, sig, h, i); e += d; nacc += 1
                if e < best:
                    best = e
        g[m] += gamma0 * t0 / max(t0, t)
        occ[m] += 1.0
        if t % N == 0 and 1.0 + (used + N * nacc) / (N * N) >= budget:
            break
    cost = 1.0 + (used + N * nacc) / (N * N)
    return best, cost, occ / max(occ.sum(), 1.0)


@njit(cache=True, parallel=True)
def st_batch(J, temps, n_steps, q, pilot_sweeps, gamma0, seeds, sig0s):
    R = seeds.shape[0]
    bst = np.empty(R)
    for r in prange(R):
        b, _, _ = st_run_cost(J, temps, n_steps, q, pilot_sweeps, gamma0, seeds[r], sig0s[r], np.inf)
        bst[r] = b
    return bst


# ---------------------------------------------------------------------------
# Descent
# ---------------------------------------------------------------------------
@njit(cache=True)
def greedy_polish(J, sig):
    """Single-flip descent to a 1-flip local minimum (deterministic sweep
    order, first improvement)."""
    sig = sig.copy(); h = J @ sig; N = sig.shape[0]
    improved = True
    while improved:
        improved = False
        for i in range(N):
            if sig[i] * h[i] < 0.0:
                _flip(J, sig, h, i); improved = True
    return sig


@njit(cache=True)
def msd_run(J, budget, seed):
    """Multi-start descent: random state, 1-flip descent to a local minimum,
    repeat until `budget` units are spent; returns best energy, cost, starts."""
    np.random.seed(seed)
    N = J.shape[0]
    best = np.inf; ops = 0.0; starts = 0
    sig = np.empty(N)
    while True:
        for i in range(N):
            sig[i] = 1.0 if np.random.random() < 0.5 else -1.0
        h = J @ sig; ops += N * N
        improved = True
        while improved:
            improved = False
            ops += N
            for i in range(N):
                if sig[i] * h[i] < 0.0:
                    _flip(J, sig, h, i); ops += N; improved = True
        e = -0.5 * (sig @ h); ops += N
        starts += 1
        if e < best:
            best = e
        if ops / (N * N) >= budget:
            break
    return best, ops / (N * N), starts
