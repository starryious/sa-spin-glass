"""Exact evolution of the law of the annealing chain on the quotient space.

The time-n law is nu_n = nu_0 A_{T_0} ... A_{T_{n-1}} (Chang (2.21)); it is
computed by repeated vector--matrix products, with no Monte Carlo error.

Metropolis kernel with uniform single-site proposal (Chang (2.19)):
    A_T(s, t) = (1/N) exp(-(H(t)-H(s))^+ / T)   for t a neighbour of s.

Two observables (theory note, Lemma 3.3):
  * final-state failure   P(X_n not in S*)  = 1 - nu_n(gs);
  * hitting failure       P(tau_{S*} > n)   = mass of the chain killed on S*,
    with tau = inf{n in Z_+ : X_n in S*}, so the initial mass on S* is
    removed at time 0.

A schedule is piecewise constant: K stages, stage k at temperature T_k for L
proposals.  All routines use the "pull" form
    (mu A)(t) = mu(t) (1 - sum_i a_out[t,i]) + sum_i mu(nb[t,i]) a_in[t,i].
"""
import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def _weights(E, nb, T, wout, win):
    M, N = nb.shape
    invN = 1.0 / N
    for t in prange(M):
        for i in range(N):
            d = E[nb[t, i]] - E[t]
            if d > 0.0:
                wout[t, i] = np.exp(-d / T) * invN
                win[t, i] = invN
            else:
                wout[t, i] = invN
                win[t, i] = np.exp(d / T) * invN


@njit(cache=True, parallel=True)
def _pull(mu, out, nb, wout, win):
    M, N = nb.shape
    for t in prange(M):
        stay = 1.0
        acc = 0.0
        for i in range(N):
            stay -= wout[t, i]
            acc += mu[nb[t, i]] * win[t, i]
        out[t] = mu[t] * stay + acc


def evolve(E, nb, temps, L, mu0, gs, absorb=False, record=None):
    """Run K = len(temps) stages of L steps.  Returns the failure after each
    stage (only at stage indices in `record` if given) and the final law."""
    M, N = nb.shape
    wout = np.empty((M, N)); win = np.empty((M, N))
    mu = mu0.copy(); buf = np.empty_like(mu)
    if absorb:
        mu[gs] = 0.0
    K = len(temps)
    rec = np.arange(K) if record is None else np.asarray(record)
    rset = np.zeros(K, dtype=bool); rset[rec] = True
    out = []
    for k in range(K):
        _weights(E, nb, temps[k], wout, win)
        for _ in range(L):
            _pull(mu, buf, nb, wout, win)
            mu, buf = buf, mu
            if absorb:
                mu[gs] = 0.0
        if rset[k]:
            out.append(mu.sum() if absorb else 1.0 - mu[gs])
    return np.array(out), mu


def evolve_adaptive(E, nb, T0, delta, K, L, mu0, gs, absorb=False, Tmin=1e-3):
    """Aarts--van Laarhoven schedule driven by the exact law:
    T_{k+1} = T_k / (1 + T_k log(1+delta) / (3 sigma_k)),
    sigma_k = standard deviation of H under the (normalised) stage-k law."""
    M, N = nb.shape
    wout = np.empty((M, N)); win = np.empty((M, N))
    mu = mu0.copy(); buf = np.empty_like(mu)
    if absorb:
        mu[gs] = 0.0
    T = T0; temps = []; fails = []
    for k in range(K):
        temps.append(T)
        _weights(E, nb, T, wout, win)
        for _ in range(L):
            _pull(mu, buf, nb, wout, win)
            mu, buf = buf, mu
            if absorb:
                mu[gs] = 0.0
        fails.append(mu.sum() if absorb else 1.0 - mu[gs])
        p = mu / mu.sum()
        m1 = p @ E
        sd = np.sqrt(max(p @ (E - m1) ** 2, 1e-300))
        T = max(T / (1.0 + T * np.log1p(delta) / (3.0 * sd)), Tmin)
    return np.array(fails), np.array(temps)


# ---------------------------------------------------------------------------
# Exact gradient of the failure probability w.r.t. the stage temperatures
# (adjoint recursion, theory note Prop. 3.4), used to *learn* a schedule.
# ---------------------------------------------------------------------------
@njit(cache=True, parallel=True)
def _push_back(v, out, nb, wout):
    """(A v)(s) = v(s) + sum_i a_out[s,i] (v(nb[s,i]) - v(s))."""
    M, N = nb.shape
    for s in prange(M):
        acc = 0.0
        for i in range(N):
            acc += wout[s, i] * (v[nb[s, i]] - v[s])
        out[s] = v[s] + acc


@njit(cache=True, parallel=True)
def _dT_contrib(mu, v, E, nb, wout, T):
    """mu (dA/dT) v = (1/T^2) sum_s mu(s) sum_i A(s,t) (H(t)-H(s))^+ (v(t)-v(s))."""
    M, N = nb.shape
    tot = np.zeros(M)
    for s in prange(M):
        acc = 0.0
        for i in range(N):
            d = E[nb[s, i]] - E[s]
            if d > 0.0:
                acc += wout[s, i] * d * (v[nb[s, i]] - v[s])
        tot[s] = mu[s] * acc
    return tot.sum() / (T * T)


def failure_and_grad(E, nb, logT, L, mu0, gs, absorb):
    """f = failure probability after K = len(logT) stages, and df/dlogT_k.
    Stage-initial laws are checkpointed; the L laws inside a stage are
    recomputed during the backward pass."""
    M, N = nb.shape
    temps = np.exp(logT); K = len(temps)
    wout = np.empty((M, N)); win = np.empty((M, N))
    starts = np.empty((K, M))
    mu = mu0.copy(); buf = np.empty_like(mu)
    if absorb:
        mu[gs] = 0.0
    for k in range(K):
        starts[k] = mu
        _weights(E, nb, temps[k], wout, win)
        for _ in range(L):
            _pull(mu, buf, nb, wout, win)
            mu, buf = buf, mu
            if absorb:
                mu[gs] = 0.0
    f = mu.sum() if absorb else 1.0 - mu[gs]
    v = np.ones(M); v[gs] = 0.0
    grad = np.zeros(K)
    vb = np.empty(M)
    for k in range(K - 1, -1, -1):
        _weights(E, nb, temps[k], wout, win)
        laws = np.empty((L, M)); m = starts[k].copy()
        for l in range(L):
            laws[l] = m
            _pull(m, buf, nb, wout, win)
            m = buf.copy()
            if absorb:
                m[gs] = 0.0
        g = 0.0
        for l in range(L - 1, -1, -1):
            g += _dT_contrib(laws[l], v, E, nb, wout, temps[k])
            _push_back(v, vb, nb, wout)
            v = vb.copy()
            if absorb:
                v[gs] = 0.0
        grad[k] = g * temps[k]            # d/dlogT = T d/dT
    return f, grad


# ---------------------------------------------------------------------------
# Simulated tempering: exact law of the augmented chain (state, level).
# ---------------------------------------------------------------------------
@njit(cache=True, parallel=True)
def _st_step(mu, out, E, nb, wout_all, win_all, betas, g, q):
    """One step of simulated tempering (theory note, Def. 7.1); mu has shape
    (Mt, M).  With prob 1-q a Metropolis spin-flip proposal at the current
    level; with prob q a level proposal m -> m+-1 (prob 1/2 each), accepted
    with prob min(1, exp(-(beta_{m'}-beta_m) H - g_{m'} + g_m)); target
    pi(s,m) ∝ exp(-beta_m H(s) - g_m), g_m ≈ log Z(T_m)."""
    Mt, M = mu.shape
    N = nb.shape[1]
    for m in prange(Mt):
        for t in range(M):
            stay = 1.0
            acc = 0.0
            for i in range(N):
                stay -= wout_all[m, t, i]
                acc += mu[m, nb[t, i]] * win_all[m, t, i]
            spin = mu[m, t] * stay + acc
            leave = 0.0
            arrive = 0.0
            for dm in (-1, 1):
                mp = m + dm
                if 0 <= mp < Mt:
                    a_out = np.exp(min(0.0, -(betas[mp] - betas[m]) * E[t] - g[mp] + g[m]))
                    a_in = np.exp(min(0.0, -(betas[m] - betas[mp]) * E[t] - g[m] + g[mp]))
                    leave += 0.5 * a_out
                    arrive += 0.5 * a_in * mu[mp, t]
            out[m, t] = (1.0 - q) * spin + q * (mu[m, t] * (1.0 - leave) + arrive)


def st_weights(E, nb, temps):
    Mt = len(temps); M, N = nb.shape
    wout = np.empty((Mt, M, N)); win = np.empty((Mt, M, N))
    for m in range(Mt):
        _weights(E, nb, temps[m], wout[m], win[m])
    return wout, win


def st_evolve(E, nb, temps, g, q, n_steps, mu0, gs, record):
    """Hitting failure P(tau_{S*} > n) of simulated tempering (any level)."""
    betas = 1.0 / np.asarray(temps)
    wout, win = st_weights(E, nb, temps)
    mu = mu0.copy(); buf = np.empty_like(mu)
    mu[:, gs] = 0.0
    rset = set(int(r) for r in record); out = []
    for n in range(1, n_steps + 1):
        _st_step(mu, buf, E, nb, wout, win, betas, g, q)
        mu, buf = buf, mu
        mu[:, gs] = 0.0
        if n in rset:
            out.append(mu.sum())
    return np.array(out)


def log_partition(E, T):
    a = -E / T
    amax = a.max()
    return amax + np.log(np.exp(a - amax).sum())
