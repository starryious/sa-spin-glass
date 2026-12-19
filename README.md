# Simulated annealing on the Sherrington–Kirkpatrick spin glass

A project on simulated annealing (Chang, *Stochastic Processes*, §2.5), with
simulated tempering, and a comparison with a genetic algorithm, particle swarm,
SGD + momentum / Nesterov, Adam and AdamW, all on one problem.

**Application.** Ground states of the Sherrington–Kirkpatrick spin glass,
`H(σ) = -N^{-1/2} Σ_{i<j} g_ij σ_i σ_j` on `{-1,1}^N` with i.i.d. standard Gaussian couplings.
Chang's own examples are the travelling salesman problem and Geman–Geman image restoration.

## Status

- [x] **Theory**: [`theory/theory.pdf`](theory/theory.pdf), source [`theory/theory.tex`](theory/theory.tex).
- [ ] **Experiments**: exact-law study at N ≈ 13, large-N Monte Carlo, and the equal-cost comparison.
  These are to be rebuilt; the files of an earlier run were lost.

## The theory note in brief

1. **Gibbs family.**
   - Chang's Fact (2.18) is proved with a rate.
   - Chang's Lemma (2.33) is proved in a sharper form: off the ground states, `β ↦ α_{1/β}(σ)` is unimodal.
2. **Chang's Main Theorem (2.23) on the SK hypercube.**
   - A complete proof via Dobrushin's coefficient, with `r = N`.
   - Through the quotient chain `σ ↦ -σ`, the sufficient constant drops from `N L` to `⌊N/2⌋ L`.
3. **Constants.**
   - An elementary bound `d* ≤ ⌊N/4⌋ L`, so Chang-type constants are always at least 2–4 × Hajek's critical depth `d*`.
   - Hajek's sharp theorem and Catoni's finite-horizon theory are quoted.
   - Union–find computes every depth exactly.
4. **Criteria.**
   - At constant temperature the final-state probability does not tend to 1.
   - But the hitting time of the ground states has a geometric tail, and so does simulated tempering's.
   - This is a quantitative answer to Chang's Exercise [2.15].
5. **Relaxation.**
   - The multilinear relaxation on `[-1,1]^N` has no gap.
   - Almost surely, its local minima are exactly the 1-flip local minima of the discrete problem, and every interior critical point is a strict saddle.
   - Hence first-order methods without decay amount to greedy descent, while weight decay acts as a mean-field entropic temperature (Adam + L2 vs AdamW).

Notation and proof style follow the author's probability charter. Statements from Chang's notes
were checked against the notes; results from outside the core library are marked **[nv]**
(not verified against the local library).

[`theory/numerical_checks.py`](theory/numerical_checks.py) cross-checks four propositions on random
instances; run `python3 theory/numerical_checks.py`, which needs `numpy`.

## Build

```bash
cd theory && latexmk -pdf theory.tex
```

Requires TeX Live with `CJKutf8` (Chinese summaries). Chang's notes are not redistributed here;
they are available from the Yale STAT 251 course page.
