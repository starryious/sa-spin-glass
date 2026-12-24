# Simulated annealing on the Sherrington–Kirkpatrick spin glass

A project on simulated annealing (Chang, *Stochastic Processes*, §2.5), with
simulated tempering, and a comparison with a genetic algorithm, particle swarm,
SGD + momentum / Nesterov, Adam and AdamW, all on one problem.

**Application.** Ground states of the Sherrington–Kirkpatrick spin glass,
`H(σ) = -N^{-1/2} Σ_{i<j} g_ij σ_i σ_j` on `{-1,1}^N` with i.i.d. standard Gaussian couplings.
Chang's own examples are the travelling salesman problem and Geman–Geman image restoration.

## Status

- [x] **Theory**: [`theory/theory.pdf`](theory/theory.pdf), source [`theory/theory.tex`](theory/theory.tex).
- [x] **Code**: [`src/`](src) (model, exact law, Monte Carlo, baselines) and [`experiments/`](experiments).
- [x] **Experiments**: [`report/experiments.pdf`](report/experiments.pdf); raw results in [`results/`](results).

## Layout
```
theory/        theory note (LaTeX + PDF) and numerical cross-checks of its propositions
src/sk.py      SK instances, quotient by σ ↦ -σ, exact landscape (d*, rL, D, gap) by union–find
src/exact.py   exact law and hitting-time evolution, adjoint gradient, exact simulated tempering
src/mc.py      numba Monte Carlo: annealing, adaptive annealing, tempering (SAMC weights), descent
src/schedules.py   constant, logarithmic, geometric, linear, Lundy–Mees
src/baselines.py   GA, PSO, SGD+momentum, Nesterov, Adam, Adam+L2, AdamW; multilinear rounding
experiments/   e0 … e7, validate.py, make_figures.py, run_all.sh
results/       JSON outputs and logs        figures/   PDF figures        report/   experiment report
```

## Reproduce
```bash
pip install numpy scipy matplotlib numba
cd experiments && ./run_all.sh          # about 2.5 h on 4 cores; commits and pushes results as it goes
python3 validate.py && python3 make_figures.py
cd ../report && latexmk -pdf experiments.tex
```

## Main experimental findings
1. **Hajek vs Chang.** The threshold for `T_k = γ / log(k+2)` is Hajek's critical depth `d*`, computed exactly.
   Below it the chain is trapped; at `γ = d*/4`, 98% of chains started in the deepest well never escape.
   Chang's sufficient constant `rL` is 125–170 × `d*` for N = 13…22, so annealing with it is a random walk.
2. **Fixed budget.** Horizon-tuned schedules (linear, geometric, Lundy–Mees, adaptive) beat logarithmic cooling.
   - The size of the gain follows Catoni's exponent ratio `(d*/Δ)/D`.
   - The finite-horizon optimal `γ` is ≈ `d*` (median ratio 0.96 over 20 instances).
   - A free-form schedule learned by Adam on the exact gradient improves the best family by 4.5%.
3. **The criterion decides everything** (Chang's Exercise [2.15]).
   For the best state seen, the optimal schedule at N = 13 is a *constant* temperature.
   At n = 39 000 its failure is `10^-63`, against `0.06` for the best final-state annealing.
4. **Simulated tempering** loses to a well-chosen constant T at N = 13, but caps the loss when T is chosen badly.
   At N = 256 it is the best method on long runs.
5. **Equal measured cost at N = 256.**
   - SA and simulated tempering beat everything else.
   - GA and PSO do no better than random restarts + descent.
   - SGD+momentum, Nesterov and Adam compete only once an annealed weight decay acts as an entropic temperature, and there coupled L2 inside Adam beats AdamW.
6. **Parisi constant.** The annealed ground-state energy extrapolates to `-0.7613 ± 0.0008`, against Parisi's `-0.7632`.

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
