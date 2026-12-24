"""Regenerate every figure (figures/*.pdf) and LaTeX table (report/tab_*.tex)
from results/*.json.  Each block runs only if its result file exists.
While experiments are running, call with NUMBA_NUM_THREADS=1."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
from common import *
from schedules import FAMILIES

REPORT = os.path.join(ROOT, "report")
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.4,
})
C = {"constant": "#7f7f7f", "logarithmic": "#d62728", "geometric": "#1f77b4",
     "linear": "#2ca02c", "lundy_mees": "#9467bd", "adaptive": "#ff7f0e",
     "tempering": "#8c564b", "learned": "#e377c2"}
LABEL = {"constant": "constant $T$", "logarithmic": r"logarithmic $\gamma/\log(k+2)$",
         "geometric": "geometric", "linear": "linear", "lundy_mees": "Lundy--Mees",
         "adaptive": "adaptive (Aarts--van Laarhoven)", "tempering": "simulated tempering"}
SHORT = {"constant": "constant", "logarithmic": "logarithmic", "geometric": "geometric",
         "linear": "linear", "lundy_mees": "Lundy--Mees", "adaptive": "adaptive",
         "tempering": "tempering"}
WIDE = {"tab_e2.tex", "tab_e5a.tex", "tab_e6.tex", "tab_e6kw.tex"}


def have(name):
    return os.path.exists(os.path.join(RESULTS, name + ".json"))


def savefig(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def write(name, text):
    if name in WIDE:   # scale wide tables to the text width
        text = text.replace("\\begin{tabular}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}", 1)
        text = text.replace("\\end{tabular}", "\\end{tabular}}", 1)
    os.makedirs(REPORT, exist_ok=True)
    with open(os.path.join(REPORT, name), "w") as f:
        f.write(text)


# ---------------------------------------------------------------- E0
if have("e0_landscape"):
    d = load("e0_landscape")
    Ns = sorted(int(k) for k in d)
    A = {n: np.array(d[str(n)]) for n in Ns}
    med = lambda c: [np.median(A[n][:, c]) for n in Ns]
    q = lambda c, p: [np.quantile(A[n][:, c], p) for n in Ns]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ax[0].plot(Ns, med(0), "o-", ms=3, color=C["logarithmic"], label="Hajek $d^*$")
    ax[0].fill_between(Ns, q(0, .25), q(0, .75), color=C["logarithmic"], alpha=.2)
    ax[0].plot(Ns, med(1), "s-", ms=3, color="k", label="Chang $rL$")
    ax[0].set_yscale("log"); ax[0].set_xlabel("$N$"); ax[0].legend(); ax[0].set_title("critical constants")
    ax[1].plot(Ns, med(4), "o-", ms=3, color=C["geometric"])
    ax[1].fill_between(Ns, q(4, .25), q(4, .75), color=C["geometric"], alpha=.2)
    ax[1].set_yscale("log"); ax[1].set_xlabel("$N$"); ax[1].set_title(r"local minima (up to $\sigma\mapsto-\sigma$)")
    ax[2].plot(Ns, med(2), "o-", ms=3, color=C["adaptive"])
    ax[2].fill_between(Ns, q(2, .25), q(2, .75), color=C["adaptive"], alpha=.2)
    ax[2].set_yscale("log"); ax[2].set_xlabel("$N$"); ax[2].set_title("difficulty $D$")
    fig.tight_layout(); savefig(fig, "e0_landscape")

    def ratio(n):
        a = A[n][A[n][:, 0] > 0]
        return np.median(a[:, 1] / a[:, 0])
    rows = "\n".join(
        f"{n} & {len(A[n])} & {np.median(A[n][:,0]):.3f} & {np.median(A[n][:,1]):.1f} & {ratio(n):.0f} & "
        f"{np.median(A[n][:,2]):.2f} & {np.median(A[n][:,4]):.0f} & {np.mean(A[n][:,5]):.4f}\\\\"
        for n in Ns if n % 2 == 0 or n == 13)
    write("tab_landscape.tex", r"""\begin{figure}[h]\centering\includegraphics[width=\linewidth]{../figures/e0_landscape.pdf}
\caption{Exact landscape statistics against $N$ (median and interquartile band). Chang's constant $rL$ exceeds Hajek's $d^*$ by about two orders of magnitude, and the gap widens with $N$: $r=N$ and $L$ grows like $\sqrt N$, while $d^*$ grows slowly.}\label{fig:e0}\end{figure}
\begin{table}[h]\centering\small
\begin{tabular}{rrrrrrrr}\toprule
$N$ & inst. & $d^*$ & $rL$ & $rL/d^*$ & $D$ & \#loc.\ min. & mean $h_*/N$\\\midrule
""" + rows + r"""
\bottomrule\end{tabular}
\caption{Medians over random instances ($rL/d^*$ over the instances with $d^*>0$, i.e.\ with at least one non-global local minimum). The last column is the sample mean of $h_*/N$, to be compared with the limit $-0.7632$; finite-size corrections are large at these sizes.}\label{tab:e0}\end{table}
""")
    print("E0 done")

# ---------------------------------------------------------------- E1
if have("e1_asymptotics"):
    d1 = load("e1_asymptotics")
    k = np.array(d1["stages"]); n = k * d1["L"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    cmap = {0.25: "#fdae61", 0.5: "#f46d43", 1.0: "#d73027", 2.0: "#4575b4", 4.0: "#74add1", "rL": "k"}
    for j, start in enumerate(["uniform", "deep_well"]):
        for m in [0.25, 0.5, 1.0, 2.0, 4.0, "rL"]:
            r = d1["runs"][f"{start}|{m}"]
            lab = r"$\gamma=rL$" if m == "rL" else rf"$\gamma={m:g}\,d^*$"
            ax[j].loglog(n, r["fail"], color=cmap[m], label=lab)
            if start == "uniform" and m in (1.0, 2.0):
                ax[j].loglog(n, r["eq"], ":", color=cmap[m], lw=1)
        r = d1["runs"][f"{start}|1.0"]["fail"]
        ref = r[-1] * (n / n[-1]) ** (-d1["gap"] / d1["dstar"])
        ax[j].loglog(n[n > 1e4], ref[n > 1e4], "--", color="gray", lw=1, label=r"slope $-\Delta/d^*$")
        ax[j].set_xlabel("proposals $n$")
        ax[j].set_title("uniform start $\\nu_0$" if start == "uniform" else "start at the deepest non-global minimum")
    ax[0].set_ylabel(r"$\mathbb{P}(X_n\notin\mathcal{S}_*)$")
    ax[1].legend(loc="lower left", ncol=2)
    ax[0].set_ylim(5e-3, 1.3)
    fig.tight_layout(); savefig(fig, "e1_log_schedules")
    print("E1 done")

# ---------------------------------------------------------------- E2
E2 = {}
if have("e2_fixed_budget"):
    dd = load("e2_fixed_budget"); E2 = dd["res"]; L2 = dd["L"]
    Ks = sorted({int(k.split("|")[0]) for k in E2})
    fams = ["constant", "logarithmic", "linear", "lundy_mees", "adaptive", "geometric"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for j, crit in enumerate(["final", "hit"]):
        for fam in fams:
            ks = [K for K in Ks if f"{K}|{crit}|{fam}" in E2]
            if not ks:
                continue
            y = [E2[f"{K}|{crit}|{fam}"]["fail"] for K in ks]
            plot = ax[j].loglog if crit == "final" else ax[j].semilogy
            plot(np.array(ks) * L2, y, "o-", ms=3, color=C[fam], label=LABEL[fam])
        ax[j].set_xlabel("budget $n$ (proposals)")
    if have("e1_asymptotics") and len(Ks) >= 3 and f"{Ks[-1]}|final|linear" in E2:
        x = np.array([Ks[-3], Ks[-1]]) * L2
        yg = E2[f"{Ks[-1]}|final|linear"]["fail"]
        ax[0].loglog(x, yg * 0.6 * (x / x[-1]) ** (-1 / d1["difficulty"]), "--", color="gray", lw=1,
                     label=r"slope $-1/D$ (Catoni)")
        ax[0].loglog(x, yg * 1.7 * (x / x[-1]) ** (-d1["gap"] / d1["dstar"]), ":", color="k", lw=1,
                     label=r"slope $-\Delta/d^*$ (best log)")
    ax[0].set_title(r"final: optimal $\mathbb{P}(X_n\notin\mathcal{S}_*)$ (log--log)")
    ax[1].set_title(r"hit: optimal $\mathbb{P}(\tau_{\mathcal{S}_*}>n)$ (semi-log)")
    ax[0].set_ylabel("optimal failure in the family")
    ax[0].legend(loc="lower left", fontsize=6.2)
    fig.tight_layout(); savefig(fig, "e2_fixed_budget")

    from exact import evolve_adaptive
    J_, st_ = exact_instance(); M_ = len(st_["E"])
    Kshow = [k for k in (100, 1000) if f"{k}|final|geometric" in E2]
    if Kshow:
        fig, ax = plt.subplots(1, len(Kshow), figsize=(7.2, 2.6), squeeze=False)
        for j, K in enumerate(Kshow):
            for crit, ls in (("final", "-"), ("hit", "--")):
                for fam in ["logarithmic", "geometric", "linear", "lundy_mees", "constant", "adaptive"]:
                    key = f"{K}|{crit}|{fam}"
                    if key not in E2:
                        continue
                    th = E2[key]["theta"]
                    if fam == "adaptive":
                        _, temps = evolve_adaptive(st_["E"], st_["nb"], th[0], th[1], K, L2,
                                                   np.full(M_, 1.0 / M_), st_["gs"], crit == "hit")
                    else:
                        temps = FAMILIES[fam][0](*th, K)
                    ax[0, j].semilogy(np.arange(K), temps, ls, color=C[fam], lw=1.1,
                                      label=LABEL[fam] if crit == "final" else None)
            ax[0, j].set_title(f"$K={K}$ stages, $n={K*L2}$")
            ax[0, j].set_xlabel("stage $k$"); ax[0, j].set_ylabel("$T_k$")
        ax[0, 0].legend(fontsize=6)
        fig.tight_layout(); savefig(fig, "e2_shapes")

    rows = []
    for K in Ks:
        cells = []
        for crit in ("final", "hit"):
            vals = {fam: E2.get(f"{K}|{crit}|{fam}", {}).get("fail", np.nan) for fam in fams}
            b = np.nanmin(list(vals.values()))
            cells += [("\\textbf{%.2e}" if v <= b * 1.001 else "%.2e") % v for v in vals.values()]
        rows.append(f"{K*L2} & " + " & ".join(cells) + r"\\")
    head = " & ".join(["const", "log", "lin", "LM", "adapt", "geom"])
    write("tab_e2.tex", r"""\begin{table}[h]\centering\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{r|rrrrrr|rrrrrr}\toprule
& \multicolumn{6}{c|}{final: $\mathbb P(X_n\notin\mathcal S_*)$} & \multicolumn{6}{c}{hit: $\mathbb P(\tau_{\mathcal S_*}>n)$}\\
$n$ & """ + head + " & " + head + r"""\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\caption{Exact optimal failure probability within each family (bold: within $0.1\%$ of the best family at that budget and criterion). $n=KL$, $L=N=13$.}\label{tab:e2}\end{table}
""")
    print("E2 done")

# ---------------------------------------------------------------- E3
if have("e3_learned_schedule"):
    d = load("e3_learned_schedule")
    K = d["K"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for j, crit in enumerate(("final", "hit")):
        key = f"{crit}|adam|0.03"
        if key not in d["runs"]:
            continue
        ax[j].semilogy(np.arange(K), d["runs"][key]["temps"], color=C["learned"], lw=1, label="learned (Adam)")
        if f"{K}|{crit}|geometric" in E2:
            th = E2[f"{K}|{crit}|geometric"]["theta"]
            ax[j].semilogy(np.arange(K), FAMILIES["geometric"][0](*th, K), "--", color=C["geometric"], label="best geometric")
        ax[j].semilogy(np.arange(K), d["init"], ":", color="gray", label="initialisation")
        ax[j].set_xlabel("stage $k$"); ax[j].set_ylabel("$T_k$")
    ax[0].set_title("learned schedule, final criterion"); ax[1].set_title("learned schedule, hit criterion")
    ax[0].legend(fontsize=6.5)
    fstar = {c: min(min(r["hist"]) for k, r in d["runs"].items() if k.startswith(c)) for c in ("final", "hit")
             if any(k.startswith(c) for k in d["runs"])}
    for key, r in d["runs"].items():
        crit, opt, lr = key.split("|")
        ax[2].semilogy(np.array(r["hist"]) / fstar[crit] - 1 + 1e-6,
                       color=C["learned"] if opt == "adam" else ("#17becf" if lr == "3.0" else "#bcbd22"),
                       ls="-" if crit == "final" else "--", lw=1,
                       label=f"{'Adam' if opt=='adam' else 'Nesterov'} $\\eta$={lr}" if crit == "final" else None)
    ax[2].set_xlabel("iteration"); ax[2].set_ylabel(r"$f_t/f_\star-1$")
    ax[2].set_title("optimisation (solid final, dashed hit)"); ax[2].legend(fontsize=6)
    fig.tight_layout(); savefig(fig, "e3_learned")
    print("E3 done")

# ---------------------------------------------------------------- E4
if have("e4_tempering_exact") and E2:
    d = load("e4_tempering_exact")
    Ks = d["Ks"]; L4 = d["L"]; n = np.array(Ks) * L4
    stv = {k: np.array(v) for k, v in d["st"].items()}
    cst = {float(k): np.array(v) for k, v in d["const"].items()}
    best_st = np.min(np.array(list(stv.values())), axis=0)
    arg_st = [min(stv, key=lambda k: stv[k][i]) for i in range(len(Ks))]
    best_c = np.min(np.array(list(cst.values())), axis=0)
    arg_c = [min(cst, key=lambda k: cst[k][i]) for i in range(len(Ks))]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].loglog(n, best_c, "o-", ms=3, color=C["constant"], label="best constant-$T$ Metropolis")
    ax[0].loglog(n, best_st, "o-", ms=3, color=C["tempering"], label="best simulated tempering (ideal weights)")
    for fam in ["geometric", "logarithmic"]:
        y = [E2.get(f"{K}|hit|{fam}", {}).get("fail", np.nan) for K in Ks]
        ax[0].loglog(n, y, "o--", ms=3, color=C[fam], label=f"best {SHORT[fam]} annealing (hit)")
    from exact import evolve as _ev
    J_, st_ = exact_instance(); M_ = len(st_["E"])
    y = []
    for K in Ks:
        th = E2[f"{K}|final|geometric"]["theta"]
        y.append(_ev(st_["E"], st_["nb"], FAMILIES["geometric"][0](*th, K), L4, np.full(M_, 1.0 / M_),
                     st_["gs"], absorb=True, record=[K - 1])[0][0])
    ax[0].loglog(n, y, "x:", ms=4, color=C["geometric"], label="final-optimal geometric schedule, scored by hit")
    print("hit failure of final-optimal geometric:", np.array(y))
    ax[0].set_xlabel("budget $n$"); ax[0].set_ylabel(r"$\mathbb{P}(\tau_{\mathcal{S}_*}>n)$"); ax[0].legend(fontsize=6)
    Ts = np.array(sorted(cst)); i = 3
    ref = best_c[i]
    ax[1].loglog(Ts, [cst[T][i] / ref for T in Ts], "o-", ms=2.5, color=C["constant"], label="constant $T$")
    for key, col in (("0.45|1.0|6|0.1", "#c49c94"), ("0.2|2.0|6|0.1", "#8c564b"), ("0.1|4.0|12|0.1", "#5a3a2a")):
        tmin, tmax, Mt, q = key.split("|")
        ax[1].hlines(stv[key][i] / ref, float(tmin), float(tmax), color=col, lw=2.2,
                     label=f"ST ladder [{tmin}, {tmax}], $M$={Mt}")
    ax[1].set_xlabel("$T$ (for ST: ladder range)"); ax[1].set_ylabel("failure / optimal failure")
    ax[1].set_title(f"robustness at $n={n[i]}$"); ax[1].legend(fontsize=6)
    fig.tight_layout(); savefig(fig, "e4_tempering")
    rows = "\n".join(
        f"{n[i]} & {best_c[i]:.2e} & {arg_c[i]:.3f} & {best_st[i]:.2e} & " + " / ".join(arg_st[i].split("|")) + r"\\"
        for i in range(len(Ks)))
    write("tab_e4.tex", r"""\begin{table}[h]\centering\small
\begin{tabular}{rrrrl}\toprule
$n$ & best const. & $T$ & best ST & $T_{\min}$ / $T_{\max}$ / $M$ / $q$\\\midrule
""" + rows + r"""
\bottomrule\end{tabular}
\caption{Hitting failure $\mathbb P(\tau_{\mathcal S_*}>n)$ of constant-temperature Metropolis (30 temperatures) and of ideal simulated tempering (72 ladders), each optimised over its grid.}\label{tab:e4}\end{table}
""")
    print("E4 done")

# ---------------------------------------------------------------- E7
if have("e7_robustness") and len(load("e7_robustness")) >= 3:
    rows = load("e7_robustness")
    fam_f = ["logarithmic", "linear", "lundy_mees", "geometric"]
    fam_h = ["constant", "logarithmic", "linear", "lundy_mees", "geometric", "tempering"]

    def summary(crit, fams):
        F = np.array([[r[f"{crit}|{f}"][0] for f in fams] for r in rows])
        ratio = F / F.min(axis=1, keepdims=True)
        wins = np.bincount(np.argmin(F, axis=1), minlength=len(fams))
        return np.exp(np.mean(np.log(ratio), axis=0)), wins
    gf, wf = summary("final", fam_f); gh, wh = summary("hit", fam_h)
    lines = []
    for i in range(len(fam_h)):
        left = f"{SHORT[fam_f[i]]} & {gf[i]:.2f} & {wf[i]} & " if i < len(fam_f) else " & & & "
        lines.append(left + f"{SHORT[fam_h[i]]} & {gh[i]:.3g} & {wh[i]}" + r"\\")
    write("tab_e7.tex", r"""\begin{table}[h]\centering\small
\begin{tabular}{lrr|lrr}\toprule
\multicolumn{3}{c|}{final criterion} & \multicolumn{3}{c}{hit criterion}\\
family & geo-mean ratio & wins & family & geo-mean ratio & wins\\\midrule
""" + "\n".join(lines) + r"""
\bottomrule\end{tabular}
\caption{""" + f"{len(rows)}" + r""" random instances ($N=12$, $n=300\cdot12$). For each instance, the failure probability of each optimised family is divided by the best one; the table gives the geometric mean of that ratio over instances ($1$ = always best) and the number of instances won. Families are optimised on a $10\times10$ log-grid only (no refinement); in the hitting columns the two-parameter families cannot represent $T_0=T_f$ exactly, which explains their ratios $\approx2$ against constant temperature.}\label{tab:e7}\end{table}
""")
    ds = np.array([r["dstar"] for r in rows]); gam = np.array([r["final|logarithmic"][1][0] for r in rows])
    Dd = np.array([r["D"] for r in rows]); gp = np.array([r["gap"] for r in rows])
    ok = (ds > 0) & (Dd > 0)
    rho = (ds[ok] / gp[ok]) / Dd[ok]
    Ff = np.array([[r[f"final|{f}"][0] for f in fam_f] for r in rows])
    logr = (Ff[:, 0] / Ff[:, 1:].min(axis=1))[ok]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax[0].loglog(ds[ok], gam[ok], "o", ms=4, color=C["logarithmic"])
    lim = [0.015, 4]
    ax[0].loglog(lim, lim, "k--", lw=0.8, label=r"$\gamma=d^*$")
    ax[0].set_xlim(0.15, 3); ax[0].set_ylim(lim)
    ax[0].xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2])); ax[0].xaxis.set_minor_locator(NullLocator())
    ax[0].xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax[0].set_xlabel("Hajek $d^*$"); ax[0].set_ylabel(r"optimal $\gamma$ at $n=3600$"); ax[0].legend(fontsize=6.5)
    ax[0].set_title("logarithmic family, final criterion")
    ax[1].loglog(rho, logr, "o", ms=4, color=C["geometric"])
    ax[1].axhline(1, color="k", lw=0.8, ls="--")
    ax[1].set_xlabel(r"exponent ratio $(d^*/\Delta)\,/\,D$"); ax[1].set_ylabel("log failure / best tuned failure")
    ax[1].set_title("loss of logarithmic cooling vs theory")
    fig.tight_layout(); savefig(fig, "e7_gamma_vs_dstar")
    print("E7 done")

# ---------------------------------------------------------------- E5
if have("e5a_schedules_N256"):
    d = load("e5a_schedules_N256")
    Ks = d["Ks"]; res = d["res"]
    fams = [f for f in ["constant", "logarithmic", "linear", "lundy_mees", "adaptive", "geometric", "tempering"]
            if any(f"{K}|{f}" in res for K in Ks)]
    allbest = np.min([np.array(v["best"]).min(axis=1) for v in res.values()], axis=0)
    lines = []
    for fam in fams:
        cells = []
        for K in Ks:
            key = f"{K}|{fam}"
            if key not in res:
                cells.append("-- & --"); continue
            m = np.array(res[key]["best"]).mean(axis=1)
            ex = 1e3 * (m - allbest)
            cells.append(f"{m.mean():.4f} & {ex.mean():.1f} $\\pm$ {ex.std(ddof=1)/np.sqrt(len(ex)):.1f}")
        lines.append(f"{LABEL[fam].split(' (')[0]} & " + " & ".join(cells) + r"\\")
    write("tab_e5a.tex", r"""\begin{table}[h]\centering\scriptsize
\begin{tabular}{l""" + "rr" * len(Ks) + r"""}\toprule
& """ + " & ".join(f"\\multicolumn{{2}}{{c}}{{$K={K}$ sweeps}}" for K in Ks) + r"""\\
schedule & """ + " & ".join(["$e$ & excess"] * len(Ks)) + r"""\\\midrule
""" + "\n".join(lines) + r"""
\bottomrule\end{tabular}
\caption{$N=256$, 8 test instances $\times$ 8 runs. $e$: mean best energy per spin. Excess: $10^3\times$ (mean best energy per spin $-$ best energy per spin ever found on that instance), averaged over instances, $\pm$ one standard error of this \emph{paired} difference. Parameters tuned on a separate instance.}\label{tab:e5a}\end{table}
""")
    fig, ax = plt.subplots(1, 1, figsize=(3.6, 2.7))
    for fam in fams:
        ks = [K for K in Ks if f"{K}|{fam}" in res]
        y = [np.mean(np.array(res[f"{K}|{fam}"]["best"]).mean(axis=1) - allbest) for K in ks]
        ax.loglog(ks, np.maximum(y, 1e-5), "o-", ms=3, color=C[fam], label=LABEL[fam].split(" (")[0])
    ax.set_xlabel("sweeps $K$"); ax.set_ylabel("excess energy per spin"); ax.legend(fontsize=6)
    fig.tight_layout(); savefig(fig, "e5a_schedules")
    print("E5a done")

if have("e5b_parisi") and len(load("e5b_parisi")["res"]) >= 3:
    d = load("e5b_parisi")
    Ns = np.array(sorted(int(k) for k in d["res"]))
    m = np.array([np.mean(d["res"][str(n)]) for n in Ns])
    se = np.array([np.std(d["res"][str(n)]) / np.sqrt(len(d["res"][str(n)])) for n in Ns])
    x = Ns ** (-2.0 / 3.0); W = 1 / se ** 2
    A = np.vstack([np.ones_like(x), x]).T
    cov = np.linalg.inv(A.T @ (W[:, None] * A)); coef = cov @ (A.T @ (W * m))
    fig, ax = plt.subplots(1, 1, figsize=(3.6, 2.7))
    ax.errorbar(x, m, yerr=se, fmt="o", ms=3, color=C["geometric"], label="SA, best of 4 runs, $2\\cdot10^4$ sweeps")
    xx = np.linspace(0, x.max() * 1.05, 50)
    ax.plot(xx, coef[0] + coef[1] * xx, "--", color=C["geometric"], lw=1,
            label=f"fit $e_\\infty={coef[0]:.4f}\\pm{np.sqrt(cov[0,0]):.4f}$")
    ax.axhline(d["parisi"], color="k", lw=0.8, label="Parisi $-0.7632$")
    ax.set_xlabel("$N^{-2/3}$"); ax.set_ylabel("$\\min H/N$"); ax.legend(fontsize=6.5)
    for n_, xv, mv in zip(Ns, x, m):
        ax.annotate(str(n_), (xv, mv), fontsize=6, xytext=(3, 3), textcoords="offset points")
    fig.tight_layout(); savefig(fig, "e5b_parisi")
    write("tab_e5b.tex", "%% generated\n\\newcommand{\\einf}{%.4f}\\newcommand{\\einfse}{%.4f}\\newcommand{\\fitslope}{%.3f}\n"
          % (coef[0], np.sqrt(cov[0, 0]), coef[1]) +
          "\\begin{table}[h]\\centering\\small\\begin{tabular}{r" + "r" * len(Ns) + "}\\toprule\n$N$ & " +
          " & ".join(map(str, Ns)) + "\\\\\\midrule\n$\\min H/N$ & " + " & ".join(f"{a:.4f}" for a in m) +
          "\\\\\n s.e. & " + " & ".join(f"{a:.4f}" for a in se) +
          "\\\\\\bottomrule\\end{tabular}\\caption{Annealed ground-state energies per spin (mean over instances of the best of 4 runs).}\\label{tab:e5b}\\end{table}\n")
    print("E5b done", coef, np.sqrt(np.diag(cov)))

# ---------------------------------------------------------------- E6
if have("e6_compare"):
    d = load("e6_compare")
    Bs = d["Bs"]; res = d["res"]
    names = ["SA", "ST", "MSD", "Adam+L2", "AdamW", "Adam", "SGD+Nesterov", "SGD+momentum", "PSO", "GA"]
    names = [nm for nm in names if all(f"{B}|{nm}" in res for B in Bs)]
    colors = {"SA": C["geometric"], "ST": C["tempering"], "MSD": "#7f7f7f", "GA": "#bcbd22", "PSO": "#17becf",
              "SGD+momentum": "#9edae5", "SGD+Nesterov": "#1a9988", "Adam": "#f7b6d2", "Adam+L2": "#e377c2", "AdamW": "#d62728"}
    best = np.min([np.array(v["e"]).min(axis=1) for v in res.values()], axis=0)
    if have("e5a_schedules_N256"):
        e5 = load("e5a_schedules_N256")["res"]
        best = np.minimum(best, np.min([np.array(v["best"]).min(axis=1) for v in e5.values()], axis=0))
    fig, ax = plt.subplots(1, 1, figsize=(6.4, 3.0))
    for nm in names:
        mm = np.array([1e3 * np.mean(np.array(res[f"{B}|{nm}"]["e"]).mean(axis=1) - best) for B in Bs])
        ax.loglog(Bs, np.maximum(mm, 0.05), "o-", ms=4, color=colors[nm], label=nm)
        for B, v in zip(Bs, mm):
            if v < 0.05:
                ax.annotate(r"found $e_{\rm best}$ in every run", (B, 0.05), fontsize=6, xytext=(-95, 6),
                            textcoords="offset points", color=colors[nm])
    ax.set_xlabel("budget $B$ ($N^2$ operations)"); ax.set_ylabel(r"excess best energy per spin ($\times10^{-3}$)")
    ax.set_ylim(0.035, 200)
    ax.legend(ncol=2, fontsize=6.5, loc="lower left")
    fig.tight_layout(); savefig(fig, "e6_compare")
    lines = []
    for nm in names:
        cells = []
        for B in Bs:
            e = np.array(res[f"{B}|{nm}"]["e"]).mean(axis=1); ex = 1e3 * (e - best)
            cells.append(f"{e.mean():.4f} & {ex.mean():.1f} ({ex.std(ddof=1)/np.sqrt(len(ex)):.1f})")
        cB = np.mean(res[f"{Bs[-1]}|{nm}"]["cost"]) / Bs[-1]
        t = np.mean(res[f"{Bs[-1]}|{nm}"]["t"])
        lines.append(f"{nm} & " + " & ".join(cells) + f" & {cB:.2f} & {t:.2f}" + r"\\")
    write("tab_e6.tex", r"""\begin{table}[h]\centering\scriptsize\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{l""" + "rr" * len(Bs) + r"""rr}\toprule
& """ + " & ".join(f"\\multicolumn{{2}}{{c}}{{$B={B}$}}" for B in Bs) + r""" & \multicolumn{2}{c}{at $B=10^4$}\\
method & """ + " & ".join(["$e$ & excess"] * len(Bs)) + r""" & cost$/B$ & s/run\\\midrule
""" + "\n".join(lines) + r"""
\bottomrule\end{tabular}
\caption{$N=256$, equal measured cost. $e$: mean best $H/N$ over 8 test instances $\times$ 4 seeds; excess: $10^3\times(e-e_{\rm best})$ with $e_{\rm best}$ the best value ever found on that instance, paired standard error in brackets. Lower is better.}\label{tab:e6}\end{table}
""")

    def fmt(kw):
        out = []
        for a, b in kw.items():
            if a == "_B":
                continue
            a2 = {"_K": "sweeps", "run_len": "restart", "lr": r"$\eta$", "wd": r"$\lambda$", "pm": "$p_mN$",
                  "vmax": r"$v_{\max}$", "Tmin": r"$T_{\min}$", "Tmax": r"$T_{\max}$", "T0": "$T_0$", "Tf": "$T_f$",
                  "Mt": "$M$"}.get(a, a)
            if a == "pm":
                b = b * d["N"]
            out.append(f"{a2}={b:g}")
        return ", ".join(out) if out else "--"
    kws = "\n".join(f"{nm} & " + " & ".join(fmt(res[f'{B}|{nm}']['kw']) for B in Bs) + r"\\" for nm in names)
    write("tab_e6kw.tex", r"""\begin{table}[h]\centering\scriptsize
\begin{tabular}{l""" + "l" * len(Bs) + r"""}\toprule
method & """ + " & ".join(f"$B={B}$" for B in Bs) + r"""\\\midrule
""" + kws + r"""
\bottomrule\end{tabular}
\caption{Hyper-parameters selected on the tuning instance. For SA the number of sweeps is calibrated to the budget; for ST it is the pilot-length parameter (the chain stops when the budget is spent). GA population and PSO swarm are capped at $B/4$.}\label{tab:e6kw}\end{table}
""")
    print("E6 done")
