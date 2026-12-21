"""Revision analyses for "A World-Model Theory of Trait Anxiety" (response to reviewers).

Nothing in the parent folder is modified.  The model is imported from wm_variants.py, a copy of
../world_model_sim.py that behaves identically with default arguments and adds three switches:
  prune_rule="net"   exclude an action by its net expected value instead of by anticipated punishment
  integrate=True     plan with the mean beliefs instead of sampling a task model at each encounter
  g                  domain-general beliefs: the anxious beliefs also apply, to degree g, to any situation
                     whatever its content (weight of the anxious beliefs = sim + (1 - sim) g); in the code this
                     is implemented by mixing them into the default task representation

Sections (each writes a table to out/ and, where useful, a figure):
  S11  convergence of the utility-weighted estimator with and without the sampling floor f
  S12  why time pressure makes deliberative avoidance less consistent: bias versus sampling noise
  S13  an alternative algorithmic instance: integrating over uncertainty about the content (round 22: exclusion by net value removed)
       (S14 is in rr_general_schema.py)
Run:  python rr_analyses.py            (about one minute)
"""
import sys, json, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import wm_variants as V

OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 13,
                            "axes.linewidth": 0.8, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                            "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.default": "it"})
INK, SLATE, GRID = "#1C3040", "#6E7F8C", "#E6E1D6"
COL = {"healthy": "#7C8B96", "achievement": "#C77F16", "social_sim": "#C9645A", "social_prune": "#2F5D9E"}
NAME = {"healthy": "Normative", "achievement": "Achievement-sensitive", "social_sim": "Socially undesirable, simulator",
        "social_prune": "Socially undesirable, pruner"}
A = V.ACTIONS; I_IMP, I_WD = A.index("impress"), A.index("withdraw")


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=3); ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, lw=0.8)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ S11: convergence of the estimator
def uws_fixed(P, R, K, f, reps, rng):
    """Self-normalised importance-sampling estimate with proposal q ∝ P (|R| + f); beliefs fixed."""
    q = P * (np.abs(R) + f); q = q / q.sum()
    out = []
    for start in range(0, reps, 20000):                       # batches keep memory flat for large K
        n = min(20000, reps - start)
        idx = rng.choice(len(P), size=(n, K), p=q)
        w = P[idx] / q[idx]
        out.append((w * R[idx]).sum(1) / w.sum(1))
    return np.concatenate(out)


def s11_convergence():
    rng = np.random.default_rng(20261124)
    R0 = np.array([3.0, 0.0, -3.0]); RS = np.array([-3.0, 0.0, -6.0])
    cases = [("normative beliefs, impress", np.array(V.P_DEFAULT["impress"]), R0),
             ("normative beliefs, withdraw", np.array(V.P_DEFAULT["withdraw"]), R0),
             ("social beliefs, impress", np.array(V.P_SOCIAL["impress"]), RS),
             ("social beliefs, withdraw", np.array(V.P_SOCIAL["withdraw"]), RS)]
    Ks = [1, 2, 4, 8, 16, 64, 256, 1024]
    reps = {K: (200000 if K <= 64 else 50000 if K == 256 else 20000) for K in Ks}
    rows, res = [], {}
    for name, P, R in cases:
        exact = float(P @ R); limit0 = float(P @ R / P[R != 0].sum())
        for f in (0.0, 0.3):
            means = [float(uws_fixed(P, R, K, f, reps[K], rng).mean()) for K in Ks]
            res[f"{name} | f={f}"] = dict(K=Ks, mean=means, exact=exact)
            rows.append([name, f"{f:g}"] + [f"{m:+.2f}" for m in means] + [f"{exact:+.2f}"])
        res[f"{name} | analytic limit without floor"] = limit0
        q = P * (np.abs(R) + 0.3); q /= q.sum(); w = P / q
        res[f"{name} | weights with f=0.3 (min, max)"] = [float(w.min()), float(w.max())]
    tab = md_table(["beliefs and action", "floor $f$"] + [f"$K$ = {K}" for K in Ks] + ["exact $Q(a)$"], rows)
    (OUT / "S11_convergence.md").write_text(tab); json.dump(res, open(OUT / "S11_convergence.json", "w"), indent=1)
    print("\nS11 convergence\n" + tab)
    for k, v in res.items():
        if "limit" in k or "weights" in k: print("  ", k, np.round(v, 3))
    return res


# ------------------------------------------------------------------ S12: time pressure, bias versus noise
def s12_time_pressure(n=20000, inner=200, seed=1):
    Ks = [1, 2, 4, 8, 16, 32, 64]
    res = {}
    for agent in ("social_sim", "social_prune", "achievement", "healthy"):
        rng = np.random.default_rng(seed)
        c = V.C_T; tau = V.AGENTS[agent]["tau"]
        Pbar, Rbar = V.blended(agent, 1.0)
        P = {a: rng.dirichlet(c * Pbar[a], size=n) for a in A}
        R = Rbar + rng.normal(0, V.SIGMA_R / np.sqrt(c), size=(n, 3))
        pun = np.stack([V.expected_punishment(P[a], R) for a in A], 1)
        M = pun <= tau; none = ~M.any(1); M[none, pun[none].argmin(1)] = True

        def pol(Q):
            L = np.where(M, V.BETA * Q, -np.inf); L = L - L.max(1, keepdims=True)
            p = np.exp(L); return p / p.sum(1, keepdims=True)

        Qex = np.stack([(P[a] * R).sum(1) for a in A], 1)
        pex = pol(Qex)
        r = dict(exact=dict(q_impress=float(Qex[:, I_IMP].mean()), q_withdraw=float(Qex[:, I_WD].mean()),
                            withdraw=float(pex[:, I_WD].mean()), exposed=float(pex[:, :2].sum(1).mean())), K={})
        for K in Ks:
            draw = lambda: np.stack([V.uws_estimate(P[a], R, K, rng)[0] for a in A], 1)
            Q1, Q2 = draw(), draw()                                   # two independent occasions, same beliefs
            Qm = np.mean([draw() for _ in range(inner)], 0)           # per-encounter expectation of the estimate
            p1, p2 = pol(Q1), pol(Q2)
            gap = Q1[:, I_WD] - Q1[:, I_IMP]
            r["K"][K] = dict(
                q_impress=float(Q1[:, I_IMP].mean()), q_withdraw=float(Q1[:, I_WD].mean()),
                gap_mean=float(gap.mean()), gap_sd=float(gap.std()),
                order_reversed=float((Q1[:, I_IMP] >= Q1[:, I_WD]).mean()),
                withdraw_actual=float(p1[:, I_WD].mean()),
                withdraw_bias_only=float(pol(Qm)[:, I_WD].mean()),                     # sampling noise removed
                withdraw_noise_only=float(pol(Q1 - Qm + Qex)[:, I_WD].mean()),         # systematic shift removed
                exposed_actual=float(p1[:, :2].sum(1).mean()),
                occasion_diff=float(np.abs(p1[:, I_WD] - p2[:, I_WD]).mean()),         # same beliefs, two occasions
            )
        res[agent] = r
    json.dump(res, open(OUT / "S12_time_pressure.json", "w"), indent=1)
    s = res["social_sim"]; rows = []
    rows.append(["exact", f"{s['exact']['q_impress']:+.2f}", f"{s['exact']['q_withdraw']:+.2f}",
                 f"{s['exact']['q_withdraw'] - s['exact']['q_impress']:.2f}", "0", "0",
                 f"{s['exact']['withdraw']:.2f}", "—", "—", "0"])
    for K in reversed(Ks):
        k = s["K"][K]
        rows.append([f"$K$ = {K}", f"{k['q_impress']:+.2f}", f"{k['q_withdraw']:+.2f}", f"{k['gap_mean']:.2f}", f"{k['gap_sd']:.2f}",
                     f"{k['order_reversed']:.2f}", f"{k['withdraw_actual']:.2f}", f"{k['withdraw_bias_only']:.2f}",
                     f"{k['withdraw_noise_only']:.2f}", f"{k['occasion_diff']:.2f}"])
    tab = md_table(["simulations", "mean $\\hat Q$(impress)", "mean $\\hat Q$(withdraw)", "mean gap", "SD of gap",
                    "share of occasions on which impressing looks no worse than withdrawing",
                    "$\\pi$(withdraw), full model", "$\\pi$(withdraw), bias only", "$\\pi$(withdraw), noise only",
                    "mean change in $\\pi$(withdraw) between two occasions"], rows)
    rows2 = []
    for agent in ("social_sim", "social_prune", "achievement", "healthy"):
        r = res[agent]
        rows2.append([NAME[agent], f"{r['exact']['withdraw']:.2f}", f"{r['K'][8]['withdraw_actual']:.2f}", f"{r['K'][1]['withdraw_actual']:.2f}",
                      f"{r['K'][1]['withdraw_bias_only']:.2f}", f"{r['K'][1]['withdraw_noise_only']:.2f}",
                      f"{r['exact']['exposed']:.2f}", f"{r['K'][1]['exposed_actual']:.2f}", f"{r['K'][1]['occasion_diff']:.2f}"])
    tab2 = md_table(["agent", "$\\pi$(withdraw), exact", "$K$ = 8", "$K$ = 1", "$K$ = 1, bias only", "$K$ = 1, noise only",
                     "$\\pi$(impress or banter), exact", "$K$ = 1", "change between occasions, $K$ = 1"], rows2)
    (OUT / "S12_time_pressure.md").write_text(tab + "\n" + tab2)
    print("\nS12 time pressure (simulator)\n" + tab + "\nall agents\n" + tab2)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2)); x = np.arange(len(Ks) + 1); lab = [str(K) for K in Ks] + ["exact"]
    ax = axes[0]
    for key, name, ls in (("q_impress", "impress", "-"), ("q_withdraw", "withdraw", "--")):
        ax.plot(x, [s["K"][K][key] for K in Ks] + [s["exact"][key]], ls=ls, marker="o", ms=4.5, lw=2.2, color=COL["social_sim"], label=name)
    ax.set_title("Both actions are judged by their extremes;\nthe gap between them does not shrink", fontsize=13.5, color=INK, loc="left")
    ax.set_ylabel("mean estimated value, $\\hat{Q}(a)$"); ax.legend(frameon=False, fontsize=12)
    ax = axes[1]
    ax.plot(x[:-1], [s["K"][K]["gap_mean"] for K in Ks], marker="o", ms=4.5, lw=2.2, color=INK, label="mean gap, withdraw − impress")
    ax.plot(x[:-1], [s["K"][K]["gap_sd"] for K in Ks], marker="o", ms=4.5, lw=2.2, ls="--", color=SLATE, label="SD of the gap across occasions")
    ax.axhline(s["exact"]["q_withdraw"] - s["exact"]["q_impress"], color=INK, ls=":", lw=1.2)
    ax.set_title("What grows under time pressure\nis the noise in the comparison", fontsize=13.5, color=INK, loc="left")
    ax.set_ylabel("value units"); ax.set_ylim(0, 3.6); ax.legend(frameon=False, fontsize=12, loc="lower left")
    ax = axes[2]
    for key, name, ls, col in (("withdraw_actual", "full model", "-", COL["social_sim"]), ("withdraw_bias_only", "bias only (noise removed)", "--", INK),
                               ("withdraw_noise_only", "noise only (bias removed)", ":", SLATE)):
        ax.plot(x[:-1], [s["K"][K][key] for K in Ks], ls=ls, marker="o", ms=4.5, lw=2.2, color=col, label=name)
    ax.plot(x[:-1], [res["social_prune"]["K"][K]["withdraw_actual"] for K in Ks], ls="--", marker="o", ms=4.5, lw=2.2, color=COL["social_prune"], label="pruner, full model")
    ax.axhline(s["exact"]["withdraw"], color=COL["social_sim"], ls=":", lw=1.2)
    ax.set_title("Avoidance falls because of the noise,\nnot because of the bias", fontsize=13.5, color=INK, loc="left")
    ax.set_ylabel("$\\pi$(withdraw)"); ax.set_ylim(0.5, 1.0); ax.legend(frameon=False, fontsize=11.5, loc="lower right")
    for i, ax in enumerate(axes):
        n_x = len(x) if i == 0 else len(x) - 1
        ax.set_xticks(x[:n_x]); ax.set_xticklabels(lab[:n_x]); ax.set_xlabel("simulations per action, $K$"); clean(ax)
    fig.tight_layout(); fig.savefig(HERE / "figS3_time_pressure.png", dpi=250, facecolor="white"); plt.close(fig)
    return res


# ------------------------------------------------------------------ S13: alternative algorithmic instances
def s13_alternatives():
    """Sampling a task model from uncertain content (main text) versus integrating over the uncertainty."""
    kap = [5, 10, 20, 40, 80, 160, 320]; res = {"kappa": kap}
    for integ in (False, True):
        for agent in ("healthy", "social_sim", "social_prune"):
            res[f"sd|{'integrate' if integ else 'sample'}|{agent}"] = [float(V.simulate(agent, c=c, K=None, integrate=integ)["withdraw_sd"]) for c in kap]
            res[f"mean|{'integrate' if integ else 'sample'}|{agent}"] = [float(V.simulate(agent, c=c, K=None, integrate=integ)["withdraw"]) for c in kap]
    json.dump(res, open(OUT / "S13_alternatives.json", "w"), indent=1)
    rows = []
    for mode in ("sample", "integrate"):
        for agent in ("healthy", "social_sim", "social_prune"):
            rows.append([f"{'sampling a task model' if mode == 'sample' else 'integrating over uncertainty'}: {NAME[agent]}"] + [f"{v:.3f}" for v in res[f"sd|{mode}|{agent}"]])
    tab_b = md_table(["instance and agent"] + [f"$\\kappa$ = {k}" for k in kap], rows)
    (OUT / "S13_alternatives.md").write_text(tab_b)
    print("\nS13 alternative\n" + tab_b)
    return res


if __name__ == "__main__":
    # the copy must reproduce the published model exactly with default arguments
    import world_model_sim as W
    for k in W.KEYS:
        a, b = W.simulate(k), V.simulate(k)
        assert abs(a["withdraw"] - b["withdraw"]) < 1e-12 and abs(a["exposed"] - b["exposed"]) < 1e-12
    print("wm_variants reproduces world_model_sim with default arguments")
    s11_convergence(); s12_time_pressure(); s13_alternatives()
    print("\nwrote tables to", OUT)
