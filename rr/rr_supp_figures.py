"""Supplementary Figures S1 to S5, redrawn from the saved results in the house style of round 6 (Paul, 25 Nov 2026):
Arial, all text black, short labels; what each panel shows is said in its caption.

Nothing is simulated here.  Each figure is drawn from numbers that the analysis scripts saved:
  S1  ../sensitivity_effects.npy, ../sensitivity_summary.json   (../sensitivity.py; the reference agent is labelled normative)
      out/S7_sensitivity_noise.json                             (rr_sensitivity_noise.py; the grey band of simulation noise)
  S2  out/S10_recovery_bayes_raw.json                           (rr_recovery_bayes.py)
  S3  out/S12_time_pressure.json                                (rr_analyses.py)
  S4  out/S13_alternatives.json                                 (rr_analyses.py)
  S5  out/S14_general_schema.json                               (rr_general_schema.py)
S1 is written to this folder as figS1_sensitivity.png; the file of the original submission in the parent folder is left as
it was.  The horizontal jitter of the points in S1 is random and differs from the original; the values do not.
Run:  python rr_supp_figures.py
"""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rr_style as S

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"
GREY, GRID, RED, BLUE, NORM, DARK = "#7A7A7A", "#E6E1D6", "#C9645A", "#2F5D9E", "#7C8B96", "#1C3040"


from scipy.stats import spearmanr
def J(name): return json.loads((OUT / name).read_text())


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=3); ax.set_axisbelow(True); ax.yaxis.grid(True, color=GRID, lw=0.8)


def save(fig, name):
    S.finish(fig, name=name); fig.tight_layout(); fig.savefig(HERE / f"{name}.png", dpi=250, facecolor="white"); plt.close(fig)
    print("wrote", name + ".png")


def figure_s1():
    S.rc(12)
    d = json.loads((HERE.parent / "sensitivity_summary.json").read_text()); M = np.load(HERE.parent / "sensitivity_effects.npy")
    frac = np.array(d["frac"]); rng = np.random.default_rng(0)
    assert np.allclose((M > 0).mean(1), frac), "saved effects do not reproduce the saved shares"
    short = ["achievement\nover-engages", "social agents\nwithdraw more", "simulator\nover-simulates", "pruner\nexcludes",
             "incentive:\nsimulator more", "time pressure:\nsimulator", "time pressure:\nsimulator more", "variable across\nencounters"]
    assert len(short) == len(d["names"])        # claims in the order of Table S9
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    for i in range(len(short)):
        y = M[i]; xj = i + rng.uniform(-0.22, 0.22, size=len(y))
        ax.scatter(xj, y, s=9, color=RED if frac[i] < 0.95 else DARK, alpha=0.45, lw=0)
        ax.text(i, 1.04, f"{frac[i]:.0%}", ha="center", va="bottom", fontsize=12)
    lo, hi = J("S7_sensitivity_noise.json")["null_band"]      # 20 Dec 2026: 95% of the differences between two runs of the same agent (rr_sensitivity_noise.py)
    ax.axhspan(lo, hi, color=GREY, alpha=0.28, lw=0, zorder=0)
    ax.axhline(0, color=GREY, lw=1); ax.set_ylim(-0.06, 1.13); ax.set_xlim(-0.6, len(short) - 0.4)
    ax.set_xticks(range(len(short))); ax.set_xticklabels(short, fontsize=11.5)
    ax.tick_params(axis="y", labelsize=11.5); ax.set_ylabel("signed effect", fontsize=12.5)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "figS1_sensitivity")


def figure_s2():
    S.rc(12)
    raw = J("S10_recovery_bayes_raw.json"); stats = J("S10_recovery_bayes.json")["stats"]
    names = {"tau": "threshold $\\tau$", "theta": "sharpness $\\theta$ (log)", "prior": "prior $p_i(c)$", "kappa": "confidence $\\kappa$ (log)", "r_rebuff": "$R$(rebuff)"}
    fig, axes = plt.subplots(1, 5, figsize=(17.5, 3.9))      # round 28: the prior of the schema is a fifth parameter
    for ax, k in zip(axes, names):
        t = np.array([x[k] for x in raw["true"]]); r = np.array([x[k] for x in raw["rec"]])
        if k in ("kappa", "theta"): t, r = np.log(t), np.log(r)      # round 21: sharpness is a precision, recovered on a log scale
        rho = spearmanr(t, r)[0]                                    # round 22: rank correlation, 200 participants
        assert abs(rho - stats[k][0]) < 1e-9, "saved raw values do not reproduce the saved correlation"
        jit = np.random.default_rng(0).uniform(-1, 1, len(r)) * 0.014 * (r.max() - r.min())   # recovered values lie on a grid
        ax.scatter(t, r + jit, s=13, color=DARK, alpha=0.4, lw=0); lo, hi = min(t.min(), r.min()), max(t.max(), r.max())
        ax.plot([lo, hi], [lo, hi], color=GREY, lw=1, ls=":")
        ax.set_title(f"{names[k]}:  $\\rho$ = {rho:.2f}", fontsize=13.5, loc="left"); ax.set_xlabel("true", fontsize=12.5); ax.set_ylabel("recovered", fontsize=12.5)
        ax.tick_params(labelsize=11.5); ax.spines[["top", "right"]].set_visible(False)
    save(fig, "figS2_recovery")


def figure_s3():
    S.rc(13)
    d = J("S12_time_pressure.json"); s = d["social_sim"]; Ks = ["1", "2", "4", "8", "16", "32", "64"]; x = np.arange(len(Ks) + 1); lab = Ks + ["exact"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    for key, name, ls in (("q_impress", "impress", "-"), ("q_withdraw", "withdraw", "--")):
        ax.plot(x, [s["K"][K][key] for K in Ks] + [s["exact"][key]], ls=ls, marker="o", ms=4.5, lw=2.2, color=RED, label=name)
    ax.set_title("Estimated value", fontsize=14.5, loc="left"); ax.set_ylabel("$\\hat{Q}(a)$"); ax.legend(frameon=False, fontsize=12.5)
    ax = axes[1]
    ax.plot(x[:-1], [s["K"][K]["gap_mean"] for K in Ks], marker="o", ms=4.5, lw=2.2, color=DARK, label="mean")
    ax.plot(x[:-1], [s["K"][K]["gap_sd"] for K in Ks], marker="o", ms=4.5, lw=2.2, ls="--", color=GREY, label="SD")
    ax.axhline(s["exact"]["q_withdraw"] - s["exact"]["q_impress"], color=DARK, ls=":", lw=1.2)
    ax.set_title("Difference between actions", fontsize=14.5, loc="left"); ax.set_ylabel("value units"); ax.set_ylim(0, 4.0)      # 20 Dec 2026: 3.6 cut off the mean at K = 2 (3.65)
    ax.legend(frameon=False, fontsize=12.5, loc="lower left")
    ax = axes[2]
    for key, name, ls, col in (("withdraw_actual", "full model", "-", RED), ("withdraw_bias_only", "bias only", "--", DARK), ("withdraw_noise_only", "noise only", ":", GREY)):
        ax.plot(x[:-1], [s["K"][K][key] for K in Ks], ls=ls, marker="o", ms=4.5, lw=2.2, color=col, label=name)
    ax.plot(x[:-1], [d["social_prune"]["K"][K]["withdraw_actual"] for K in Ks], ls="--", marker="o", ms=4.5, lw=2.2, color=BLUE, label="pruner")
    ax.axhline(s["exact"]["withdraw"], color=RED, ls=":", lw=1.2)
    ax.set_title("Avoidance", fontsize=14.5, loc="left"); ax.set_ylabel("$\\pi$(withdraw)"); ax.set_ylim(0.4, 1.0)
    ax.legend(frameon=False, fontsize=12.5, loc="lower right")
    for i, ax in enumerate(axes):
        n = len(x) if i == 0 else len(x) - 1
        ax.set_xticks(x[:n]); ax.set_xticklabels(lab[:n]); ax.set_xlabel("simulations, $K$"); clean(ax)
    save(fig, "figS3_time_pressure")


def figure_s4():
    S.rc(13)
    res = J("S13_alternatives.json"); kap = res["kappa"]
    fig, ax = plt.subplots(figsize=(6.6, 4.6)); xk = np.arange(len(kap))
    for agent, name, col in (("healthy", "normative", NORM), ("social_sim", "simulator", RED)):
        ax.plot(xk, res[f"sd|sample|{agent}"], lw=2.2, marker="o", ms=4.5, color=col, label=f"{name}: sampling")
        ax.plot(xk, res[f"sd|integrate|{agent}"], lw=2.2, ls=":", marker="o", ms=4.5, color=col, label=f"{name}: integrating")
    ax.set_xticks(xk); ax.set_xticklabels([str(int(k)) for k in kap]); ax.set_xlabel("confidence, $\\kappa_{i,c}$")
    ax.set_ylabel("SD of $\\pi$(withdraw)"); ax.legend(frameon=False, fontsize=11.5); clean(ax)
    save(fig, "figS4_alternative_instances")


def figure_s5():
    """One general schema in place of two narrower ones (S14): which schema claims each new situation."""
    S.rc(13)
    import schema_features as F
    d = J("S14_general_schema.json"); m = d["models"][F.MODELS[0]]; sits = d["new"]; y = np.arange(len(sits))[::-1]
    BOD, ILL, GEN, OTH = "#7A4E8C", "#3E7D4F", "#3D6E8E", "#C9CFD3"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True)
    for ax, key, parts, title in ((axes[0], "deck_narrow", (("bodily catastrophe", BOD), ("illness", ILL)), "Two narrower schemas"),
                                  (axes[1], "deck_general", (("physiological anxiety", GEN),), "One general schema")):
        left = np.zeros(len(sits))
        for c, col in parts:
            v = np.array([m[key][s][c] for s in sits]); ax.barh(y, v, left=left, color=col, height=0.66, label=c); left += v
        ax.barh(y, 1 - left, left=left, color=OTH, height=0.66, label="another schema, or none")
        ax.set_xlim(0, 1); ax.set_xlabel("posterior probability"); ax.set_title(title, fontsize=14.5, loc="left")
        ax.legend(frameon=False, fontsize=11.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, handlelength=1.2, columnspacing=1.2); clean(ax)
    axes[0].set_yticks(y); axes[0].set_yticklabels(list(sits))
    save(fig, "figS5_general_vs_specific")


if __name__ == "__main__":
    figure_s1(); figure_s2(); figure_s3(); figure_s4(); figure_s5()
