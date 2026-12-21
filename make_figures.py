"""Five figures for the Psychological Review restructuring.

  fig1_framework.png    the generative model (plate notation + equations)
  fig2_core_beliefs.png P and R inputs; task representation; policy
  fig3_generalization.png  situations x generalization width; gradient; subjective uncertainty
  fig4_simulation.png   what planning dwells on; value-estimate bias vs K; behavior vs K
  fig5_pruning.png      the pruning rule; incentive test; dissociation summary
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
# --- typography: Arial throughout, all font sizes scaled up
import matplotlib as _mpl
from matplotlib.text import Text as _Text
FONT_SCALE = 1.2
_mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 12 * FONT_SCALE,
                      "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.default": "it"})
_orig_set_fontsize = _Text.set_fontsize
def _scaled_set_fontsize(self, fontsize):
    if isinstance(fontsize, (int, float)): fontsize = fontsize * FONT_SCALE
    return _orig_set_fontsize(self, fontsize)
_Text.set_fontsize = _scaled_set_fontsize; _Text.set_size = _scaled_set_fontsize
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from world_model_sim import (AGENTS, KEYS, ACTIONS, OUTCOMES, EXPOSED, P_DEFAULT, P_SOCIAL, EPS, K_SIM,
                             baseline, gradient, incentive, precision, timing, S_GRID, BONUS, C_GRID, K_GRID,
                             blended, expected_punishment, simulate, prune_onset, bonus_crossover)

mpl.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.linewidth": 0.8,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
INK, SLATE, GRID = "#1C3040", "#6E7F8C", "#E6E1D6"
COL = {"healthy": "#7C8B96", "achievement": "#C77F16", "social_sim": "#C9645A", "social_prune": "#2F5D9E"}
LS  = {"healthy": "-", "achievement": "-", "social_sim": "-", "social_prune": "--"}
LAB = {k: AGENTS[k]["label"] for k in KEYS}
OUTCOL = {"laughter": "#E3C77A", "nod": "#B9C2C9", "rebuff": "#8E3B3B"}
PRIOR_FILL, LATENT_FILL, DET_FILL, OBS_FILL = "#F3E4C6", "#FFFFFF", "#E4ECEF", "#C9CFD3"
ACTION_LAB = ["impress", "banter", "small talk", "withdraw"]
SHORT = {"healthy": "healthy", "achievement": "achievement", "social_sim": "social\nsimulator", "social_prune": "social\npruner"}

# --- in-panel annotation switch: data figures are drawn without small text inside subplots
from matplotlib.axes import Axes as _Axes
_orig_text, _orig_annotate = _Axes.text, _Axes.annotate
def _is_number(t):
    try: float(str(t).replace("−", "-")); return True
    except ValueError: return False
def _text(self, x, y, s, *a, **k):
    if NO_ANNOT and "transform" not in k and not _is_number(s): return None
    return _orig_text(self, x, y, s, *a, **k)
def _annotate(self, *a, **k):
    if NO_ANNOT: return None
    return _orig_annotate(self, *a, **k)
_Axes.text, _Axes.annotate = _text, _annotate
NO_ANNOT = False

def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3); ax.set_axisbelow(True); ax.yaxis.grid(True, color=GRID, lw=0.8)

def panel_label(fig, x, y, s): fig.text(x, y, s, fontsize=23.5, weight="bold", color=INK)

def agent_legend(fig, y, keys=KEYS, ncol=4, fs=13):
    h = [Line2D([], [], color=COL[k], ls=LS[k], lw=3, label=LAB[k]) for k in keys]
    fig.legend(handles=h, ncol=ncol, fontsize=fs, frameon=False, loc="center", bbox_to_anchor=(0.5, y), columnspacing=3.0, handlelength=2.2, handletextpad=0.9)

# =============================================================== Figure 1: framework
def node(ax, x, y, label, kind="latent", r=0.46, fs=15):
    fill = {"prior": PRIOR_FILL, "latent": LATENT_FILL, "det": DET_FILL, "obs": OBS_FILL}[kind]
    if kind == "det":
        ax.add_patch(FancyBboxPatch((x - r*1.15, y - r*0.72), 2.3*r, 1.44*r,
                     boxstyle="round,pad=0.02,rounding_size=0.14", fc=fill, ec=INK, lw=1.2, zorder=3))
    else:
        ax.add_patch(Circle((x, y), r, fc=fill, ec=INK, lw=1.2, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=fs, color=INK, zorder=5)

def edge(ax, p1, p2, r1=0.46, r2=0.46, num=None, off=(0, 0), frac=0.5):
    d = np.array(p2, float) - np.array(p1, float); u = d / np.hypot(*d)
    a = np.array(p1) + u*r1; b = np.array(p2) - u*(r2 + 0.05)
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.2, color=INK, zorder=2))
    if num is not None:
        mid = a + (b - a) * frac + np.array(off)
        ax.add_patch(Circle(mid, 0.25, fc="white", ec=INK, lw=0.8, zorder=6))
        ax.text(*mid, str(num), ha="center", va="center", fontsize=11, color=INK, zorder=7)

def plate(ax, x, y, w, h, label):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.18",
                 fc="none", ec=INK, lw=1.3, ls=(0, (5, 3)), zorder=1))
    ax.text(x + w - 0.2, y + h - 0.14, label, ha="right", va="top", fontsize=13, style="italic", color=INK)

def draw_dag(ax):
    ax.set_xlim(-0.3, 17.6); ax.set_ylim(-1.9, 10.4); ax.set_aspect("equal"); ax.axis("off")
    plate(ax, 0.2, 7.0, 10.2, 3.2, "world model  $\\Phi_{i,c}$")
    W = {"phi": (1.35, 8.35), "ell": (2.85, 8.35), "Pc": (5.0, 8.35), "cT": (6.5, 8.35), "Rc": (8.15, 8.35), "tau": (9.5, 8.35)}
    for k, lab in [("phi", "$\\phi_{i,c}$"), ("ell", "$\\ell_{i,c}$"), ("Pc", "$\\bar P_{i,c}$"), ("cT", "$\\kappa_{i,c}$"),
                   ("Rc", "$R_{i,c}$"), ("tau", "$\\tau_{i,c}$")]:
        node(ax, *W[k], lab, "prior")
    for x, lab in [(2.1, "$\\omega_{i,c}$"), (5.75, "$P_{i,c}$"), (8.15, "$R_{i,c}$"), (9.5, "$\\pi_{i,c}$")]:
        ax.text(x, 9.45, lab, ha="center", va="center", fontsize=15, color=SLATE)
    ax.plot([0.65, 3.55], [9.05, 9.05], color=SLATE, lw=0.8); ax.plot([4.3, 7.2], [9.05, 9.05], color=SLATE, lw=0.8)
    plate(ax, 0.2, 0.9, 10.2, 5.7, "situation  $k$")
    S = {"x": (1.35, 5.3), "s": (1.35, 3.2), "P": (5.0, 3.9), "R": (8.15, 3.9), "m": (8.15, 1.95), "M": (5.0, 1.95)}
    node(ax, *S["x"], "$x_k$", "obs"); node(ax, *S["s"], "$s_k$", "det")
    node(ax, *S["P"], "$P_a$", "latent"); node(ax, *S["R"], "$R_k$", "latent")
    node(ax, *S["m"], "$m_a$", "det"); node(ax, *S["M"], "$M_k$", "latent", r=0.5)
    B = (5.0, -0.7); node(ax, *B, "$b_k$", "obs", r=0.5)
    edge(ax, S["x"], S["s"], r2=0.36, num=1, off=(-0.45, 0))
    edge(ax, W["phi"], S["s"], r2=0.36); edge(ax, W["ell"], S["s"], r2=0.36)
    edge(ax, S["s"], S["P"], r1=0.55, num=2, off=(0, 0.32), frac=0.55)
    edge(ax, S["s"], S["R"], r1=0.55, r2=0.46, num=2, off=(0, -0.32), frac=0.72)
    edge(ax, W["Pc"], S["P"]); edge(ax, W["cT"], S["P"], num=3, off=(0.38, 0), frac=0.6)
    edge(ax, W["Rc"], S["R"], r2=0.46); edge(ax, W["cT"], S["R"], r2=0.46, num=3, off=(0.3, 0.25), frac=0.35)
    edge(ax, W["tau"], S["m"], r2=0.36, num=4, off=(0.4, 0), frac=0.75)
    edge(ax, S["P"], S["m"], r2=0.58); edge(ax, S["R"], S["m"], r1=0.46, r2=0.36)
    edge(ax, S["P"], S["M"], r2=0.5); edge(ax, S["R"], S["M"], r1=0.46, r2=0.5); edge(ax, S["m"], S["M"], r1=0.58, r2=0.5)
    edge(ax, S["M"], B, r1=0.5, r2=0.5, num=6, off=(0.45, 0))
    ax.add_patch(Circle((5.95, 1.95), 0.25, fc="white", ec=INK, lw=0.8, zorder=6))
    ax.text(5.95, 1.95, "5", ha="center", va="center", fontsize=11, color=INK, zorder=7)
    eqs = [
        ("1", "$s_k = \\exp(-\\lambda_{i,c}\\, d_k),\\;\\; d_k = d(x_k,\\phi_{i,c}),\\;\\; \\lambda_{i,c} = 1/\\ell_{i,c}$", "applicability: $d_k$ = distance to the belief category; $\\lambda_{i,c}$ = steepness"),
        ("2", "$\\bar P_a(s_k) = s_k\\bar P_{i,c,a} + (1-s_k)\\bar P^{\\,0}_a$", "$\\bar R_k$ likewise: category beliefs integrated with a default"),
        ("3", "$P_a \\sim \\mathrm{Dirichlet}(\\kappa_{i,c}\\,\\bar P_a(s_k)),\\;\\; R_k(o) \\sim \\mathcal{N}(\\bar R_k(o),\\, \\sigma^2/\\kappa_{i,c})$", "subjective uncertainty about both belief components (confidence $\\kappa_{i,c}$)"),
        ("4", "$m_a = \\mathbf{1}[\\,-\\sum_o P_a(o)\\min(R_k(o),0) \\leq \\tau_{i,c}\\,]$", "pruning: intolerable actions are not represented"),
        ("5", "$o_{1..K} \\sim q(o\\mid a) \\propto P_a(o)\\,(|R_k(o)| + \\epsilon),\\;\\; \\hat Q(a) = \\sum_j w_j R_k(o_j)/\\sum_j w_j$", "$K$ utility-weighted simulations; importance-weighted estimate"),
        ("6", "$\\pi(a) \\propto m_a \\exp(\\beta\\,\\hat Q(a))$", "softmax over represented actions; $\\hat Q \\to Q$ as $K \\to \\infty$"),
    ]
    x0, y0 = 10.9, 9.7
    for i, (n, e, gloss) in enumerate(eqs):
        y = y0 - i * 1.85
        ax.add_patch(Circle((x0 + 0.25, y), 0.25, fc="white", ec=INK, lw=0.8, zorder=6))
        ax.text(x0 + 0.25, y, n, ha="center", va="center", fontsize=11, color=INK, zorder=7)
        ax.text(x0 + 0.72, y, e, ha="left", va="center", fontsize=13, color=INK)
        ax.text(x0 + 0.72, y - 0.62, gloss, ha="left", va="center", fontsize=11, color=SLATE, style="italic")
    for j, (kind, t) in enumerate([("prior", "world-model parameter"), ("latent", "latent"),
                                   ("det", "deterministic"), ("obs", "observed")]):
        xk = 11.1 + (j % 2) * 4.2; ky = -1.15 - (j // 2) * 0.55
        node(ax, xk, ky, "", kind, r=0.17)
        ax.text(xk + 0.3, ky, t, ha="left", va="center", fontsize=10, color=SLATE)


# =============================================================== Figure 2: core beliefs
def heat(ax, P, title, ylabels=True):
    M = np.array([P[a] for a in ACTIONS])
    ax.imshow(M, cmap="Greys", vmin=0, vmax=1, aspect="auto")
    for i in range(4):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=11.5, color="white" if M[i, j] > 0.55 else INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(OUTCOMES, fontsize=11.5)
    ax.set_yticks(range(4)); ax.set_yticklabels(ACTION_LAB if ylabels else [], fontsize=11.5)
    ax.set_title(title, fontsize=13.5, color=INK, loc="left", pad=5); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)

def draw_R(ax):
    x = np.arange(3); w = 0.26
    for i, k in enumerate(["healthy", "achievement", "social_sim"]):
        ax.bar(x + (i - 1) * w, [AGENTS[k]["R"][o] for o in OUTCOMES], w, color=COL[k], ec=INK, lw=0.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(OUTCOMES); ax.set_ylabel("$R_{i,c}(s')$"); ax.set_ylim(-6.6, 3.8)
    ax.set_title("Intrinsic reward function $R_{i,c}$", fontsize=13.5, color=INK, loc="left")
    ax.text(0 + w, -4.75, "\"they're laughing\nat me\"", ha="center", va="top", fontsize=11, color=COL["social_sim"])
    ax.text(1, -3.35, "\"unremarkable\n= failure\"", ha="center", va="top", fontsize=11, color=COL["achievement"])
    ax.text(2 + w, -4.6, "catastrophe", ha="center", va="center", fontsize=11, color="white", rotation=90)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=3)

def bars(ax, getter, ylabel, title, hatch_below=None):
    ax.set_title(title, fontsize=14.5, color=INK, loc="left")
    x = np.arange(4); w = 0.2
    for i, k in enumerate(KEYS):
        y = [getter(k, a) for a in ACTIONS]
        h = ["///" if (hatch_below is not None and v < hatch_below) else "" for v in y]
        ax.bar(x + (i - 1.5) * w, y, w, color=COL[k], ec=INK, lw=0.5, hatch=h)
    ax.set_xticks(x); ax.set_xticklabels(ACTION_LAB); ax.set_ylabel(ylabel); ax.set_ylim(0, 1.05); _clean(ax)

def figure2():
    global NO_ANNOT; NO_ANNOT = True
    fig = plt.figure(figsize=(15.5, 10.6))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.05], hspace=0.45, wspace=0.55, left=0.085, right=0.98, top=0.88, bottom=0.08)
    heat(fig.add_subplot(gs[0, 0:2]), P_DEFAULT, "Causal knowledge $P_{i,c,a}(s')$:\nhealthy & achievement")
    heat(fig.add_subplot(gs[0, 2:4]), P_SOCIAL, "Causal knowledge $P_{i,c,a}(s')$:\nsocially undesirable", ylabels=False)
    draw_R(fig.add_subplot(gs[0, 4:6]))
    ax = fig.add_subplot(gs[1, 0:3])
    bars(ax, lambda k, a: baseline[k]["include"][a], "$p(a \\in M_k)$", "Task representation", hatch_below=0.5)
    for xi in (0.3, 1.3): ax.text(xi, 0.1, "pruned", ha="center", va="bottom", fontsize=11, color=COL["social_prune"], rotation=90)
    ax = fig.add_subplot(gs[1, 3:6])
    bars(ax, lambda k, a: baseline[k]["policy"][a], "$\\pi(a)$", f"Policy ($K$ = {K_SIM} simulations)")
    ax.annotate("same behavior,\ndifferent task model", xy=(3.15, 0.8), xytext=(1.9, 0.92), fontsize=11, color=INK,
                ha="center", va="center", arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8, shrinkB=4))
    ax.annotate("same transitions as healthy,\ndifferent reward function", xy=(1.1, 0.53), xytext=(0.55, 0.78),
                fontsize=11, color=COL["achievement"], ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=COL["achievement"], lw=0.8))
    panel_label(fig, 0.012, 0.93, "A"); panel_label(fig, 0.012, 0.47, "B")
    agent_legend(fig, 0.955)
    fig.savefig("fig2_core_beliefs.png", dpi=300, facecolor="white"); fig.savefig("fig2_core_beliefs.pdf", facecolor="white")
    NO_ANNOT = False
    plt.close(fig)

# =============================================================== Figure 3: generalization
SITUATIONS = [("office\nparty", 0.0), ("team\ndinner", 0.5), ("neighborhood\nBBQ", 1.0),
              ("seminar\nQ&A", 1.5), ("family\nlunch", 2.0), ("coffee with\nold friends", 3.0)]
ELLS = {"narrow": 0.6, "wide": 2.5}

def figure3():
    global NO_ANNOT; NO_ANNOT = True
    fig = plt.figure(figsize=(20, 6.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1, 1], wspace=0.3, left=0.05, right=0.985, top=0.78, bottom=0.22)
    # A: how many situations do the beliefs reach?
    ax = fig.add_subplot(gs[0])
    ax.set_title("How many situations the beliefs reach", fontsize=14.5, color=INK, loc="left")
    x = np.arange(len(SITUATIONS)); w = 0.36
    styles = {"narrow": dict(color="white", ec=COL["social_sim"], lw=1.8, hatch=""), "wide": dict(color=COL["social_sim"], ec=INK, lw=0.5)}
    for j, (name, ell) in enumerate(ELLS.items()):
        s_vals = [np.exp(-d / ell) for _, d in SITUATIONS]
        y = [simulate("social_sim", s=s, n=1000)["withdraw"] for s in s_vals]
        ax.bar(x + (j - 0.5) * w, y, w, label=f"{name} ($\\ell$ = {ell})", **styles[name])
        for xi, s, yi in zip(x + (j - 0.5) * w, s_vals, y):
            ax.text(xi, yi + 0.015, f"$\\mathit{{sim}}$={s:.2f}", ha="center", va="bottom", fontsize=10, color=SLATE, rotation=90)
    ax.axhline(baseline["healthy"]["withdraw"], color=COL["healthy"], ls=":", lw=1.6, label="healthy agent")
    ax.set_xticks(x); ax.set_xticklabels([n for n, _ in SITUATIONS], fontsize=9.5); ax.set_xlim(-0.6, 5.6)
    ax.set_xlabel("situations, increasingly distant from the feared category")
    ax.set_ylabel("$\\pi(\\mathrm{withdraw})$, socially undesirable simulator"); ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, fontsize=11.5, loc="upper right", title="generalization width", title_fontsize=11.5, labelspacing=1.0, handlelength=2.2); _clean(ax)
    # B: gradient
    ax = fig.add_subplot(gs[1]); s_star = prune_onset()
    ax.set_title("Generalization gradient", fontsize=14.5, color=INK, loc="left")
    ax.axvspan(s_star, 1.0, color=COL["social_prune"], alpha=0.06, lw=0); ax.axvline(s_star, color=COL["social_prune"], ls=":", lw=1.2)
    for k in KEYS: ax.plot(S_GRID, [g["withdraw"] for g in gradient[k]], ls=LS[k], color=COL[k], lw=2.2)
    ax.plot(S_GRID, [g["impress_represented"] for g in gradient["social_prune"]], color=COL["social_prune"], lw=1.0, alpha=0.7)
    ax.text(0.03, 0.925, "$p(\\mathrm{impress}\\in M_k)$, pruner", fontsize=11, color=COL["social_prune"])
    ax.text(s_star - 0.2, 0.8, f"impress leaves the\npruner's task model\n($\\mathit{{sim}}^*$ = {s_star:.2f})", fontsize=11, color=COL["social_prune"], ha="right", va="center")
    ax.text(0.03, 0.15, "all agents alike\nat $\\mathit{sim}$ = 0", fontsize=11, color=SLATE)
    ax.set_xlabel("similarity of this situation to the feared category, $\\mathit{sim}$"); ax.set_ylabel("$\\pi(\\mathrm{withdraw})$")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); _clean(ax)
    # C: precision
    ax = fig.add_subplot(gs[2])
    ax.set_title("Subjective uncertainty\n(exact planning)", fontsize=14.5, color=INK, loc="left")
    for k in KEYS: ax.plot(C_GRID, [r["withdraw_sd"] for r in precision[k]], ls=LS[k], color=COL[k], lw=2.2, marker="o", ms=4.5)
    ax.set_xscale("log"); ax.set_xticks(C_GRID); ax.set_xticklabels([str(int(c)) for c in C_GRID]); ax.minorticks_off()
    ax.set_xlabel("confidence in the beliefs, $\\kappa_{i,c}$\n(higher $\\kappa_{i,c}$ = lower subjective uncertainty)"); ax.set_ylabel("SD of $\\pi(\\mathrm{withdraw})$ across encounters")
    ax.text(5.3, 0.36, "uncertain beliefs:\nbehavior varies party to party", fontsize=11, color=SLATE)
    ax.text(300, 0.10, "confident beliefs:\nconsistent behavior", fontsize=11, color=SLATE, ha="right", va="center")
    ax.set_ylim(0, 0.39); _clean(ax)
    panel_label(fig, 0.012, 0.9, "A"); panel_label(fig, 0.345, 0.9, "B"); panel_label(fig, 0.675, 0.9, "C")
    agent_legend(fig, 0.985)
    fig.savefig("fig3_generalization.png", dpi=300, facecolor="white"); fig.savefig("fig3_generalization.pdf", facecolor="white")
    NO_ANNOT = False
    plt.close(fig)

# =============================================================== Figure 4: internal simulation
def sim_shares(agent):
    """Beliefs-level believed vs simulated outcome shares per action (s = 1)."""
    Pbar, R = blended(agent, 1.0); tau = AGENTS[agent]["tau"]
    out = {}
    for a in ACTIONS:
        p = Pbar[a]; q = p * (np.abs(R) + EPS); q /= q.sum()
        out[a] = (p, q, expected_punishment(p, R) <= tau)
    return out

def figure4():
    fig = plt.figure(figsize=(16.5, 10.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1], hspace=0.55, wspace=0.3, left=0.06, right=0.98, top=0.88, bottom=0.12)
    for j, k in enumerate(KEYS):
        ax = fig.add_subplot(gs[0, j]); sh = sim_shares(k)
        x = np.arange(4); w = 0.36
        for i, a in enumerate(ACTIONS):
            p, q, rep = sh[a]
            for off, vec, alpha in [(-w/2, p, 0.45), (w/2, q, 1.0)]:
                if not rep and off > 0:
                    ax.text(i + w/2, 0.5, "not\nsimulated", ha="center", va="center", fontsize=10, color=COL["social_prune"], rotation=90); continue
                bottom = 0
                for o, v in zip(OUTCOMES, vec):
                    ax.bar(i + off, v, w, bottom=bottom, color=OUTCOL[o], ec=INK, lw=0.4, alpha=alpha); bottom += v
        ax.set_title(LAB[k].replace(" — ", "\n"), fontsize=13, color=COL[k], loc="left")
        ax.set_xticks(x); ax.set_xticklabels(ACTION_LAB, fontsize=11, rotation=20)
        ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.5, 1])
        if j == 0: ax.set_ylabel("share of outcomes\n(left: believed, right: simulated)")
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=3)
    h = [Rectangle((0, 0), 1, 1, fc=OUTCOL[o], ec=INK, lw=0.4, label=o) for o in OUTCOMES]
    fig.legend(handles=h, ncol=3, fontsize=12.5, frameon=False, loc="center", bbox_to_anchor=(0.5, 0.945), title="outcome", title_fontsize=11.5, columnspacing=3.0, handlelength=2.2)
    # B: value estimate bias vs K
    ax = fig.add_subplot(gs[1, 0:2]); x = np.arange(len(K_GRID))
    ax.set_title("Value of impressing as estimated with $K$ simulations", fontsize=14.5, color=INK, loc="left")
    for k, lab in [("social_sim", "social beliefs"), ("healthy", "default beliefs")]:
        ax.plot(x, [r["q_impress_hat"] for r in timing[k]], color=COL[k], lw=2.2, marker="o", ms=4.5, label=lab)
        ax.axhline(timing[k][-1]["q_impress_exact"], color=COL[k], ls=":", lw=1.1)
    ax.text(6.9, timing["healthy"][-1]["q_impress_exact"] - 0.12, "expectation", ha="right", va="top", fontsize=11, color=COL["healthy"])
    ax.text(6.9, timing["social_sim"][-1]["q_impress_exact"] + 0.12, "expectation", ha="right", va="bottom", fontsize=11, color=COL["social_sim"])
    ax.annotate("judged by its catastrophe", xy=(0.1, timing["social_sim"][0]["q_impress_hat"]), xytext=(1.9, -4.75),
                fontsize=11, color=COL["social_sim"], va="center", arrowprops=dict(arrowstyle="->", color=COL["social_sim"], lw=0.8))
    ax.annotate("judged by its triumph", xy=(0.1, timing["healthy"][0]["q_impress_hat"]), xytext=(2.2, 1.95),
                fontsize=11, color=COL["healthy"], va="center", arrowprops=dict(arrowstyle="->", color=COL["healthy"], lw=0.8))
    ax.axhline(0, color=INK, lw=0.6); ax.set_ylim(-5.3, 2.4)
    ax.set_xticks(x); ax.set_xticklabels([str(K) if K else "exact" for K in K_GRID]); ax.set_xlabel("simulations per action, $K$")
    ax.set_ylabel("$\\hat Q(\\mathrm{impress})$"); ax.legend(frameon=False, fontsize=11.5, loc="center right", labelspacing=1.0, handlelength=2.2); _clean(ax)
    # C: behavior vs K
    ax = fig.add_subplot(gs[1, 2:4])
    ax.set_title("Time to simulate and behavior", fontsize=14.5, color=INK, loc="left")
    for k in KEYS: ax.plot(x, [r["withdraw"] for r in timing[k]], ls=LS[k], color=COL[k], lw=2.2, marker="o", ms=4.5)
    ax.axvline(K_GRID.index(K_SIM), color=GRID, lw=6, zorder=0); ax.text(K_GRID.index(K_SIM), 0.03, "default", ha="center", fontsize=10.5, color=SLATE)
    ax.annotate("avoidance needs\ndeliberation", xy=(0.15, timing["social_sim"][0]["withdraw"]), xytext=(1.7, 0.4), fontsize=11,
                color=COL["social_sim"], ha="center", va="center", arrowprops=dict(arrowstyle="->", color=COL["social_sim"], lw=0.9))
    ax.text(6.9, 0.93, "pruner: robust to time pressure", ha="right", va="bottom", fontsize=11, color=COL["social_prune"])
    ax.set_xticks(x); ax.set_xticklabels([str(K) if K else "exact" for K in K_GRID]); ax.set_xlabel("simulations per action, $K$")
    ax.set_ylabel("$P(\\mathrm{withdraw})$"); ax.set_ylim(0, 1.02); _clean(ax)
    panel_label(fig, 0.012, 0.9, "A"); panel_label(fig, 0.012, 0.5, "B"); panel_label(fig, 0.5, 0.5, "C")
    agent_legend(fig, 0.03)
    fig.savefig("fig4_simulation.png", dpi=300, facecolor="white"); fig.savefig("fig4_simulation.pdf", facecolor="white")
    plt.close(fig)

# =============================================================== Figure 5: pruning
def figure5():
    fig = plt.figure(figsize=(19, 7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.9], wspace=0.35, left=0.05, right=0.985, top=0.83, bottom=0.17)
    # A: the pruning rule
    ax = fig.add_subplot(gs[0])
    ax.set_title("The pruning rule", fontsize=14.5, color=INK, loc="left")
    x = np.arange(4); w = 0.26
    for i, k in enumerate(["healthy", "achievement", "social_sim"]):
        Pbar, R = blended(k, 1.0)
        ax.bar(x + (i - 1) * w, [expected_punishment(Pbar[a], R) for a in ACTIONS], w, color=COL[k], ec=INK, lw=0.5)
    ax.axhspan(2.0, 4.6, color=COL["social_prune"], alpha=0.06, lw=0)
    ax.axhline(2.0, color=COL["social_prune"], ls="--", lw=1.4); ax.axhline(4.0, color=SLATE, ls=":", lw=1.3)
    ax.text(3.68, 2.0, "$\\tau$ = 2\n(pruner)", ha="left", va="center", fontsize=11, color=COL["social_prune"], clip_on=False)
    ax.text(3.68, 4.0, "$\\tau$ = 4\n(others)", ha="left", va="center", fontsize=11, color=SLATE, clip_on=False)
    ax.text(-0.5, 4.5, "pruned by the pruner", ha="left", va="top", fontsize=11, style="italic", color=COL["social_prune"])
    ax.set_xticks(x); ax.set_xticklabels(ACTION_LAB); ax.set_ylabel("expected punishment  $-\\sum_o P(o\\mid a)\\min(R(o),0)$")
    ax.set_ylim(0, 4.6); ax.set_xlim(-0.6, 3.6); _clean(ax)
    # B: incentive test
    ax = fig.add_subplot(gs[1]); bc = bonus_crossover()
    ax.set_title("Incentive test: a prize for impressing", fontsize=14.5, color=INK, loc="left")
    ax.axvline(bc, color=SLATE, ls=":", lw=1.2)
    for k in KEYS: ax.plot(BONUS, [r["exposed"] for r in incentive[k]], ls=LS[k], color=COL[k], lw=2.2)
    ax.text(bc + 0.12, 0.45, "impressing becomes the\nbest option under the\nsocial agents' own beliefs", fontsize=11, color=SLATE, va="center")
    ax.annotate("value forgone: pruned,\nso value-insensitive", xy=(5.4, incentive["social_prune"][-3]["exposed"]), xytext=(4.2, 0.27),
                fontsize=11, color=COL["social_prune"], ha="center", va="center", arrowprops=dict(arrowstyle="->", color=COL["social_prune"], lw=0.9))
    ax.set_xlabel("bonus added to impress / banter"); ax.set_ylabel("$P(\\mathrm{choose\\ impress\\ or\\ banter})$")
    ax.set_xlim(0, 6); ax.set_ylim(0, 1.02); _clean(ax)
    # C: dissociation summary
    ax = fig.add_subplot(gs[2]); ax.axis("off")
    ax.set_title("Distinguishing the two routes to avoidance", fontsize=14.5, color=INK, loc="left")
    b, tm, inc, gr = baseline, timing, incentive, gradient
    rows = [
        ("manipulation", "simulator (deliberates)", "pruner (excludes)"),
        ("baseline behavior", f"withdraws {b['social_sim']['withdraw']:.0%}", f"withdraws {b['social_prune']['withdraw']:.0%}"),
        ("simulation content", f"{b['social_sim']['rebuff_simulated']:.0%} of impress\nsimulations on rebuff\n(believed {b['social_sim']['rebuff_believed']:.0%})", "impress never\nsimulated"),
        ("incentive for\nimpressing", f"engagement {inc['social_sim'][0]['exposed']:.0%} → {inc['social_sim'][-1]['exposed']:.0%}", f"flat, {inc['social_prune'][-1]['exposed']:.0%}:\nvalue-insensitive"),
        ("time pressure (K = 1)", f"avoidance erodes\n{tm['social_sim'][-1]['withdraw']:.0%} → {tm['social_sim'][0]['withdraw']:.0%},\ninconsistent", f"unchanged\n{tm['social_prune'][-1]['withdraw']:.0%} → {tm['social_prune'][0]['withdraw']:.0%}"),
        ("similarity to\nfeared category", "smooth gradient", f"same until s* = {prune_onset():.2f},\nthen impress excluded"),
        ("beliefs held\nuncertainly", "more variable\nacross parties", "more variable; impress\nsometimes represented"),
    ]
    ys = np.linspace(0.95, 0.05, len(rows)); xs = [0.0, 0.29, 0.66]
    for r, (y, row) in enumerate(zip(ys, rows)):
        if r == 0:
            ax.add_patch(Rectangle((-0.02, y - 0.055), 1.04, 0.11, fc="#EEF1F3", ec="none", transform=ax.transAxes))
        for xcol, txt, col in zip(xs, row, [INK, COL["social_sim"], COL["social_prune"]]):
            ax.text(xcol, y, txt, transform=ax.transAxes, fontsize=11, va="center", ha="left",
                    color=(col if r > 0 else INK), weight=("bold" if r == 0 else "normal"))
        if r > 0: ax.plot([-0.02, 1.02], [y + 0.068, y + 0.068], color=GRID, lw=0.8, transform=ax.transAxes)
    panel_label(fig, 0.012, 0.9, "A"); panel_label(fig, 0.29, 0.9, "B"); panel_label(fig, 0.555, 0.9, "C")
    agent_legend(fig, 0.955)
    fig.savefig("fig5_pruning.png", dpi=300, facecolor="white"); fig.savefig("fig5_pruning.pdf", facecolor="white")
    plt.close(fig)



# =============================================================== Figure 1 (v2): nested organisation, minimal arrows
def _box(ax, x, y, w, h, label, fc="none", ec=INK, lw=1.3, ls=(0, (5, 3)), fs=13.5, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.18", fc=fc, ec=ec, lw=lw, ls=ls, zorder=1))
    ax.text(x + 0.18, y + h - 0.12, label, ha="left", va="top", fontsize=fs, color=ec, weight="bold")
    if sub: ax.text(x + 0.18, y + h - 0.72, sub, ha="left", va="top", fontsize=11, color=SLATE)

def _num(ax, x, y, n):
    ax.add_patch(Circle((x, y), 0.25, fc="white", ec=INK, lw=0.8, zorder=6)); ax.text(x, y, str(n), ha="center", va="center", fontsize=11, color=INK, zorder=7)

def _arrow(ax, p1, p2, r1=0.46, r2=0.46, num=None, off=(0.45, 0), frac=0.5):
    d = np.array(p2, float) - np.array(p1, float); u = d / np.hypot(*d)
    a = np.array(p1) + u * r1; b = np.array(p2) - u * (r2 + 0.05)
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.3, color=INK, zorder=4))
    if num is not None: _num(ax, *(a + (b - a) * frac + np.array(off)), num)

def draw_dag_v2(ax):
    ax.set_xlim(-0.2, 22.0); ax.set_ylim(-1.6, 13.4); ax.set_aspect("equal"); ax.axis("off")
    # world model (person i, domain c) and its nested processes; labels left, causal spine right
    _box(ax, 0.3, 0.5, 10.0, 11.1, "world model  $\\Phi_{i,c}$   (person $i$, belief domain $c$)", lw=1.5)
    _box(ax, 0.7, 2.4, 9.2, 8.6, "$\\omega_{i,c}$  generalization", sub="belief category $\\phi_{i,c}$;  steepness $\\lambda_{i,c}$", ec=SLATE)
    _box(ax, 1.6, 2.7, 8.0, 6.5, "world-model shaped task beliefs", sub=None, ec=INK, fc="#FBF7EE", ls="-", lw=1.0)
    _box(ax, 1.9, 4.9, 3.4, 3.3, "$P_{i,c}$  causal\nknowledge", sub=None, ec=INK, fc="#F3E4C6", ls="-", lw=1.0)
    _box(ax, 5.6, 3.0, 3.7, 5.2, "$R_{i,c}$  intrinsic\nreward function", sub=None, ec=INK, fc="#F3E4C6", ls="-", lw=1.0)
    ax.add_patch(FancyBboxPatch((5.9, 3.3), 3.1, 2.3, boxstyle="round,pad=0.01,rounding_size=0.18", fc="#F7EEEE", ec=COL["social_prune"], lw=1.0, zorder=1))
    ax.text(6.08, 4.3, "$\\pi_{i,c}$  available", ha="left", va="center", fontsize=12.5, color=COL["social_prune"], weight="bold")
    ax.text(6.08, 3.88, "actions", ha="left", va="center", fontsize=12.5, color=COL["social_prune"], weight="bold")
    ax.text(6.08, 3.48, "threshold $\\tau_{i,c}$", ha="left", va="center", fontsize=11, color=SLATE)
    _box(ax, 0.7, 0.8, 9.2, 1.3, "$\\omega_{i,c}$  planning", sub="$K$ utility-weighted simulations; softmax $\\beta$", ec=SLATE)
    # the situation's causal spine (right edge)
    xs = 8.5
    X, S, P, R, M, Q, B = (xs, 12.4), (xs, 10.0), (3.6, 6.3), (xs, 6.6), (xs, 4.5), (xs, 1.45), (xs, -0.7)
    node(ax, *X, "$x_k$", "obs"); node(ax, *S, "$\\mathit{sim}_k$", "det"); node(ax, *P, "$P_{k,a}$", "latent"); node(ax, *R, "$R_k$", "latent")
    node(ax, *M, "$M_k$", "latent", r=0.5); node(ax, *Q, "$\\hat Q(a)$", "det", r=0.5); node(ax, *B, "$b_k$", "obs", r=0.5)
    ax.text(X[0] - 0.75, X[1], "situation $k$", ha="right", va="center", fontsize=11.5, color=SLATE)
    ax.text(B[0] - 0.8, B[1], "behavior", ha="right", va="center", fontsize=11.5, color=SLATE)
    _arrow(ax, X, S, r2=0.36, num=1, off=(0.5, 0))
    ax.add_patch(FancyArrowPatch((xs, S[1] - 0.4), (xs, 9.25), arrowstyle="-|>", mutation_scale=12, lw=1.3, color=INK, zorder=4)); _num(ax, xs + 0.5, 9.6, 2)
    _num(ax, 9.05, 8.85, 3)
    _arrow(ax, P, M, r2=0.5, num=4, off=(-0.1, 0.55), frac=0.42); _arrow(ax, R, M, r2=0.5)
    _arrow(ax, M, Q, r1=0.5, r2=0.5, num=5, off=(0.5, 0), frac=0.62); _arrow(ax, Q, B, r1=0.5, r2=0.5, num=6, off=(0.5, 0))
    eqs = [
        ("1", "$\\mathit{sim}_k = \\exp(-\\lambda_{i,c}\\, d_k),\\;\\; d_k = d(x_k,\\phi_{i,c})$", "how far the domain beliefs apply to this situation"),
        ("2", "$\\bar P_{k,a} = \\mathit{sim}_k P_{i,c,a} + (1-\\mathit{sim}_k) P^{\\,0}_a,\\;\\; \\bar R_k$ likewise", "applied beliefs: domain beliefs integrated with a default"),
        ("3", "$P_{k,a} \\sim \\mathrm{Dirichlet}(\\kappa_{i,c}\\bar P_{k,a}),\\;\\; R_k(s') \\sim \\mathcal{N}(\\bar R_k(s'), \\sigma^2/\\kappa_{i,c})$", "subjective uncertainty about both components"),
        ("4", "$M_k = \\{a : -\\sum_{s'} P_{k,a}(s')\\min(R_k(s'),0) \\leq \\tau_{i,c}\\}$", "task model: actions whose anticipated punishment is tolerable"),
        ("5", "$s'_{1..K} \\sim q(s'\\mid a) \\propto P_{k,a}(s')(|R_k(s')| + f),\\;\\; \\hat Q(a) = \\sum_j w_j R_k(s'_j)/\\sum_j w_j$", "planning by $K$ utility-weighted simulations"),
        ("6", "$\\pi(a) \\propto \\exp(\\beta\\,\\hat Q(a)),\\;\\; a \\in M_k$", "behavior: softmax over the represented actions"),
    ]
    x0, y0 = 11.2, 12.0
    for i, (n, e, gloss) in enumerate(eqs):
        y = y0 - i * 2.25; two = "\n" in e
        _num(ax, x0 + 0.25, y, n)
        ax.text(x0 + 0.72, y, e, ha="left", va="center", fontsize=12.5, color=INK, linespacing=1.6)
        ax.text(x0 + 0.72, y - (1.0 if two else 0.7), gloss, ha="left", va="center", fontsize=11, color=SLATE, style="italic")
    for j, (kind, t) in enumerate([("latent", "latent"), ("det", "deterministic"), ("obs", "observed")]):
        xk = 11.4 + j * 3.4
        node(ax, xk, -0.9, "", kind, r=0.2); ax.text(xk + 0.35, -0.9, t, ha="left", va="center", fontsize=10, color=SLATE)

def figure1_v2():
    fig = plt.figure(figsize=(12.5, 9.6)); ax = fig.add_axes([0.01, 0.01, 0.98, 0.98]); draw_dag_v2(ax)
    fig.savefig("fig1_framework_v2.png", dpi=300, facecolor="white"); fig.savefig("fig1_framework_v2.pdf", facecolor="white"); plt.close(fig)


def figure1():  # the nested organisation is now the manuscript's Figure 1 (v1 kept as fig1_framework_v1_arrows.png)
    global FONT_SCALE; _old = FONT_SCALE; FONT_SCALE = 1.08
    fig = plt.figure(figsize=(16, 10.6)); ax = fig.add_axes([0.01, 0.01, 0.98, 0.98]); draw_dag_v2(ax)
    fig.savefig("fig1_framework.png", dpi=300, facecolor="white"); fig.savefig("fig1_framework.pdf", facecolor="white"); plt.close(fig)
    FONT_SCALE = _old

if __name__ == "__main__":
    figure1(); figure2(); figure3(); figure4(); figure5()
    print("saved fig1_framework, fig2_core_beliefs, fig3_generalization, fig4_simulation, fig5_pruning (.png/.pdf)")


# =============================================================== Figure 4 (merged): simulation and pruning
def figure4_merged():
    global NO_ANNOT; NO_ANNOT = True
    """Over- and under-simulation of feared outcomes side by side: dwelling, value estimate vs K,
    behavior vs K (simulation); pruning rule, incentive test (pruning)."""
    fig = plt.figure(figsize=(18, 11.5))
    gs = fig.add_gridspec(2, 6, hspace=0.5, wspace=0.9, left=0.05, right=0.985, top=0.9, bottom=0.08)
    x = np.arange(len(K_GRID))
    # A dwelling: believed vs simulated share of the rebuff after impressing
    ax = fig.add_subplot(gs[0, 0:2]); ax.set_title("What planning dwells on: the rebuff after impressing", fontsize=13, color=INK, loc="left")
    xa = np.arange(4); w = 0.36
    bel = [baseline[k]["rebuff_believed"] for k in KEYS]; sim = [baseline[k]["rebuff_simulated"] if baseline[k]["impress_represented"] > 0.5 else 0 for k in KEYS]
    ax.bar(xa - w/2, bel, w, color="white", ec=[COL[k] for k in KEYS], lw=1.8); ax.bar(xa + w/2, sim, w, color=[COL[k] for k in KEYS], ec=INK, lw=0.5)
    ax.text(3 + w/2, 0.03, "impress not\nsimulated", ha="center", va="bottom", fontsize=10.5, color=COL["social_prune"])
    ax.annotate("rare, catastrophic,\nover-simulated", xy=(2 + w/2, sim[2]), xytext=(2.85, 0.82), fontsize=10.5, color=COL["social_sim"], ha="center", va="center", arrowprops=dict(arrowstyle="->", color=COL["social_sim"], lw=0.9))
    ax.set_xticks(xa); ax.set_xticklabels(["healthy", "achievement", "social\nsimulator", "social\npruner"], fontsize=11); ax.set_ylabel("believed probability (open) /\nshare of simulations (filled)"); ax.set_ylim(0, 1.0); _clean(ax)
    # B value estimate vs K
    ax = fig.add_subplot(gs[0, 2:4]); ax.set_title("Value of impressing estimated with $K$ simulations", fontsize=13, color=INK, loc="left")
    for k, lab in [("social_sim", "social beliefs"), ("healthy", "default beliefs")]:
        ax.plot(x, [r["q_impress_hat"] for r in timing[k]], color=COL[k], lw=2.2, marker="o", ms=4.5, label=lab); ax.axhline(timing[k][-1]["q_impress_exact"], color=COL[k], ls=":", lw=1.1)
    ax.text(6.9, timing["healthy"][-1]["q_impress_exact"] - 0.15, "expectation", ha="right", va="top", fontsize=10.5, color=COL["healthy"]); ax.text(6.9, timing["social_sim"][-1]["q_impress_exact"] + 0.15, "expectation", ha="right", va="bottom", fontsize=10.5, color=COL["social_sim"])
    ax.annotate("judged by its catastrophe", xy=(0.1, timing["social_sim"][0]["q_impress_hat"]), xytext=(2.2, -4.8), fontsize=10.5, color=COL["social_sim"], va="center", arrowprops=dict(arrowstyle="->", color=COL["social_sim"], lw=0.8))
    ax.annotate("judged by its triumph", xy=(0.1, timing["healthy"][0]["q_impress_hat"]), xytext=(2.2, 1.95), fontsize=10.5, color=COL["healthy"], va="center", arrowprops=dict(arrowstyle="->", color=COL["healthy"], lw=0.8))
    ax.axhline(0, color=INK, lw=0.6); ax.set_ylim(-5.4, 2.5); ax.set_xticks(x); ax.set_xticklabels([str(K) if K else "exact" for K in K_GRID]); ax.set_xlabel("simulations per action, $K$"); ax.set_ylabel("$\\hat Q(\\mathrm{impress})$"); ax.legend(frameon=False, fontsize=10.5, loc="center right", labelspacing=1.0, handlelength=2.2); _clean(ax)
    # C behavior vs K
    ax = fig.add_subplot(gs[0, 4:6]); ax.set_title("Time to simulate and behavior", fontsize=13, color=INK, loc="left")
    for k in KEYS: ax.plot(x, [r["withdraw"] for r in timing[k]], ls=LS[k], color=COL[k], lw=2.2, marker="o", ms=4.5)
    ax.axvline(K_GRID.index(K_SIM), color=GRID, lw=6, zorder=0); ax.text(K_GRID.index(K_SIM), 0.03, "default", ha="center", fontsize=10, color=SLATE)
    ax.annotate("avoidance needs\ndeliberation", xy=(0.15, timing["social_sim"][0]["withdraw"]), xytext=(1.7, 0.4), fontsize=10.5, color=COL["social_sim"], ha="center", va="center", arrowprops=dict(arrowstyle="->", color=COL["social_sim"], lw=0.9))
    ax.text(6.9, 0.94, "pruner: robust to time pressure", ha="right", va="bottom", fontsize=10.5, color=COL["social_prune"])
    ax.set_xticks(x); ax.set_xticklabels([str(K) if K else "exact" for K in K_GRID]); ax.set_xlabel("simulations per action, $K$"); ax.set_ylabel("$\\pi(\\mathrm{withdraw})$"); ax.set_ylim(0, 1.02); _clean(ax)
    # D pruning rule
    ax = fig.add_subplot(gs[1, 1:3]); ax.set_title("The pruning rule", fontsize=13, color=INK, loc="left")
    xd = np.arange(4); w = 0.26
    for i, k in enumerate(["healthy", "achievement", "social_sim"]):
        Pbar, R = blended(k, 1.0); ax.bar(xd + (i - 1) * w, [expected_punishment(Pbar[a], R) for a in ACTIONS], w, color=COL[k], ec=INK, lw=0.5)
    ax.axhspan(2.0, 4.6, color=COL["social_prune"], alpha=0.06, lw=0); ax.axhline(2.0, color=COL["social_prune"], ls="--", lw=1.4); ax.axhline(4.0, color=SLATE, ls=":", lw=1.3)
    ax.text(3.68, 2.0, "$\\tau$ = 2\n(pruner)", ha="left", va="center", fontsize=10.5, color=COL["social_prune"], clip_on=False); ax.text(3.68, 4.0, "$\\tau$ = 4\n(others)", ha="left", va="center", fontsize=10.5, color=SLATE, clip_on=False)
    ax.text(-0.5, 4.5, "pruned by the pruner", ha="left", va="top", fontsize=10.5, style="italic", color=COL["social_prune"])
    ax.set_xticks(xd); ax.set_xticklabels(ACTION_LAB); ax.set_ylabel("anticipated punishment  $-\\sum_{s'} P_{k,a}(s')\\min(R_k(s'),0)$"); ax.set_ylim(0, 4.6); ax.set_xlim(-0.6, 3.6); _clean(ax)
    # E incentive test
    ax = fig.add_subplot(gs[1, 3:5]); bc = bonus_crossover(); ax.set_title("Incentive test: a prize for impressing", fontsize=13, color=INK, loc="left")
    ax.axvline(bc, color=SLATE, ls=":", lw=1.2)
    for k in KEYS: ax.plot(BONUS, [r["exposed"] for r in incentive[k]], ls=LS[k], color=COL[k], lw=2.2)
    ax.text(bc + 0.12, 0.45, "impressing becomes the\nbest option under the\nsocial agents' own beliefs", fontsize=10.5, color=SLATE, va="center")
    ax.annotate("value forgone: pruned,\nso value-insensitive", xy=(5.4, incentive["social_prune"][-3]["exposed"]), xytext=(4.2, 0.27), fontsize=10.5, color=COL["social_prune"], ha="center", va="center", arrowprops=dict(arrowstyle="->", color=COL["social_prune"], lw=0.9))
    ax.set_xlabel("bonus added to impress / banter"); ax.set_ylabel("$\\pi(\\mathrm{impress\\ or\\ banter})$"); ax.set_xlim(0, 6); ax.set_ylim(0, 1.02); _clean(ax)
    for lab, xx, yy in [("A", 0.012, 0.93), ("B", 0.345, 0.93), ("C", 0.675, 0.93), ("D", 0.18, 0.47), ("E", 0.51, 0.47)]: panel_label(fig, xx, yy, lab)
    agent_legend(fig, 0.965)
    fig.savefig("fig4_simulation_pruning.png", dpi=300, facecolor="white"); fig.savefig("fig4_simulation_pruning.pdf", facecolor="white"); plt.close(fig)
    NO_ANNOT = False
