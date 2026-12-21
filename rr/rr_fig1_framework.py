"""Figure 1 of the revised manuscript: the generative model, drawn around a deck of task schemas.

Round 28 (Paul, 30 Nov 2026), six changes to the model, all drawn here:
  1  the deck has the further alternative that a situation is none of the person's schemas (a narrow card, "none");
  2  the likelihood is on the embedding of a description: each card shows the cosine of the situation to the prototype of
     the schema (bar) and the boundary that the sharpness of the schema sets (tick); the feature rows are gone;
  3  the scale of the likelihood is calibrated (T in stage 1);
  4  recognition follows from matching the states of the situation to the abstract states of each schema, with "no
     counterpart" as an option (one arrow from the situation to the deck; stages 1 and 2);
  5  the task representation keeps the reading under which an outcome occurs, so that values are averages over schemas
     (stages 2 to 5 carry the pair c, s');
  6  in a learning task the outcomes also revise which schema is taken to apply (stage 11, the node between outcome and
     behavior).
The match of a state to an abstract state is written m_{i,c}(z | s) (it was b_k, which is also the behavior node).
Round 34 (Paul, 30 Nov 2026): whatever the person holds or computes carries i, whatever belongs to one situation carries k,
and transitions are written as conditionals: P_{i,c,k}(s' | s, a) and R_{i,c,k}(s') for the reading of situation k under
schema c, P-bar_{i,k} and R-bar_{i,k} for the task representation, P_{i,k} and R_{i,k} for one encounter, M_{i,k}, tau_{i,k},
and the learner's estimate P-hat_{i,t}.  The version of round 33 is in backup_r33/.
Round 45 (Paul, 1 Dec 2026): the posterior multiplies P_{i,c,k} and R_{i,c,k} only in the value of an action (stage 2 here,
Eq. 5 of the main text); the task representation node is P_{i,c,k}, R_{i,c,k}, and the values drawn on one encounter carry a
tilde.  The version of round 44 is in backup_r44/.  The
posteriors, cosines, boundaries and priors are those computed from text in schema_recognition.py for the talk at work
described with its actions and outcomes (out/S15_recognition.json); the content of the bodily-catastrophe and illness
schemas and their thresholds are illustrative.  The version of round 27 is in backup_r27/.


A person's world model is a deck of TASK SCHEMAS.  Each schema is a category of task with its own world model: what its
instances are like, how common it is, and what to expect and do in them (P, R, pi).  The DEFAULT schema (c = 0) holds no
content of its own: its content is whatever the instructions of the task convey.  A situation is categorized over the
whole deck (stage 1) and the task representation is the sum of the schemas' world models weighted by their posteriors
(stage 2).  Below the deck the task representation informs a planning task (stages 5-6) and a learning task (stages
7-10) separately.
Round 72 (Paul, 14 Dec 2026): a schema is recognized from the elements of a situation alone.  Each card shows three bars,
the cosine of the situation's states, actions and outcomes with the abstract ones of the schema, each with the boundary
that the sharpness of that role sets; the single bar "similarity to prototype" is gone.  The version of round 71 is in backup_r71/.
Round 47 (Paul, 1 Dec 2026): "remove equations from Fig. 1, and explain them all in-text instead".  The panel of equations is
removed and the canvas ends at the deck; the version of round 46 is in backup_r46/.
Round 97 (Paul, 20 Dec 2026): the world model is always written with both indices; the label of the deck reads
"world model  Phi_{i,c}:  task schemas  (prior)".  The version of round 96 is in backup_r96/.
Round 100 (Paul, 21 Dec 2026, at Dafna Yavetz's comments): the situation card names both parts of the situation ("a talk at work,
heart racing"), the axis of the avoidance row is labelled "anticipated punishment", and the key says that hatching means
"not considered".  The version of round 99 is in backup_r99/.
Earlier rounds (22 to 27) are described in backup_r27/rr_fig1_framework.py.   Run:  python rr_fig1_framework.py
"""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Polygon
import rr_style as S
import schema_features as SF
import schema_content as SC
import schema_recognition as SR

HERE = pathlib.Path(__file__).resolve().parent
S.rc(13)
K, GREY, LIGHT = "black", "#7A7A7A", "#B9B9B9"
TASK_FILL, DET_FILL, OBS_FILL, ACT_FILL = "#FBF7EE", "#E4ECEF", "#C9CFD3", "#E4ECF5"
FS_EQ, FS_BOX, FS_NODE, FS_NUM, FS_LAB, FS_CARD, FS_FEAT, FS_TINY = 16.0, 14, 16, 11.5, 13, 12.5, 11.5, 9.5

# ------------------------------------------------------------------ the deck: numbers computed from text (schema_recognition.py)
RES = json.load(open(SR.JSON))["models"][SF.MODELS[0]]
POST, COS, RSTAR = RES["talk_deck"], RES["cos_roles"]["talk at work"], RES["rstar"]      # round 72: one cosine and one boundary for each role
ROLES = (("states", "state"), ("actions", "action"), ("outcomes", "outcome")); DY_ROLE = 0.42
PRIOR = {c: (1 - SR.P_NONE) * v for c, v in SF.PRIOR.items()}
soc = SC.SCHEMAS["socially undesirable"]
SCHEMAS = [   # name, key in the results, colour, the schema as an abstract task, threshold
    ("default\n($c$ = 0)",  SR.DEFAULT, "#8A8A8A", None, None),
    ("social\nevaluation",  SR.SOCIAL, "#C9645A", dict(root="others watch me", acts=("expose", "protect"), outs=("ridicule", "nothing", "rejection"), R=("\u22123", "0", "\u22126"), p=((0.35, 0.35, 0.30), (0.01, 0.97, 0.02)), bad=(0.5, 0.0, 1.0)), soc["tau"]["pruner"]),
    ("bodily\ncatastrophe", "bodily catastrophe", "#7A4E8C", dict(root="a bodily sensation", acts=("carry on", "escape"), outs=("collapse", "nothing", "panic"), R=("\u22126", "0", "\u22124"), p=((0.30, 0.40, 0.30), (0.03, 0.90, 0.07)), bad=(1.0, 0.0, 0.6)), 1.4),
    ("illness",              "illness", "#3E7D4F", dict(root="a symptom, a test", acts=("wait", "check"), outs=("illness", "nothing", "bad news"), R=("\u22126", "0", "\u22124"), p=((0.35, 0.45, 0.20), (0.10, 0.80, 0.10)), bad=(1.0, 0.0, 0.6)), 3.4),
]
X_TREE = dict(root="a talk at work,\nheart racing", acts=("go on", "cut short"), outs=("laughter", "a nod", "faintness"), R=("+3", "0", "\u22123"), p=((0.45, 0.40, 0.15), (0.05, 0.85, 0.10)), bad=(0.0, 0.0, 0.0))   # the situation: a concrete task
COS_FULL = 0.8                                    # a cosine of .8 fills a bar
print("posterior over the deck for the talk at work:", {c: round(v, 3) for c, v in POST.items()})


def box(ax, x, y, w, h, label=None, fc="none", ec=K, lw=1.2, ls="-", fs=FS_BOX, r=0.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.01,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=1))
    if label: ax.text(x + 0.22, y + h - 0.16, label, ha="left", va="top", fontsize=fs, weight="bold", linespacing=1.15, zorder=5)


def node(ax, x, y, label, kind="latent", r=0.52, fs=FS_NODE):
    fill = {"latent": "white", "det": DET_FILL, "obs": OBS_FILL}[kind]
    if kind == "det":
        ax.add_patch(FancyBboxPatch((x - r * 1.25, y - r * 0.74), 2.5 * r, 1.48 * r, boxstyle="round,pad=0.02,rounding_size=0.14",
                                    fc=fill, ec=K, lw=1.2, zorder=3))
    else:
        ax.add_patch(Circle((x, y), r, fc=fill, ec=K, lw=1.2, zorder=3))
    if label: ax.text(x, y, label, ha="center", va="center", fontsize=fs, zorder=5)


def num(ax, x, y, n):
    ax.add_patch(Circle((x, y), 0.3, fc="white", ec=K, lw=0.8, zorder=6))
    ax.text(x, y - 0.01, str(n), ha="center", va="center", fontsize=FS_NUM, zorder=7)


def arrow(ax, p1, p2, r1=0.52, r2=0.52, n=None, off=(0.55, 0), frac=0.5, lw=1.3, color=K, ms=13):
    d = np.array(p2, float) - np.array(p1, float); u = d / np.hypot(*d)
    a = np.array(p1) + u * r1; b = np.array(p2) - u * (r2 + 0.05)
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, zorder=4, shrinkA=0, shrinkB=0))
    if n is not None: num(ax, *(a + (b - a) * frac + np.array(off)), n)


def task_tree(ax, cx, y, spec, col, concrete=False):
    """A task as a small tree: the state it starts in, two actions, three outcomes.  Line width: believed probability of the
    outcome after the action; fill: how bad the outcome is.  spec None: the default schema, whose states are those of the
    task as instructed."""
    empty = spec is None; ec, ls = (GREY, (0, (3, 2))) if empty else (K, "-")
    def rect(x, yy, ww, hh, fc, text=None, fs=9.0):
        ax.add_patch(FancyBboxPatch((x - ww / 2, yy - hh / 2), ww, hh, boxstyle="round,pad=0.01,rounding_size=0.08", fc=fc, ec=ec, lw=0.9, ls=ls, zorder=3))
        if text: ax.text(x, yy - 0.01, text, ha="center", va="center", fontsize=fs, zorder=5, style="normal" if concrete else "italic", **({"linespacing": 1.0} if "\n" in text else {}))
    ya, yo = y - 0.98, y - 1.98; xa = (cx - 0.76, cx + 0.76); xo = (cx - 1.04, cx, cx + 1.04)
    two = (not empty) and "\n" in spec["root"]             # a root in two lines: the box grows upward, its lower edge stays where the branches start
    rect(cx, y + (0.13 if two else 0), 2.55, 0.70 if two else 0.44, "white" if empty else "#F4F2EE", "as instructed" if empty else spec["root"])
    for i, x1 in enumerate(xa):
        ax.plot([cx + (-0.3 if i == 0 else 0.3), x1], [y - 0.22, ya + 0.22], color=ec, lw=0.9, ls=ls, zorder=2)
        for j, x2 in enumerate(xo):
            ax.plot([x1, x2], [ya - 0.22, yo + 0.19], color=ec, lw=0.7 if empty else 0.5 + 2.6 * spec["p"][i][j], ls=ls, zorder=2, solid_capstyle="round")
        rect(x1, ya, 1.36, 0.44, "white" if empty else ACT_FILL, None if empty else spec["acts"][i], fs=8.8)
    for j, x2 in enumerate(xo):
        fill = "white" if empty else (matplotlib.colors.to_rgba(col, 0.06 + 0.9 * spec["bad"][j]) if not concrete else "#E9ECEE")
        ax.add_patch(Circle((x2, yo), 0.17, fc=fill, ec=ec, lw=0.9, ls=ls, zorder=3))
        if not empty:
            ax.text(x2, yo - 0.4, spec["outs"][j], ha="center", va="center", fontsize=8.4, zorder=5, style="normal" if concrete else "italic")
            ax.text(x2, yo - 0.8, spec["R"][j], ha="center", va="center", fontsize=9.6, weight="bold", zorder=5)      # the reward attached to the state


class Mini:
    """A small plot drawn inside the main axes: maps data coordinates into the rectangle (x, y, w, h)."""
    def __init__(self, ax, x, y, w, h, xlim, ylim):
        self.ax, self.x, self.y, self.w, self.h, self.xlim, self.ylim = ax, x, y, w, h, xlim, ylim
    def X(self, u): return self.x + self.w * (np.asarray(u, float) - self.xlim[0]) / (self.xlim[1] - self.xlim[0])
    def Y(self, v): return self.y + self.h * (np.asarray(v, float) - self.ylim[0]) / (self.ylim[1] - self.ylim[0])
    def line(self, u, v, **kw): self.ax.plot(self.X(u), self.Y(v), solid_capstyle="round", **kw)
    def text(self, u, v, s, **kw): self.ax.text(float(self.X(u)), float(self.Y(v)), s, **kw)


def threshold(ax, x, cw, tau, col, y):
    """The pruning threshold on anticipated punishment: actions beyond it (hatched) are not considered.  tau None: the default schema."""
    pad = 0.42; m = Mini(ax, x + pad, y, cw - 2 * pad, 0.42, (0, 5), (0, 1))
    if tau is not None:
        ax.add_patch(Rectangle((float(m.X(tau)), m.y), float(m.X(5) - m.X(tau)), m.h, fc=matplotlib.colors.to_rgba(col, 0.28), ec="none", hatch="////", zorder=3))
        m.line([tau, tau], [-0.25, 1.35], color=col, lw=2.4, zorder=5); m.text(tau, 1.5, "$\\tau$", ha="center", va="bottom", fontsize=FS_FEAT, zorder=5)
    m.line([0, 5], [0, 0], color=K if tau is not None else GREY, lw=1.0, zorder=4)
    if tau is not None: ax.text(x + cw / 2, y - 0.36, "anticipated punishment", ha="center", va="center", fontsize=8.4, zorder=5)


W, H = 23.35, 25.7      # round 47: the canvas ends at the right edge of the deck (it was 33.4 wide, with the equations)
fig = plt.figure(figsize=(W / 2, H / 2))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

# ================================================================== the deck of task schemas (the world model, a prior), and the situation beside it
NW, CW, GAP = 1.75, 3.34, 0.17                       # width of the card "none", of a schema card, gap
XD0 = 6.25; XN = XD0 + 0.25; X0 = XN + NW + GAP      # the world model; the card "none"; left edge of the first schema card
XD1 = X0 + 4 * CW + 3 * GAP + 0.42
YB = 13.6; YT = YB + 10.3                            # bottom and top of the cards
XS, SW = 2.35, 3.3                                   # the situation: left edge and width of its column
XLAB = XS - 0.2
box(ax, XD0, YB - 0.35, XD1 - XD0, YT - YB + 1.3, "world model  $\\Phi_{i,c}$:  task schemas  (prior)", lw=1.5, ls=(0, (5, 3)))
Y_NAME, Y_ST = YT - 0.75, YT - 1.6                  # Y_ST: the top of the tree of states
Y_COS, Y_PI, Y_PRIOR = YT - 5.75, YT - 7.75, YB + 0.55
ax.text(XLAB, Y_ST - 1.0, "states,\nactions,\n$P$ and $R$", ha="right", va="center", fontsize=FS_FEAT, weight="bold", linespacing=1.1)
XR = XD0 - 0.35                                       # the rows of the cards are labelled beside the deck
for _i, (_r, _lab) in enumerate(ROLES): ax.text(XR, Y_COS + DY_ROLE * (1 - _i), f"{_lab} similarity", ha="right", va="center", fontsize=FS_FEAT, weight="bold")
ax.text(XR, Y_PI + 0.2, "avoidance  $\\pi_{i,c}$", ha="right", va="center", fontsize=FS_FEAT, weight="bold")
ax.text(XR, Y_PRIOR, "prior $p_i(c)$", ha="right", va="center", fontsize=FS_FEAT, weight="bold")
Y_POST = YB - 1.05
ax.text(XR, Y_POST, "posterior $p_i(c\\,|\\,x_k)$", ha="right", va="center", fontsize=FS_FEAT, weight="bold")

# the situation: a concrete task, its states and actions in words
YSB = Y_ST - 3.25
ax.add_patch(FancyBboxPatch((XS, YSB), SW, YT - YSB, boxstyle="round,pad=0.01,rounding_size=0.15", fc=matplotlib.colors.to_rgba(OBS_FILL, 0.45), ec=K, lw=1.3, zorder=2))
ax.text(XS + SW / 2, Y_NAME + 0.1, "situation $k$\n(observed)", ha="center", va="center", fontsize=FS_CARD, weight="bold", linespacing=1.05, zorder=5)
task_tree(ax, XS + SW / 2, Y_ST, X_TREE, "#555555", concrete=True)
arrow(ax, (XS + SW, Y_ST - 1.0), (XD0, Y_ST - 1.0), r1=0.05, r2=0.0, n=1, off=(0, 0.52))       # stage 1: the states of the situation are matched to those of each schema
for (kind, t), (xk, yk) in zip((("latent", "latent"), ("det", "deterministic"), ("obs", "observed")), ((0.7, H - 0.55), (2.95, H - 0.55), (0.7, H - 1.2))):
    node(ax, xk, yk, "", kind, r=0.22); ax.text(xk + 0.4, yk, t, ha="left", va="center", fontsize=11.5)      # the key, in two rows, clear of the deck
ax.add_patch(Rectangle((2.95 - 0.3, H - 1.2 - 0.19), 0.6, 0.38, fc=matplotlib.colors.to_rgba(GREY, 0.28), ec=GREY, lw=0.6, hatch="////", zorder=3))
ax.text(2.95 + 0.4, H - 1.2, "not considered", ha="left", va="center", fontsize=11.5)                        # what the hatching in the avoidance row means


def prior_and_posterior(x, w, pr, po, col, number_below=False):
    ax.add_patch(Rectangle((x, Y_PRIOR - 0.15), w, 0.3, fc="white", ec=GREY, lw=0.6, zorder=3))
    ax.add_patch(Rectangle((x, Y_PRIOR - 0.15), w * pr, 0.3, fc=GREY, ec="none", zorder=4))
    wp = w if number_below else w - 0.85
    ax.add_patch(Rectangle((x, Y_POST - 0.18), wp, 0.36, fc="white", ec=K, lw=0.8, zorder=3))
    ax.add_patch(Rectangle((x, Y_POST - 0.18), wp * po, 0.36, fc=col, ec="none", zorder=4))
    if number_below: ax.text(x + wp / 2, Y_POST - 0.5, f"{po:.2f}", ha="center", va="center", fontsize=FS_FEAT, zorder=5)
    else: ax.text(x + wp + 0.12, Y_POST, f"{po:.2f}", ha="left", va="center", fontsize=FS_FEAT, zorder=5)


# the alternative that the situation is none of the person's schemas: no states of its own, nothing to match
ax.add_patch(FancyBboxPatch((XN, YB), NW, YT - YB, boxstyle="round,pad=0.01,rounding_size=0.15", fc="white", ec=LIGHT, lw=1.5, ls=(0, (4, 2.5)), zorder=2))
ax.text(XN + NW / 2, Y_NAME, "none\n($\\varnothing$)", ha="center", va="center", fontsize=FS_CARD, weight="bold", linespacing=1.05, zorder=5)
ax.add_patch(FancyBboxPatch((XN + 0.14, Y_ST - 0.22), NW - 0.28, 0.44, boxstyle="round,pad=0.01,rounding_size=0.08", fc="white", ec=GREY, lw=0.9, ls=(0, (3, 2)), zorder=3))
ax.text(XN + NW / 2, Y_ST - 0.01, "as described", ha="center", va="center", fontsize=8.4, style="italic", zorder=5)
prior_and_posterior(XN + 0.22, NW - 0.44, SR.P_NONE, POST["none"], LIGHT, number_below=True)

centers = [XN + NW / 2]
for j, (name, key, col, states, tau) in enumerate(SCHEMAS):
    x = X0 + j * (CW + GAP); cx = x + CW / 2; centers.append(cx); default = j == 0
    if j == len(SCHEMAS) - 1:                          # more cards behind the last one: the deck goes on
        for d in (0.3, 0.15):
            ax.add_patch(FancyBboxPatch((x + d, YB), CW, YT - YB, boxstyle="round,pad=0.01,rounding_size=0.15", fc="white", ec=GREY, lw=0.9, zorder=1))
    ax.add_patch(FancyBboxPatch((x, YB), CW, YT - YB, boxstyle="round,pad=0.01,rounding_size=0.15", fc="white" if default else matplotlib.colors.to_rgba(col, 0.07),
                                ec=col, lw=1.5, ls=(0, (4, 2.5)) if default else "-", zorder=2))
    ax.text(cx, Y_NAME, name, ha="center", va="center", fontsize=FS_CARD, weight="bold", linespacing=1.05, zorder=5)
    task_tree(ax, cx, Y_ST, states, col)               # the schema as an abstract task: its abstract states and actions
    bx, bw = x + 0.4, CW - 0.8                         # stage 1: for each role, the cosine of the situation's elements with the schema's abstract ones, and the boundary that the sharpness of the role sets
    for i_, (r_, _) in enumerate(ROLES):
        yb = Y_COS + DY_ROLE * (1 - i_); cv = COS[key][r_] or 0.0
        ax.add_patch(Rectangle((bx, yb - 0.11), bw, 0.22, fc="white", ec=GREY, lw=0.6, zorder=3))
        ax.add_patch(Rectangle((bx, yb - 0.11), bw * min(max(cv, 0) / COS_FULL, 1.0), 0.22, fc=col, ec="none", zorder=4))
        xt = bx + bw * RSTAR[key][r_] / COS_FULL; ax.plot([xt, xt], [yb - 0.19, yb + 0.19], color=K, lw=1.6, zorder=5, solid_capstyle="butt")
    threshold(ax, x, CW, tau, col, Y_PI)
    prior_and_posterior(bx, bw, PRIOR[key], POST[key], col)

# ================================================================== the task representation: every reading of the task, weighted by its posterior
LX0, LX1 = 0.8, XD1 - 0.4
XM = 0.5 * (centers[1] + centers[-1])
box(ax, LX0, 6.15, LX1 - LX0, 3.6, "task representation", fc=TASK_FILL, lw=1.0)
for cx in centers: arrow(ax, (cx - (0.0 if cx == centers[0] else 0.4), Y_POST - (0.75 if cx == centers[0] else 0.2)), (XM + (cx - XM) * 0.12, 9.75), r1=0.0, r2=0.0, lw=1.0, ms=10)
num(ax, XM + 1.3, 10.6, 2)
PB, P, R, M = (XM, 8.75), (5.6, 7.35), (9.8, 7.35), (18.2, 7.35)
node(ax, *PB, "$P_{i,c,k},\\ R_{i,c,k}$", "det", r=0.95, fs=14.5)
node(ax, *P, "$\\tilde P_{i,c,k}$", r=0.66, fs=13.5); node(ax, *R, "$\\tilde R_{i,c,k}$", r=0.66, fs=13.5); node(ax, *M, "$M_{i,k}$", r=0.58)
arrow(ax, PB, P, r1=1.3, r2=0.58, n=3, off=(-0.5, 0.35), frac=0.45); arrow(ax, PB, R, r1=1.1, r2=0.52)
ax.add_patch(FancyBboxPatch((4.3, 6.5), 6.8, 1.7, boxstyle="round,pad=0.01,rounding_size=0.18", fc="none", ec=GREY, lw=0.9, ls=(0, (4, 2.5)), zorder=1))
arrow(ax, (11.1, 7.35), M, r1=0.0, r2=0.55, n=4, off=(0.9, -0.5))
ax.text(M[0] + 0.85, M[1], "available\nactions", ha="left", va="center", fontsize=FS_FEAT, linespacing=1.1)

# ================================================================== two separate outputs: a learning task and a planning task
box(ax, LX0, 2.55, 9.9, 2.85, "learning", ec=GREY, ls=(0, (5, 3)))
box(ax, 11.4, 2.55, LX1 - 11.4, 2.85, "planning", ec=GREY, ls=(0, (5, 3)))
XL = 8.4
V, A, PH, O, BL, PT = (2.6, 3.55), (5.0, 3.55), (XL, 3.55), (4.2, 1.05), (XL, 1.05), (6.35, 1.05)
Q, B = (M[0], 3.55), (M[0], 1.05)
node(ax, *V, "$v_t$", r=0.47); node(ax, *A, "$\\alpha_t$", "det", r=0.5); node(ax, *PH, "$\\hat P_{i,t}$", r=0.6)
node(ax, *O, "$o_t$", "obs"); node(ax, *BL, "$b_t$", "obs"); node(ax, *PT, "$p_t(c)$", "det", r=0.55, fs=14)
node(ax, *Q, "$\\hat Q(a)$", "det", r=0.55); node(ax, *B, "$b_k$", "obs")
ax.text(O[0] - 0.8, O[1], "outcome", ha="right", va="center", fontsize=FS_LAB)
ax.text(BL[0] + 0.8, BL[1], "behavior", ha="left", va="center", fontsize=FS_LAB)
ax.text(B[0] + 0.8, B[1], "behavior", ha="left", va="center", fontsize=FS_LAB)
arrow(ax, M, Q, r1=0.55, r2=0.42, n=5, frac=0.55)
arrow(ax, Q, B, r1=0.42, n=6)
arrow(ax, (XL, 6.5), PH, r1=0.0, r2=0.6, n=7, frac=0.45)      # the task-level content is the learner's prior
arrow(ax, A, PH, r1=0.64, r2=0.6, n=8, off=(0.0, 0.5))
arrow(ax, V, A, r1=0.47, r2=0.64)
arrow(ax, O, PH, r2=0.6)
arrow(ax, O, V, r2=0.47, n=9, off=(-0.5, 0.05), frac=0.55)
arrow(ax, PH, BL, r1=0.6, n=10)
arrow(ax, O, PT, r2=0.72, n=11, off=(0.0, -0.5))             # stage 11: outcomes revise which schema is taken to apply, within the task
arrow(ax, PT, BL, r1=0.72)

# Round 47 (Paul, 1 Dec 2026): the panel of equations that stood to the right of the diagram is removed; every stage is
# explained in the text (Sections II.2 to II.4) and in Supplementary Methods S3 and S15.  The circled numbers stay, because the
# text and the supplement refer to the stages by number.

fig.canvas.draw(); _r = fig.canvas.get_renderer(); _wpx = fig.get_size_inches()[0] * fig.dpi
_over = [t.get_text()[:60] for t in ax.texts if t.get_window_extent(_r).x1 > 0.995 * _wpx]; print("past the edge:", _over)
_right = max(t.get_window_extent(_r).x1 for t in ax.texts); print(f"rightmost text ends at {_right / _wpx:.3f} of the canvas width"); assert _right <= 0.995 * _wpx, "text runs past the right edge"
labels = S.finish(fig, name="fig1")
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig1_framework.{ext}", dpi=300, facecolor="white")
print("wrote", HERE / "fig1_framework.png", fig.get_size_inches())
