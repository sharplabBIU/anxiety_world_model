"""Figure 3 of the revised manuscript: Inferring the belief category of a situation (Section II.2, Eq. 4).

Round 72 (14 Dec 2026): schemas are recognized from the elements of a situation alone (schema_recognition.py).  The bars in
B are the cosine of the schema's abstract state (the mean embedding of the states of its described instances) to each
topic; the posteriors in C are those of the talk parsed into two states, two actions and three outcomes.

  A  Structured worry prompts (after Fig. 1 of the WORRY-WORLD proposal): the person fills in a decision tree, so that
     every component of the world model is reported; several prompts describe instances of one schema (round 88)
  B  Semantic parsing of a prompt into world-model components, and abstraction over the prompts of one schema into its
     prototype and the sharpness of each role (round 88)
     (round 89: the label says that the prompts are first grouped by a clustering model, Supplementary Methods S16)
  C  Bayesian categorization of a new situation over the person's belief categories (rows of Table 5) and the
     hypothesis that the situation is only the task as described (c = 0), which is scored on the same features, is
     defined by what a laboratory task looks like (abstract and semantically neutral on the dominant features), and has
     a low prior; its own priors over P, R and pi are wide, so the instructions fill them; outlined bars: such a lab task
  D  The beliefs brought to the situation: each category's world model weighted by its posterior probability

Round 6 (Paul, 25 Nov 2026): Arial, all text black, short labels; the explanations that were written inside the panels
are in the figure note.  Present and absent features are drawn as filled and open circles.

Round 21 (Paul, 29 Nov 2026): the features are computed from text.  x_k is the vector of normalized similarities of a
description to the topics (it sums to 1), each schema's likelihood is a Dirichlet whose profile is the average feature
vector of the situations the person describes, and the posteriors in C follow from Eq. 4 (schema_features.py; the numbers
are read from out/S18_features.json).  The priors, the common sharpness, and the content in D are hand-set illustrative
values (printed when the script runs).

Round 88 (Paul, 16 Dec 2026: "the figure should show that abstractions of a schema are made from several structured worry
prompts to general dimensions of the prototype and the range of the instance its sharpness").  A shows the first prompt
in full and the other four situations described for the schema by their starting situation and action (the texts of
schema_parse.EXEMPLARS).  B no longer shows the topic bars: the schema is drawn as its prototype (abstract state, abstract
actions, abstract outcomes) with one strip per role, on which the dots are the cosines of the described elements with
the abstract element that each instantiates, the line at 1 is the abstract element, and the shaded range runs from the
boundary cosine implied by the fitted sharpness of that role (schema_recognition.rstar) to 1.

Round 28 (Paul, 30 Nov 2026): the likelihood is on the embedding itself (schema_recognition.py).  A schema has a prototype,
the mean embedding of the situations the person describes for it, and a sharpness fitted to their scatter; the bars in B
and C are a readout of what a prototype or a situation is about (its cosine similarity to each topic) and no longer enter
the likelihood.  The talk in C is described with its actions and outcomes, which are matched to those of each schema, and
the deck has the further alternative that the situation is none of the person's schemas.  D shows the task representation
as a set of readings, one per schema, weighted by their posteriors.  Run:  python rr_fig3_categorization.py
"""
import pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

HERE = pathlib.Path(__file__).resolve().parent
import rr_style as S
S.rc(12)
INK, SLATE = "black", "#7A7A7A"       # INK: text and outlines; SLATE: secondary outlines only
RED, BLUE, GOLD, GREEN = "#C9645A", "#2F5D9E", "#C77F16", "#5B8C5A"
CARD, AFILL = "#F4F2EE", "#E4ECF5"
CAT_COL = {"social evaluation": "#C9645A", "bodily catastrophe": "#7A4E8C", "illness": "#3E7D4F",
           "reminders of a trauma": "#2F7A9E", "only the task described": "#9AA5AE"}
CAT_LAB = {"social evaluation": "social evaluation", "bodily catastrophe": "bodily catastrophe", "illness": "illness",
           "reminders of a trauma": "trauma reminders", "only the task described": "default schema ($c$ = 0)"}

# ------------------------------------------------------------------ the categorization (Eq. 4), with features computed from text
import json
import schema_features as F, schema_recognition as SR
REC = SR.load(0); _e = REC["e"]
RES = json.load(open(SR.JSON))["models"][F.MODELS[0]]
FEATURES = list(F.TOPICS)                        # the topics: a readout of what a situation or a schema is about
_T = _e(list(F.TOPICS.values()))
ABOUT_SCHEMA = _T @ REC["mu"]["social evaluation"]   # cosine of the prototype of the schema to each topic
ABOUT_NEW = _T @ _e(SR.TALK["start"])            # cosine of the description of the talk to each topic
NONE = "none"
post = dict(RES["talk_deck"])                    # the talk, with its actions and outcomes matched to those of each schema
post_lab = dict(RES["deck"]["laboratory task"])  # "Choose one of two shapes on the screen to win points."
THETA = list(post)                               # the order of the schemas; the last is "none of my schemas"
CAT_COL[NONE] = "#D8D5CE"; CAT_LAB[NONE] = "none of my schemas"
# one quantity, p(the audience reacts badly | I speak), under each reading; a situation that is the default schema or none is taken as described
P_BAD = {"social evaluation": 0.80, "bodily catastrophe": 0.55, "illness": 0.30, "reminders of a trauma": 0.35,
         "only the task described": 0.20, NONE: 0.20}
applied = sum(post[c] * P_BAD[c] for c in THETA)
print("the talk, cosine to topics:", dict(zip(FEATURES, np.round(ABOUT_NEW, 2))))
print("posteriors:", {c: round(v, 3) for c, v in post.items()}, " believed p(bad reaction) =", round(applied, 3))
print("posteriors, neutral laboratory task:", {c: round(v, 3) for c, v in post_lab.items()})


def box(ax, x, y, w, h, fc="white", ec=INK, lw=1.1, r=0.16, ls="-", z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p); return p


def arrow(ax, p1, p2, color=INK, lw=1.3, ms=13, z=3, rad=0.0, tr=None):
    kw = dict(arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0,
              connectionstyle=f"arc3,rad={rad}")
    if tr is not None: kw["transform"] = tr
    ax.add_patch(FancyArrowPatch(p1, p2, **kw))


def T(ax, x, y, s, **kw):
    kw.setdefault("fontsize", 11.5); kw.setdefault("color", INK); kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    return ax.text(x, y, s, **kw)


W_IN, H_IN = 13.5, 5.6
YT = 2 * H_IN                                         # top of every panel, in panel units (half inches)
fig = plt.figure(figsize=(W_IN, H_IN))
PANELS = {"A": (0.05, 3.85), "B": (4.05, 3.05), "C": (7.3, 3.4), "D": (10.9, 2.55)}   # left edge and width, inches


def panel(letter, title):
    x0, w = PANELS[letter]
    ax = fig.add_axes([x0 / W_IN, 0.0, w / W_IN, 1.0]); ax.set_xlim(0, 2 * w); ax.set_ylim(0, YT); ax.axis("off")
    ax.text(0.05, YT - 0.5, letter, fontsize=20, weight="bold", ha="left", va="center")
    ax.text(0.75, YT - 0.5, title, fontsize=13.5, weight="bold", ha="left", va="center")
    return ax


# ------------------------------------------------------------------ the described instances of the schema (several worry prompts) and their abstraction
import schema_parse as SP
SOC = SR.SOCIAL; MS = REC["M"][SOC]; INST = SP.EXEMPLARS[SOC]
_st = REC["vec"](dict(states=[x["states"][0] for x in INST], actions=[], outcomes=[]))["states"]
COS = dict(states=[float(v) for v in _st @ MS["Z"]["states"][0]],                       # each described state with the abstract state
           actions=[p[3] for p in REC["pairs"] if p[0] == SOC and p[2] == "actions"],    # each described action with the abstract action it instantiates
           outcomes=[p[3] for p in REC["pairs"] if p[0] == SOC and p[2] == "outcomes"])
RSTAR = {r: float(SR.rstar(MS["th"][r], REC["d"])) for r in SR.ROLES}                   # the cosine at which an element is as probable under the schema as under none
print("instances:", len(INST), {r: np.round(v, 2).tolist() for r, v in COS.items()}, "boundary", {r: round(v, 2) for r, v in RSTAR.items()})
assert len(INST) == 5 and len(COS["actions"]) == 6 and len(COS["outcomes"]) == 2 and INST[0]["states"][0].startswith("A friend has read my text")

# =================================================================================================== A
ax = panel("A", "Worry prompts")
box(ax, 0.1, 0.15, 7.5, 10.0, fc="white", ec=SLATE)
T(ax, 0.3, 9.83, "prompt 1", fontsize=10.2, weight="bold", ha="left")
box(ax, 1.05, 7.8, 5.6, 1.78, fc=CARD)
T(ax, 3.85, 9.26, "starting situation", fontsize=11.5, weight="bold")
T(ax, 3.85, 8.72, "“Hours after I text a friend, no reply,\nthough they have read it.”", fontsize=10.6, style="italic", linespacing=1.25)
T(ax, 3.85, 8.06, "feeling  −6", fontsize=10.6)
for xa, txt in ((0.3, "action 1:  follow up"), (4.0, "action 2:  wait")):
    box(ax, xa, 6.42, 3.4, 0.82, fc=AFILL, ec=BLUE); T(ax, xa + 1.7, 6.83, txt, fontsize=11.2, weight="bold")
arrow(ax, (3.2, 7.8), (2.0, 7.27), lw=1.0, ms=10); arrow(ax, (4.5, 7.8), (5.7, 7.27), lw=1.0, ms=10)
OUT = [("cold reply", "−5", "80%", 0.25), ("warm reply", "+6", "20%", 2.07), ("still nothing", "−4", "70%", 3.95), ("they call", "+5", "30%", 5.77)]
for name, feel, lik_, xo in OUT:
    box(ax, xo, 3.7, 1.68, 2.05, fc="white", ec=INK, lw=0.9)
    T(ax, xo + 0.84, 5.33, name, fontsize=10.2, weight="bold")
    T(ax, xo + 0.84, 4.72, f"feeling  {feel}", fontsize=10.2)
    T(ax, xo + 0.84, 4.13, f"likely  {lik_}", fontsize=10.2)
for xs, xo in ((1.3, 1.09), (2.7, 2.91), (5.0, 4.79), (6.4, 6.61)):
    ax.plot([xs, xo], [6.42, 5.75], color=INK, lw=0.9)
# the person's other prompts for the same schema: starting situation and action
T(ax, 0.3, 3.22, "prompts 2 to 5", fontsize=10.2, weight="bold", ha="left")
MORE = [("office party", "tell a joke"), ("gathering", "join in"), ("wedding", "give a toast"), ("meeting", "speak up")]
for j, (sit, act) in enumerate(MORE):
    xo = 0.25 + j * 1.84
    box(ax, xo, 0.45, 1.68, 2.4, fc="white", ec=SLATE, lw=0.9)
    box(ax, xo + 0.07, 1.65, 1.54, 1.05, fc=CARD, ec=INK, lw=0.8, r=0.1)
    T(ax, xo + 0.84, 2.17, sit, fontsize=9.4, style="italic", linespacing=1.1)
    ax.plot([xo + 0.84, xo + 0.84], [1.65, 1.32], color=INK, lw=0.8)
    box(ax, xo + 0.07, 0.6, 1.54, 0.72, fc=AFILL, ec=BLUE, lw=0.8, r=0.1)
    T(ax, xo + 0.84, 0.96, act, fontsize=9.2)

# =================================================================================================== B
ax = panel("B", "Parse, cluster, abstract")
box(ax, 0.1, 7.35, 5.9, 2.8, fc="white", ec=SLATE)
T(ax, 0.3, 9.5, "$\\pi_{i,c}$:  follow up, wait", fontsize=11.2, ha="left")
T(ax, 0.3, 8.75, "$P_{i,c}$:  $p$(cold reply | follow up) = .8", fontsize=11.2, ha="left")
T(ax, 0.3, 8.0, "$R_{i,c}$:  cold reply −5,  warm reply +6", fontsize=11.2, ha="left")
arrow(ax, (0.85, 7.32), (0.85, 6.62))
T(ax, 1.1, 6.95, "clustering: prompts 1 to 5 are one group;\nabstraction over the group", fontsize=9.3, ha="left", linespacing=1.12)   # round 89: the prompts are first grouped (Supplementary Methods S16)
box(ax, 0.1, 1.5, 5.9, 5.05, fc="#F7ECEA", ec=CAT_COL["social evaluation"], lw=1.4)
T(ax, 0.3, 6.15, "social evaluation", fontsize=11.5, weight="bold", ha="left")
BAR_FULL = 0.6                                   # a cosine of .6 fills a bar of panel C
X0, X1 = 3.55, 5.75                                   # the strip: cosine 0 to 1
T(ax, 0.3, 5.62, "prototype $\\bar{x}_{i,c}$", fontsize=10.2, ha="left")
T(ax, (X0 + X1) / 2, 5.62, "range $\\theta_{i,c,r}$", fontsize=10.2)
ROWS = [("states", "state", "average of the\nstarting situations", 4.62), ("actions", "actions", "expose fully, partly,\na little; protect", 3.55), ("outcomes", "outcomes", "ridicule, nothing\nhappens, rejection", 2.48)]
for r, lab, proto, y in ROWS:
    T(ax, 0.3, y + 0.41, lab, fontsize=10.2, weight="bold", ha="left")
    T(ax, 0.3, y - 0.13, proto, fontsize=9.6, ha="left", linespacing=1.08)
    xs = lambda c: X0 + (X1 - X0) * min(max(c, 0.0), 1.0)
    ax.add_patch(Rectangle((X0, y - 0.2), X1 - X0, 0.4, fc="white", ec=SLATE, lw=0.6, zorder=2))
    ax.add_patch(Rectangle((xs(RSTAR[r]), y - 0.2), X1 - xs(RSTAR[r]), 0.4, fc=CAT_COL["social evaluation"], ec="none", alpha=0.55, zorder=3))   # the range of the schema in this role
    ax.plot([X1, X1], [y - 0.3, y + 0.3], color=INK, lw=2.0, zorder=5, solid_capstyle="butt")                                                  # the abstract element itself
    ax.scatter([xs(c) for c in COS[r]], [y] * len(COS[r]), s=20, color=INK, zorder=6, lw=0)                                                     # the instances
for c, lab in ((0, "0"), (1, "1")): T(ax, X0 + (X1 - X0) * c, 1.98, lab, fontsize=9.4)
T(ax, (X0 + X1) / 2, 1.98, "cosine", fontsize=9.6)
for j, (nm, dx) in enumerate((("reminders of a trauma", 0.36), ("illness", 0.24), ("bodily catastrophe", 0.12))):
    box(ax, 0.1 + dx, 0.15 + 0.36 - dx, 5.6, 0.85, fc="white", ec=CAT_COL[nm], lw=1.1, z=1 + j)
T(ax, 3.02, 0.81, "other groups, other task schemas", fontsize=10.6, zorder=10)

# =================================================================================================== C
ax = panel("C", "Categorization")
box(ax, 0.1, 7.75, 6.6, 2.4, fc=CARD)
T(ax, 3.4, 9.78, "new situation $k$", fontsize=11.5, weight="bold")
T(ax, 3.4, 9.1, "“Giving a talk at work, my heart\nstarts racing.”", fontsize=10.6, style="italic", linespacing=1.25)
T(ax, 3.4, 8.12, "actions:  go on, cut short\noutcomes:  laughter, a nod, faintness", fontsize=9.6, linespacing=1.3)
T(ax, 0.3, 7.32, "about", fontsize=11.2, ha="left")
for j, (f, xv) in enumerate(zip(FEATURES, ABOUT_NEW)):
    y = 6.9 - j * 0.4
    ax.add_patch(Rectangle((0.3, y - 0.12), 1.0, 0.24, fc="white", ec=SLATE, lw=0.6, zorder=2))
    ax.add_patch(Rectangle((0.3, y - 0.12), 1.0 * min(max(xv, 0.0) / BAR_FULL, 1.0), 0.24, fc=INK, ec="none", zorder=3))   # cosine of the description to the topic
    T(ax, 1.45, y, f, fontsize=9.6, ha="left")
ic = ax.inset_axes([0.44, 0.14, 0.53, 0.235])
names = list(THETA)
ys = np.arange(len(names))[::-1]
ic.barh(ys + 0.16, [post[c] for c in names], color=[CAT_COL[c] for c in names], height=0.32)
ic.barh(ys - 0.17, [post_lab[c] for c in names], color="white", ec=[CAT_COL[c] for c in names], lw=1.0, height=0.3, ls=(0, (2.5, 1.2)))
for yy, c in zip(ys, names):
    if post[c] >= 0.05: ic.text(post[c] + 0.02, yy + 0.16, f"{post[c]:.2f}", fontsize=9.4, va="center")           # values below .05 are not printed
    if post_lab[c] >= 0.05: ic.text(post_lab[c] + 0.02, yy - 0.17, f"{post_lab[c]:.2f}", fontsize=9.4, va="center")
    ic.text(-0.04, yy, CAT_LAB[c], fontsize=10.0, va="center", ha="right")
ic.set_xlim(0, 1.0); ic.set_yticks([]); ic.set_xticks([0, 0.5, 1]); ic.tick_params(labelsize=9.4, length=2.5)
ic.set_ylim(-0.55, len(names) - 0.45)
for s_ in ("top", "right", "left"): ic.spines[s_].set_visible(False)
ic.set_xlabel("posterior $p_i(c\\,|\\,x_k)$", fontsize=10.6, labelpad=1)
ax.add_patch(Rectangle((0.3, 0.33), 0.42, 0.24, fc=SLATE, ec=SLATE, lw=1.0)); T(ax, 0.85, 0.45, "the talk", fontsize=10.0, ha="left")
ax.add_patch(Rectangle((2.5, 0.33), 0.42, 0.24, fc="white", ec=SLATE, lw=1.0, ls=(0, (2.5, 1.2)))); T(ax, 3.05, 0.45, "a neutral lab task", fontsize=10.0, ha="left")

# =================================================================================================== D
ax = panel("D", "Task representation")
box(ax, 0.1, 7.3, 4.9, 2.85, fc="#EEF3EA", ec=GREEN)
T(ax, 0.3, 9.55, "$Q(a) = \\sum_c\\, p_i(c\\,|\\,x_k)\\,Q_c(a)$", fontsize=11.2, ha="left")   # round 45: the posterior weights values, Eq. 5 of the main text
T(ax, 0.3, 8.65, "$Q_c(a) = \\sum_{s'} P_{i,c,k}(s'\\,|\\,s, a)\\,R_{i,c,k}(s')$", fontsize=11.2, ha="left")
T(ax, 0.3, 7.75, "default, none:  as described", fontsize=11.2, ha="left")
id_ = ax.inset_axes([0.05, 0.3, 0.9, 0.2])
left = 0.0
for c in names:
    seg = post[c] * P_BAD[c]
    id_.barh([0], [seg], left=left, color=CAT_COL[c], height=0.55, ec="white", lw=0.6)
    left += seg
id_.axvline(P_BAD["only the task described"], color=INK, ls=":", lw=1.3)
id_.axvline(applied, color=INK, lw=1.3)
id_.text(P_BAD["only the task described"] - 0.02, 0.42, f"instructed\n{P_BAD['only the task described']:.2f}", fontsize=9.6, ha="right", va="bottom", linespacing=1.05)
id_.text(applied + 0.02, 0.42, f"believed\n{applied:.2f}", fontsize=9.6, ha="left", va="bottom", linespacing=1.05)
id_.set_xlim(0, 1); id_.set_ylim(-0.4, 1.25); id_.set_clip_on(False); id_.set_yticks([]); id_.set_xticks([0, 0.5, 1]); id_.tick_params(labelsize=9.4, length=2.5)
for s_ in ("top", "right", "left"): id_.spines[s_].set_visible(False)
id_.set_xlabel("$p$(bad reaction | speak)", fontsize=10.6, labelpad=2)

# ------------------------------------------------------------------ arrows between panels (figure coordinates)
def fig_arrow(x1_in, x2_in, y_in, color=INK):
    arrow(fig.add_axes([0, 0, 1, 1], facecolor="none"), (x1_in / W_IN, y_in / H_IN), (x2_in / W_IN, y_in / H_IN), color=color, lw=1.6, ms=15)
    plt.gcf().axes[-1].axis("off")


fig_arrow(3.88, 4.1, 4.35); fig_arrow(7.08, 7.33, 4.35); fig_arrow(10.68, 10.92, 4.35)

S.finish(fig, name="fig3")
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig3_categorization.{ext}", dpi=300, facecolor="white")
print("wrote", HERE / "fig3_categorization.png")
