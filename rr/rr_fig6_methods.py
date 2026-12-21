"""Figure 6 of the revised manuscript: Methods to infer trait-anxious world models (Part IV).

Round 72 (14 Dec 2026): the gradient in A (iii) is computed from the elements of the constructed scenarios alone
(schema_recognition.py; see rr_recovery_bayes.py).

  A  Constrained: scenarios organized as subordinate scenarios under superordinate categories; on each trial a
     multi-step decision tree is drawn from an instructed world model chosen by the experimenter, part of it is exposed,
     and the participant fills in one missing quantity (a transition, an intrinsic reward, or an action) by a binary
     choice.  The answer weights the person's own world model against the instructed one by similarity, as in Figure 1,
     panel equation 2, with similarity computed from the semantic content of the scenario (Eq. 4).
  B  Less constrained: open-ended personal queries answered in free text, with a two-level drift-diffusion model of when
     the person stops generating possibilities

Schematic.  The similarities in A use the categorization of Supplementary S3 (round 21: features are normalized
similarities to topics, and a schema's likelihood is a Dirichlet with a profile and a sharpness; schema_features.py): a
scenario is placed m sixths of the way from the profile of the person's schema to that of neutral content (0 to 3 for
social scenarios, 3 to 5 for work, 5 or 6 for health); the alternative c' = 0, the task as instructed, has the neutral
profile and a low prior (.1); narrow (sharpness 400) and broad (sharpness 60) schemas.  The traces in B are simulated with hand-set values.  Not data.
Round 6 (Paul, 25 Nov 2026): Arial, all text black, short labels; the explanations that were written inside the panels
are in the figure note.
Run:  python rr_fig6_methods.py
"""
import pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = pathlib.Path(__file__).resolve().parent
import rr_style as S
S.rc(12)
INK, SLATE = "black", "#7A7A7A"       # INK: text and outlines; SLATE: secondary outlines only
RED, BLUE, GOLD, GREEN = "#C9645A", "#2F5D9E", "#C77F16", "#5B8C5A"
CARD, AFILL, RFILL = "#F4F2EE", "#E4ECF5", "#F6E3E0"
SUPER = {"Social life": "#C9645A", "Work": "#2F7A9E", "Health": "#3E7D4F"}


import schema_features as SF
import schema_recognition as SR
REC = SR.load(0)
FEAT = SF.load()


def bayes_sim(m, theta):
    """Eq. 4 with one task schema and the task as instructed (c' = 0), for a scenario m sixths of the way from the
    schema's profile to that of neutral content; Dirichlet likelihood with sharpness theta (Supplementary S3)."""
    return float(REC["sim_path"](m / 6.0, theta * REC["theta_c"]))      # round 28: theta is a multiple of the fitted sharpness (schema_recognition.py)


def box(ax, x, y, w, h, fc="white", ec=INK, lw=1.1, r=0.16, ls="-", z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p); return p


def arrow(ax, p1, p2, color=INK, lw=1.1, ms=10, z=3, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0, ls=ls))


def T(ax, x, y, s, **kw):
    kw.setdefault("fontsize", 11.5); kw.setdefault("color", INK); kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    return ax.text(x, y, s, **kw)


W_IN, H_IN = 13.5, 9.1
fig = plt.figure(figsize=(W_IN, H_IN))


def panel(y0_in, h_in, letter, title):
    ax = fig.add_axes([0.004, y0_in / H_IN, 0.992, h_in / H_IN]); ax.set_xlim(0, 2 * W_IN * 0.992); ax.set_ylim(0, 2 * h_in); ax.axis("off")
    ax.text(0.05, 2 * h_in - 0.35, letter, fontsize=20, weight="bold", ha="left", va="center")
    ax.text(0.8, 2 * h_in - 0.35, title, fontsize=13.5, weight="bold", ha="left", va="center")
    return ax


# =================================================================================================== A (constrained)
ax = panel(4.45, 4.6, "A", "Constrained design")
TOP = 8.45
# ---------------- (i) the scenario set: subordinate scenarios under superordinate categories; shading = sim_k (broad category)
box(ax, 0.1, 0.15, 8.15, TOP - 0.15, fc="white", ec=SLATE)
LEAVES = {"Social life": ["texting a friend", "party invitation", "joke at dinner", "first date", "meeting new people"],
          "Work": ["giving a talk", "asking for a raise", "performance review", "manager's email", "missed deadline"],
          "Health": ["racing heart", "a new mole", "test results", "lingering cough", "doctor calls"]}
M_OF = {"Social life": [0, 1, 2, 2, 3], "Work": [3, 3, 4, 4, 5], "Health": [5, 6, 6, 6, 6]}   # sixths of the way from the schema's profile to that of neutral content
THETA_SHOW = SR.BROAD
for j, (sup, leaves) in enumerate(LEAVES.items()):
    x0 = 0.35 + j * 2.63
    box(ax, x0, 7.35, 2.45, 0.75, fc=matplotlib.colors.to_rgba(SUPER[sup], 0.22), ec=SUPER[sup], lw=1.4); T(ax, x0 + 1.225, 7.72, sup, fontsize=11.5, weight="bold")
    for k, (leaf, m) in enumerate(zip(leaves, M_OF[sup])):
        y = 6.35 - k * 1.3; s = bayes_sim(m, THETA_SHOW)
        ax.plot([x0 + 1.225, x0 + 1.225], [7.35, y + 0.45], color=SLATE, lw=0.6, zorder=0)
        box(ax, x0, y - 0.45, 2.45, 0.9, fc=matplotlib.colors.to_rgba(RED, 0.05 + 0.5 * s), ec=SUPER[sup], lw=0.8, z=2)
        T(ax, x0 + 1.225, y, leaf, fontsize=9.3, zorder=3)
ax.scatter([0.35 + 0.17], [6.35 + 0.27], marker="*", s=130, color=GOLD, ec="white", lw=0.5, zorder=5)   # the person's own worry prompt

# ---------------- (ii) the example trial: a two-step tree drawn from an instructed world model, part exposed and part hidden
X0 = 8.55
box(ax, X0, 0.15, 10.25, TOP - 0.15, fc="white", ec=SLATE)
cx = X0 + 5.1
def node(x, y, w, txt, fc=CARD, ec=INK, ls="-", fs=10.4, bold=False):
    box(ax, x - w / 2, y - 0.31, w, 0.62, fc=fc, ec=ec, ls=ls, z=2); T(ax, x, y, txt, fontsize=fs, weight="bold" if bold else "normal", zorder=3)
Y1, Y2, Y3, Y4, Y5 = 7.75, 6.8, 5.82, 4.84, 3.82
node(cx, Y1, 3.0, "invited to a party")
node(cx - 2.2, Y2, 1.6, "go", fc=AFILL, ec=BLUE); node(cx + 2.2, Y2, 1.6, "decline", fc=AFILL, ec=BLUE)
arrow(ax, (cx - 0.6, Y1 - 0.31), (cx - 1.9, Y2 + 0.32)); arrow(ax, (cx + 0.6, Y1 - 0.31), (cx + 1.9, Y2 + 0.32))
node(cx - 2.2, Y3, 2.6, "at the party (−2)"); node(cx + 2.2, Y3, 2.6, "at home (0)", ls="--", ec=SLATE)
arrow(ax, (cx - 2.2, Y2 - 0.31), (cx - 2.2, Y3 + 0.32)); arrow(ax, (cx + 2.2, Y2 - 0.31), (cx + 2.2, Y3 + 0.32), color=SLATE, ls="--")
node(cx - 3.3, Y4, 2.0, "tell a joke", fc=AFILL, ec=BLUE); node(cx - 1.1, Y4, 2.0, "stay in corner", fc=AFILL, ec=BLUE)
node(cx + 1.1, Y4, 2.0, "play a game", fc="white", ec=SLATE, ls="--"); node(cx + 3.3, Y4, 2.0, "go online", fc="white", ec=SLATE, ls="--")
for xa in (cx - 3.3, cx - 1.1): arrow(ax, (cx - 2.2, Y3 - 0.31), (xa, Y4 + 0.32))
for xa in (cx + 1.1, cx + 3.3): arrow(ax, (cx + 2.2, Y3 - 0.31), (xa, Y4 + 0.32), color=SLATE, ls="--")
node(cx - 3.3, Y5, 2.0, "laughter (+5)"); node(cx - 1.1, Y5, 2.0, "alone   ?", fc="white", ec=RED, bold=True)
node(cx + 1.1, Y5, 2.0, "OK (+1)", fc="white", ec=SLATE, ls="--"); node(cx + 3.3, Y5, 2.0, "great (+5)", fc="white", ec=SLATE, ls="--")
arrow(ax, (cx - 3.3, Y4 - 0.31), (cx - 3.3, Y5 + 0.32)); arrow(ax, (cx - 1.1, Y4 - 0.31), (cx - 1.1, Y5 + 0.32))
arrow(ax, (cx - 2.95, Y4 - 0.31), (cx - 1.55, Y5 + 0.32), lw=0.8); arrow(ax, (cx - 1.45, Y4 - 0.31), (cx - 2.85, Y5 + 0.32), lw=0.8)
T(ax, cx - 3.57, (Y4 + Y5) / 2, ".7", fontsize=9.8); T(ax, cx - 0.83, (Y4 + Y5) / 2, ".9", fontsize=9.8)
for xa in (cx + 1.1, cx + 3.3): arrow(ax, (xa, Y4 - 0.31), (xa, Y5 + 0.32), color=SLATE, ls="--")
T(ax, cx + 3.62, Y3, "hidden", fontsize=10.0, style="italic", ha="left")
# the three kinds of query, each a binary choice
QUERIES = [("$P$", "After a joke, people\nmost likely …", ("laugh", "go quiet")),
           ("$R$", "Alone at the party,\nI would feel …", ("bad (−5)", "fine (+1)")),
           ("$\\pi$", "At the party,\nI would …", ("tell a\njoke", "text a\nfriend"))]
for q, (head, stem, opts) in enumerate(QUERIES):
    qx = X0 + 0.25 + q * 3.3
    box(ax, qx, 0.4, 3.1, 2.85, fc=CARD, ec=CARD)
    T(ax, qx + 1.55, 2.9, head, fontsize=12, weight="bold")
    T(ax, qx + 1.55, 2.05, stem, fontsize=10.2, style="italic", linespacing=1.2)
    for o, opt in enumerate(opts):
        box(ax, qx + 0.1 + o * 1.47, 0.5, 1.43, 0.9, fc="white", ec=INK, lw=0.8, z=2); T(ax, qx + 0.815 + o * 1.47, 0.95, opt, fontsize=9.8, zorder=3, linespacing=1.05)

# ---------------- (iii) the model and the gradient it implies
X1 = 19.05
box(ax, X1, 7.2, 7.6, TOP - 7.2, fc="#EEF3EA", ec=GREEN)
T(ax, X1 + 3.8, 7.83, "$Q_k(a) = \\sum_c\\, p_i(c\\,|\\,x_k)\\,Q_{k,c}(a)$", fontsize=13.5)   # round 28: values are averaged over the schemas' readings (Figure 1, stages 2 to 5)
ib = ax.inset_axes([(X1 + 1.2) / ax.get_xlim()[1], 0.115, 6.2 / ax.get_xlim()[1], 0.6])
XS = [g * 5.8 + k for g in range(3) for k in range(5)]; MM = [m for sup in LEAVES for m in M_OF[sup]]
for th, col, nm in ((SR.NARROW, BLUE, "narrow"), (SR.BROAD, GOLD, "broad")):
    ys_ = [bayes_sim(m, th) for m in MM]
    for g in range(3):
        ib.plot(XS[5 * g:5 * g + 5], ys_[5 * g:5 * g + 5], color=col, lw=2.0, marker="o", ms=4.2, label=nm if g == 0 else None)
    for g in range(2):
        ib.plot(XS[5 * g + 4:5 * g + 6], ys_[5 * g + 4:5 * g + 6], color=col, lw=1.0, ls=":")
    print(f"A: theta={th}: sim by scenario:", np.round(ys_, 2))
for g, sup in enumerate(LEAVES):
    ib.text(g * 5.8 + 2, -0.07, sup.lower(), fontsize=10.0, ha="center", va="top")
ib.scatter([0], [1.0], marker="*", s=90, color=GOLD, ec="white", lw=0.5, zorder=5)
ib.set_xticks(XS); ib.set_xticklabels([]); ib.tick_params(axis="x", length=2); ib.set_xlim(-0.6, 2 * 5.8 + 4.6)
ib.set_ylim(0, 1.05); ib.set_yticks([0, 0.5, 1])
ib.tick_params(labelsize=9.8, length=2.5); ib.set_ylabel("$\\mathit{sim}_k$", fontsize=11.5, labelpad=2)
for s_ in ("top", "right"): ib.spines[s_].set_visible(False)
ib.legend(frameon=False, fontsize=10.0, loc="upper right", handlelength=1.6, bbox_to_anchor=(1.02, 1.0))

# =================================================================================================== B (less constrained)
ax = panel(0.05, 4.3, "B", "Less constrained design")
TOPB = 7.85
box(ax, 0.1, 0.15, 12.1, TOPB - 0.15, fc="white", ec=SLATE)
for xc, cond, lines in ((3.1, "uncontrollability", ("at a party", "what do I do?", "I feel awkward  …  ?")),
                        (9.2, "uncertainty", ("a peer approaches", "what will they do?", "how will I feel?"))):
    T(ax, xc, 7.3, cond, fontsize=11.5, weight="bold")
    for j, (ln, fc) in enumerate(zip(lines, (CARD, AFILL, RFILL))):
        box(ax, xc - 2.6, 6.15 - j * 0.95, 5.2, 0.75, fc=fc, ec=INK if j < 2 else RED); T(ax, xc, 6.52 - j * 0.95, ln, fontsize=10.8)
T(ax, 0.6, 3.3, "answers", fontsize=11.5, weight="bold", ha="left")
resp = ["“I try not to look lost”", "“I check my phone”", "“I find the host”", "“I ask about their work”"]
for j, r_ in enumerate(resp):
    box(ax, 0.6 + (j % 2) * 5.75, 2.05 - (j // 2) * 0.95, 5.3, 0.75, fc="#E9F1F7", ec=BLUE, lw=0.9)
    T(ax, 3.25 + (j % 2) * 5.75, 2.42 - (j // 2) * 0.95, r_, fontsize=10.6, style="italic")
# the two-level diffusion model, simulated
dt = 0.005; Tmax = 7.0; t = np.arange(0, Tmax, dt); lo_b, hi_b = 1.0, 2.2
for seed in range(400):
    r = np.random.default_rng(seed)
    x = np.cumsum(0.42 * dt + 0.55 * np.sqrt(dt) * r.standard_normal(len(t)))
    c_lo = np.argmax(x >= lo_b) if (x >= lo_b).any() else None; c_hi = np.argmax(x >= hi_b) if (x >= hi_b).any() else None
    if c_lo and c_hi and 2.0 < t[c_lo] < 3.0 and 5.2 < t[c_hi] < 6.3 and x[:c_lo].min() > -0.6:
        break
print("B: seed", seed, "lower-threshold crossing", round(t[c_lo], 2), "s; higher-threshold crossing", round(t[c_hi], 2), "s")
XL = ax.get_xlim()[1]
iu = ax.inset_axes([13.5 / XL, 0.66, 12.9 / XL, 0.2]); ic = ax.inset_axes([13.5 / XL, 0.13, 12.9 / XL, 0.47], sharex=iu)
r1 = np.random.default_rng(11); t_now, ends = 0.0, []
while t_now < t[c_hi]:
    y, tt = 0.0, t_now; ys, ts = [0.0], [t_now]
    while y < 1.0 and tt < t[c_hi]:
        y += 1.1 * dt + 0.45 * np.sqrt(dt) * r1.standard_normal(); tt += dt; ys.append(max(y, -0.4)); ts.append(tt)
    iu.plot(ts, ys, color=BLUE, lw=0.9); ends.append(tt); t_now = tt + 0.15
iu.axhline(1.0, color=BLUE, lw=0.8, ls=":"); iu.set_ylim(-0.45, 1.35); iu.set_yticks([])
iu.text(0.0, 1.14, "level 1: each answer", fontsize=10.6, ha="left", va="bottom", transform=iu.get_yaxis_transform())
plt.setp(iu.get_xticklabels(), visible=False); iu.tick_params(length=0)
for s_ in ("top", "right", "left", "bottom"): iu.spines[s_].set_visible(False)
ic.plot(t[:c_hi + 1], x[:c_hi + 1], color=GOLD, lw=1.4)
ic.axhline(lo_b, color=SLATE, ls="--", lw=1.3); ic.axhline(hi_b, color=RED, ls="--", lw=1.3)
ic.text(6.95, lo_b + 0.07, "lower threshold", fontsize=10.2, ha="right", va="bottom")
ic.text(6.95, hi_b + 0.07, "higher threshold", fontsize=10.2, ha="right", va="bottom")
ic.plot([t[c_lo]] * 2, [-0.65, 3.0], color=SLATE, lw=0.8, ls=":"); ic.plot([t[c_hi]] * 2, [-0.65, 3.0], color=RED, lw=0.8, ls=":")
for e in ends:
    if e <= t[c_hi]: ic.plot([e, e], [-0.95, -0.75], color=BLUE, lw=1.4)
ic.text(6.95, -0.85, "answers", fontsize=10.2, ha="right", va="center")
ic.set_xlim(0, 7.0); ic.set_ylim(-1.0, 3.1); ic.set_yticks([0, 1, 2]); ic.tick_params(labelsize=9.8, length=2.5)
ic.set_xlabel("time (s)", fontsize=10.8, labelpad=1); ic.set_ylabel("uncertainty\nresolved", fontsize=10.8, labelpad=2)
ic.text(0.05, 3.0, "level 2: stopping", fontsize=10.6, ha="left", va="top")
for s_ in ("top", "right"): ic.spines[s_].set_visible(False)

S.finish(fig, name="fig6")
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig6_methods.{ext}", dpi=300, facecolor="white")
print("wrote", HERE / "fig6_methods.png")
