"""Supplementary parameter-recovery study (Table S10, Figure S2).

Round 72 (14 Dec 2026): similarity comes from the elements of a scenario alone (schema_recognition.py).  A constructed
scenario has the form of the party task (one state, four actions, three outcomes), each element a fraction lambda of the
way from a typical element of an instance of the schema to a typical element of a neutral task; theta is the sharpness of
the abstract state, and the sharpness of actions and outcomes keeps its fitted ratio to it.  Earlier version: backup_r71/.

Round 28 (30 Nov 2026): similarity is the posterior of schema_recognition.py (a von Mises-Fisher likelihood on the
embedding, the default schema and "none of my schemas" as alternatives, calibrated scale T), and the prior of the
schema is a fifth person-level parameter.  The four scenarios of the design are constructed a fraction lambda = 0, 1/3,
1/2 and 1 of the way from a typical instance of the schema to a typical task of neutral content (their cosines to the
two prototypes are interpolated; schema_recognition.load()["scenario"]).  Sharpness is sampled log-uniformly from a
quarter of the value fitted to the described instances to twice that value, and the prior uniformly from .3 to .9.
The task representation is the mixture over readings of world_model_sim.py.  The version of rounds 21 to 27 (Dirichlet
over topic shares) is in backup_r27/.

Synthetic participants are generated from the model with random values of the five person-level parameters the
proposed design targets (pruning threshold tau, schema sharpness theta, prior of the schema, confidence kappa, extremity
of the intrinsic reward for a rebuff), tested in a hypothetical schema-matched task: four scenarios x two incentive
levels x two deadlines, 30 choices per cell.  Each is recovered by maximum likelihood on a grid.
Writes out/S10_recovery_bayes.md, out/S10_recovery_bayes.json, out/S10_recovery_bayes_raw.json and figS2_recovery.png.
Run:  python rr_recovery_bayes.py   (a few minutes)
"""
import sys, pathlib
import numpy as np, itertools, json
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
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
HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE.parent))
import world_model_sim as wm
sys.path.insert(0, str(HERE)); import schema_recognition as SR


REC = SR.load(); TH_FIT = REC["theta_c"]             # the sharpness fitted to the described instances of the schema


def bayes_sim(lam, theta, prior=SR.P_C):
    """Posterior probability (Eq. 4 with one schema, the default schema and "none of my schemas") that the constructed
    scenario lam is an instance of the schema with sharpness theta and prior probability prior."""
    return REC["sim_path"](lam, theta, prior)


rng = np.random.default_rng(11)
DIST = [0.0, 1 / 3, 1 / 2, 1.0]; BONUS = [0.0, 3.0]; DEADLINE = [1, None]; TRIALS = 30; N_SUBJ = 200
THETA_RANGE = (0.25 * TH_FIT, 2.0 * TH_FIT); PRIOR_RANGE = (0.3, 0.9)
GRID = dict(tau=np.linspace(1.5, 4.5, 7), theta=np.round(TH_FIT * np.geomspace(0.25, 2.0, 8)), prior=np.array([0.3, 0.5, 0.7, 0.9]), kappa=np.array([5., 15., 45., 135., 320.]), r_rebuff=np.array([-7., -5.75, -4.5, -3.25, -2.]))
CELLS = list(itertools.product(DIST, BONUS, DEADLINE)); N_MC = 300

def policy(tau, theta, prior, kappa, r_rebuff, d, bonus, K, n=N_MC, seed=0, digits=None):
    """Mean choice probabilities for an agent with the socially undesirable schema and the given parameters in one cell."""
    wm.AGENTS["social_sim"]["tau"] = tau; wm.R_SOCIAL["rebuff"] = r_rebuff
    s = float(bayes_sim(d, theta, prior)); s = s if digits is None else round(s, digits)
    key = (tau, s, kappa, r_rebuff, bonus, K, n, seed)
    if digits is not None and key in _memo: return _memo[key]
    r = wm.simulate("social_sim", s=s, bonus=bonus, c=kappa, K=K, n=n, seed=seed); out = np.array([r["policy"][a] for a in wm.ACTIONS])
    if digits is not None: _memo[key] = out
    return out
_memo = {}
R_DEF = dict(wm.R_SOCIAL); TAU_DEF = wm.AGENTS["social_sim"]["tau"]

# --- grid of predicted policies (computed once)
combos = list(itertools.product(*GRID.values()))
P = np.zeros((len(combos), len(CELLS), 4))
for gi, (tau, theta, prior, kappa, rr) in enumerate(combos):
    for ci, (d, b, K) in enumerate(CELLS): P[gi, ci] = policy(tau, theta, prior, kappa, rr, d, b, K, digits=2)      # similarity to two decimals on the grid
P = np.clip(P, 1e-4, 1); P /= P.sum(2, keepdims=True); logP = np.log(P)

# --- synthetic participants
true, rec = [], []
for si in range(N_SUBJ):
    th = dict(tau=rng.uniform(1.5, 4.5), theta=float(np.exp(rng.uniform(np.log(THETA_RANGE[0]), np.log(THETA_RANGE[1])))), prior=float(rng.uniform(*PRIOR_RANGE)), kappa=float(np.exp(rng.uniform(np.log(5), np.log(320)))), r_rebuff=rng.uniform(-7, -2))
    counts = np.zeros((len(CELLS), 4))
    for ci, (d, b, K) in enumerate(CELLS):
        pr = policy(th["tau"], th["theta"], th["prior"], th["kappa"], th["r_rebuff"], d, b, K, n=200, seed=1000 + si)
        counts[ci] = rng.multinomial(TRIALS, pr / pr.sum())
    ll = (logP * counts[None]).sum((1, 2)); best = combos[int(np.argmax(ll))]
    true.append(th); rec.append(dict(zip(GRID, best)))
# for comparison: sharpness when the prior of the schema is known (held at .7 for every participant and in the fit)
keep = np.array([c[1 + 0] is not None and c[2] == 0.7 for c in combos]); sub = [c for c, k in zip(combos, keep) if k]; t_fix, r_fix = [], []
for si in range(N_SUBJ):
    th = dict(tau=rng.uniform(1.5, 4.5), theta=float(np.exp(rng.uniform(np.log(THETA_RANGE[0]), np.log(THETA_RANGE[1])))), prior=0.7, kappa=float(np.exp(rng.uniform(np.log(5), np.log(320)))), r_rebuff=rng.uniform(-7, -2))
    counts = np.zeros((len(CELLS), 4))
    for ci, (d, b, K) in enumerate(CELLS):
        pr = policy(th["tau"], th["theta"], th["prior"], th["kappa"], th["r_rebuff"], d, b, K, n=200, seed=3000 + si); counts[ci] = rng.multinomial(TRIALS, pr / pr.sum())
    ll = (logP[keep] * counts[None]).sum((1, 2)); t_fix.append(np.log(th["theta"])); r_fix.append(np.log(sub[int(np.argmax(ll))][1]))
rho_theta_fixed_prior = float(spearmanr(t_fix, r_fix)[0])
wm.R_SOCIAL.update(R_DEF); wm.AGENTS["social_sim"]["tau"] = TAU_DEF

names = {"tau": "pruning threshold $\\tau$", "theta": "schema sharpness $\\theta$ (log)", "prior": "prior of the schema $p_i(c)$", "kappa": "confidence $\\kappa$ (log)", "r_rebuff": "intrinsic reward of a rebuff $R(\\mathrm{rebuff})$"}
rows = ["| Parameter | Recovery (Spearman $\\rho$, true against recovered) | Median absolute error | Grid |", "|---|---|---|---|"]
fig, axes = plt.subplots(1, 5, figsize=(17.5, 4.1)); stats = {}
json.dump({"true": true, "rec": [{k: float(v) for k, v in r.items()} for r in rec]}, open(OUT / "S10_recovery_bayes_raw.json", "w"))
for ax, k in zip(axes, GRID):
    t = np.array([x[k] for x in true]); r = np.array([x[k] for x in rec])
    if k in ("kappa", "theta"): t, r = np.log(t), np.log(r)
    rho = spearmanr(t, r)[0]; mae = np.median(np.abs(t - r)); stats[k] = (float(rho), float(mae))
    ax.scatter(t, r + rng.uniform(-1, 1, len(r)) * 0.012 * (r.max() - r.min()), s=14, color="#1C3040", alpha=0.45, lw=0); lo, hi = min(t.min(), r.min()), max(t.max(), r.max()); ax.plot([lo, hi], [lo, hi], color="#6E7F8C", lw=1, ls=":")
    ax.set_title(f"{names[k]}\n$\\rho$ = {rho:.2f}", fontsize=9); ax.set_xlabel("true", fontsize=9); ax.set_ylabel("recovered", fontsize=9); ax.tick_params(labelsize=8.5); ax.spines[["top", "right"]].set_visible(False)
    grid = ", ".join(f"{g:g}" for g in GRID[k]); rows.append(f"| {names[k]} | {rho:.2f} | {mae:.2f}{' (log units)' if k in ('kappa', 'theta') else ''} | {grid} |")
# pruner/simulator classification, by the same rule for the true and the recovered parameters: does impressing's anticipated
# punishment under the integrated beliefs at the nearest scenario (lambda = 0, sim = bayes_sim(0, theta)) exceed tau?  This is the
# equivalent of ../recovery.py, whose rule was evaluated at sim = 1, the similarity of the nearest scenario under the exponential.
def a_action(th, s, a="impress"):
    """Anticipated punishment of an action at similarity s: the average over the two readings (the schema with this R(rebuff), and the task as described)."""
    Ac = wm.expected_punishment(np.array(wm.P_SOCIAL[a]), np.array([-3.0, 0.0, th["r_rebuff"]])); A0 = wm.expected_punishment(np.array(wm.P_DEFAULT[a]), wm._vec(wm.R_DEFAULT))
    return float(s * Ac + (1 - s) * A0)
def is_pruner(th): return a_action(th, float(bayes_sim(0.0, th["theta"], th["prior"]))) > th["tau"]
acc = np.mean([is_pruner(t) == is_pruner(r) for t, r in zip(true, rec)])
pct = lambda x: f"{100 * x:.1f}".rstrip("0").rstrip(".") + "%"      # 200 participants: steps of 0.5%, shown exactly
def pruned_set(th):
    """The actions that leave the task model at the nearest scenario (anticipated punishment under the task representation > tau)."""
    s = float(bayes_sim(0.0, th["theta"], th["prior"]))
    return tuple(a for a in wm.ACTIONS if a_action(th, s, a) > th["tau"])
acc_set = np.mean([pruned_set(t) == pruned_set(r) for t, r in zip(true, rec)])
tp = np.array([is_pruner(t) for t in true]); tt = np.array([x["tau"] for x in true]); tr = np.array([x["tau"] for x in rec])
rho_tau_pruners = float(spearmanr(tt[tp], tr[tp])[0])
rows.append(f"| does impressing leave the task model? | classified correctly for {pct(acc)} | | |")
rows.append(f"| which actions leave the task model | the same set for {pct(acc_set)} | | |")
(OUT / "S10_recovery_bayes.md").write_text("\n".join(rows) + "\n")
json.dump({"stats": stats, "statistic": "Spearman", "acc": float(acc), "acc_set": float(acc_set), "rho_tau_pruners": rho_tau_pruners, "rho_theta_fixed_prior": rho_theta_fixed_prior, "n_subj": N_SUBJ, "cells": len(CELLS), "trials": TRIALS,
           "similarity": "posterior of schema_recognition.py: von Mises-Fisher likelihood on the embedding, alternatives the default schema and none of my schemas, calibrated scale T; scenarios constructed between a typical instance of the schema and a typical task of neutral content", "design_lambda": DIST,
           "theta_fitted": TH_FIT, "T": REC["T"], "theta_range": list(THETA_RANGE), "prior_range": list(PRIOR_RANGE), "grid": {k: [float(g) for g in v] for k, v in GRID.items()},
           "sim_by_distance": {f"{th:g}": [float(bayes_sim(d, th)) for d in DIST] for th in GRID["theta"]},
           "sim_by_prior": {f"{pr:g}": [float(bayes_sim(d, TH_FIT, pr)) for d in DIST] for pr in GRID["prior"]},
           "pruner_rule": "anticipated punishment of impressing, averaged over the readings, at the nearest scenario (lambda = 0) > tau; "
                          "applied to the true and to the recovered parameters",
           "pruners_true": int(sum(is_pruner(t) for t in true)), "pruners_recovered": int(sum(is_pruner(r) for r in rec))},
          open(OUT / "S10_recovery_bayes.json", "w"), indent=1)
fig.suptitle(f"Parameter recovery from a hypothetical schema-matched task ({N_SUBJ} synthetic participants; {len(CELLS)} cells × {TRIALS} choices)", fontsize=9.5, x=0.5, ha="center")
fig.tight_layout(); fig.savefig(HERE / "figS2_recovery.png", dpi=250, facecolor="white"); print("\n".join(rows))
