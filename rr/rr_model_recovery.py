"""Supplementary S16 (revision): can the proposed design tell the world-model account from a similarity-blind one?

Round 72 (14 Dec 2026): similarity comes from the elements of a scenario alone (schema_recognition.py); see the note in
rr_recovery_bayes.py.  Earlier version: backup_r71/.

Same hypothetical schema-matched task as Supplementary S10: four scenarios constructed a fraction lambda = 0, 1/3, 1/2
and 1 of the way from a typical instance of the elicited task schema to a typical task of neutral content x two
incentive levels x two deadlines, 30 choices per cell.  Two generating models:

  World-model account     sim_k = p(c | x_k), the posterior of Supplementary S3 step (1) (schema_recognition.py, round 28:
                          a von Mises-Fisher likelihood on the embedding with sharpness theta, the default schema and
                          "none of my schemas" as alternatives, calibrated scale T)   (parameters tau, theta, kappa, R(rebuff))
  Similarity-blind        sim_k = s0 in every scenario: the anxious schema is expressed to the same degree whatever
                          the task (parameters tau, s0, kappa, R(rebuff))

Both models are fitted to every synthetic participant by maximum likelihood on a grid and compared by likelihood
(they have the same number of parameters).  A sweep over theta asks how broad the schema can be before the two
accounts stop being distinguishable, with and without a scenario of neutral content (lambda = 0, 1/6, 1/3, 1/2).
The version of rounds 21 to 27 (Dirichlet over topic shares) is in backup_r27/.  Writes out/S16_model_recovery.{md,json}.
Run:  python rr_model_recovery.py   (a few minutes)
"""
import sys, json, itertools, pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import wm_variants as V
import schema_recognition as SR
REC = SR.load(); TH_FIT = REC["theta_c"]      # the sharpness fitted to the described instances of the schema

OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(12)
DIST = [0.0, 1 / 3, 1 / 2, 1.0]; BONUS = [0.0, 3.0]; DEADLINE = [1, None]; TRIALS = 30; N_SUBJ = 200; N_MC = 300
CELLS = list(itertools.product(DIST, BONUS, DEADLINE))
DIST_NN = [0.0, 1 / 6, 1 / 3, 1 / 2]; CELLS_NN = list(itertools.product(DIST_NN, BONUS, DEADLINE))   # no scenario of neutral content
TAU = np.linspace(1.5, 4.5, 7); KAPPA = np.array([5., 15., 45., 135., 320.]); RREB = np.array([-7., -5.75, -4.5, -3.25, -2.])
THETA = np.round(TH_FIT * np.geomspace(0.2, 2.0, 9)); S0 = np.array([0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00])
R_DEF = dict(V.R_SOCIAL); TAU_DEF = V.AGENTS["social_sim"]["tau"]


def policy(tau, sim, kappa, r_rebuff, bonus, K, n=N_MC, seed=0):
    V.AGENTS["social_sim"]["tau"] = tau; V.R_SOCIAL["rebuff"] = r_rebuff
    r = V.simulate("social_sim", s=float(sim), bonus=bonus, c=kappa, K=K, n=n, seed=seed)
    return np.array([r["policy"][a] for a in V.ACTIONS])


def grid_predictions(sim_of_cell, third, cells=CELLS):
    """log choice probabilities for every grid point; sim_of_cell(x, d) gives the similarity in a cell."""
    combos = list(itertools.product(TAU, third, KAPPA, RREB)); cache = {}
    P = np.zeros((len(combos), len(cells), 4))
    for gi, (tau, x, kappa, rr) in enumerate(combos):
        for ci, (d, b, K) in enumerate(cells):
            key = (tau, round(float(sim_of_cell(x, d)), 6), kappa, rr, b, K)
            if key not in cache: cache[key] = policy(tau, key[1], kappa, rr, b, K)
            P[gi, ci] = cache[key]
    P = np.clip(P, 1e-4, 1); P /= P.sum(2, keepdims=True)
    return combos, np.log(P)


def bayes_sim(lam, theta):
    """Posterior probability (Eq. 4 with one schema, the default schema and "none of my schemas") that the constructed
    scenario lam is an instance of the schema with sharpness theta (prior of the schema .8)."""
    return REC["sim_path"](lam, theta)


wm_sim = lambda theta, d: bayes_sim(d, theta)
dg_sim = lambda s0, d: s0
combos_wm, logP_wm = grid_predictions(wm_sim, THETA)
combos_dg, logP_dg = grid_predictions(dg_sim, S0)


def synth(model, si, theta=None, cells=CELLS):
    th = dict(tau=rng.uniform(1.5, 4.5), kappa=float(np.exp(rng.uniform(np.log(5), np.log(320)))), r_rebuff=rng.uniform(-7, -2))
    if model == "wm": th["theta"] = float(np.exp(rng.uniform(np.log(0.25 * TH_FIT), np.log(2.0 * TH_FIT)))) if theta is None else theta
    else: th["s0"] = rng.uniform(0.10, 1.0)
    counts = np.zeros((len(cells), 4))
    for ci, (d, b, K) in enumerate(cells):
        sim = wm_sim(th["theta"], d) if model == "wm" else th["s0"]
        pr = policy(th["tau"], sim, th["kappa"], th["r_rebuff"], b, K, n=200, seed=1000 + si)
        counts[ci] = rng.multinomial(TRIALS, pr / pr.sum())
    return th, counts


res = {"wm": [], "dg": []}
for model in ("wm", "dg"):
    for si in range(N_SUBJ):
        th, counts = synth(model, si)
        ll_wm = (logP_wm * counts[None]).sum((1, 2)); ll_dg = (logP_dg * counts[None]).sum((1, 2))
        res[model].append(dict(true=th, ll_wm=float(ll_wm.max()), ll_dg=float(ll_dg.max()),
                               best_wm=[float(v) for v in combos_wm[int(ll_wm.argmax())]], best_dg=[float(v) for v in combos_dg[int(ll_dg.argmax())]]))
# boundary: how broad can the category be before the two accounts stop being distinguishable?
THETA_SWEEP = [float(round(TH_FIT * f)) for f in (2.0, 1.4, 1.0, 0.7, 0.5, 0.35, 0.25)]; sweep = []      # from narrow to broad
for theta in THETA_SWEEP:
    d = []
    for si in range(100):
        th, counts = synth("wm", 5000 + si, theta=theta)
        d.append(float((logP_wm * counts[None]).sum((1, 2)).max() - (logP_dg * counts[None]).sum((1, 2)).max()))
    d = np.array(d); sweep.append((theta, float((d > 0).mean()), float(np.median(d)), float(bayes_sim(DIST[-1], theta)), float(bayes_sim(0.0, theta))))
# the same sweep in a design without a scenario of neutral content (lambda = 0, 1/6, 1/3, 1/2)
combos_wm_nn, logP_wm_nn = grid_predictions(wm_sim, THETA, CELLS_NN)
combos_dg_nn, logP_dg_nn = grid_predictions(dg_sim, S0, CELLS_NN); sweep_nn = []
for theta in THETA_SWEEP:
    d = []
    for si in range(100):
        th, counts = synth("wm", 7000 + si, theta=theta, cells=CELLS_NN)
        d.append(float((logP_wm_nn * counts[None]).sum((1, 2)).max() - (logP_dg_nn * counts[None]).sum((1, 2)).max()))
    d = np.array(d); sweep_nn.append((theta, float((d > 0).mean()), float(np.median(d)), float(bayes_sim(DIST_NN[-1], theta)), float(bayes_sim(0.0, theta))))
V.R_SOCIAL.update(R_DEF); V.AGENTS["social_sim"]["tau"] = TAU_DEF

conf = {m: float(np.mean([r["ll_wm"] > r["ll_dg"] for r in res[m]])) for m in res}        # share classified as world-model
dll = {m: np.array([r["ll_wm"] - r["ll_dg"] for r in res[m]]) for m in res}
lines = ["| Generating model | Classified as world-model | Classified as similarity-blind | Median log-likelihood difference (world-model − similarity-blind) |", "|---|---|---|---|",
         f"| World-model ($\\mathit{{sim}}_k = p_i(c \\mid x_k)$) | {conf['wm']:.1%} | {1 - conf['wm']:.1%} | {np.median(dll['wm']):+.1f} |",
         f"| Similarity-blind ($\\mathit{{sim}}_k = s_0$) | {conf['dg']:.1%} | {1 - conf['dg']:.1%} | {np.median(dll['dg']):+.1f} |"]
# which world-model participants are misclassified?
theta_true = np.array([r["true"]["theta"] for r in res["wm"]]); wrong = np.array([r["ll_wm"] <= r["ll_dg"] for r in res["wm"]])
s0_true = np.array([r["true"]["s0"] for r in res["dg"]]); wrong_dg = np.array([r["ll_wm"] > r["ll_dg"] for r in res["dg"]])
note = (f"\nMisclassified world-model participants: {int(wrong.sum())} of {N_SUBJ}. Misclassified similarity-blind participants: {int(wrong_dg.sum())} of {N_SUBJ}"
        + (f" (their median true s0 is {np.median(s0_true[wrong_dg]):.2f}; all participants: {np.median(s0_true):.2f})." if wrong_dg.any() else "."))
note += "\n\n| True schema sharpness $\\theta$ | Similarity at the nearest scenario ($\\lambda$ = 0) | Similarity at the neutral scenario ($\\lambda$ = 1) | Classified as world-model | Median log-likelihood difference | Without a neutral scenario: similarity at the farthest ($\\lambda$ = 1/2) | Without: classified as world-model | Without: median log-likelihood difference |\n|---|---|---|---|---|---|---|---|\n"
note += "\n".join(f"| {e:g} | {s0:.2f} | {sm:.2f} | {sh:.0%} | {md:+.1f} | {b[3]:.2f} | {b[1]:.0%} | {b[2]:+.1f} |" for (e, sh, md, sm, s0), b in zip(sweep, sweep_nn))
txt = "\n".join(lines) + "\n" + note + "\n"
(OUT / "S16_model_recovery.md").write_text(txt)
json.dump(dict(confusion=conf, median_dll={m: float(np.median(v)) for m, v in dll.items()}, n_subj=N_SUBJ,
               misclassified_wm=int(wrong.sum()), misclassified_dg=int(wrong_dg.sum()), theta_sweep=sweep, theta_sweep_no_neutral=sweep_nn,
               design_lambda=DIST, design_lambda_no_neutral=DIST_NN, theta_fitted=TH_FIT, T=REC["T"], prior_c=SR.P_C,
               median_s0_misclassified_dg=(float(np.median(s0_true[wrong_dg])) if wrong_dg.any() else None), median_s0_dg=float(np.median(s0_true)),
               true_theta_misclassified_wm=[float(x) for x in theta_true[wrong]], theta_grid=[float(x) for x in THETA], theta_range=[0.25 * TH_FIT, 2.0 * TH_FIT],
               s0_misclassified_dg=sorted(float(x) for x in s0_true[wrong_dg]),
               best_wm_theta_misclassified_dg=[r["best_wm"][1] for r, w in zip(res["dg"], wrong_dg) if w]),
          open(OUT / "S16_model_recovery.json", "w"), indent=1)
print(txt)
