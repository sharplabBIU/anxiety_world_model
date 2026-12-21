"""S7 (20 Dec 2026): are the signed effects of the sensitivity analysis larger than the noise of one simulation?

../sensitivity.py runs each of its 200 random configurations once, with 300 encounters per condition, and scores a claim
as holding when its signed effect is above zero.  This script asks how much of that is simulation noise, in two ways.

  1. A null comparison.  In every configuration an agent is scored against itself on two independent sets of 300
     encounters (the exposed actions of the normative agent, and the withdrawal of the socially undesirable simulator).
     The range that holds 95% of these differences is the band drawn in Figure S1.
  2. Repeated runs.  Every configuration is run with N_SEEDS independent sets of encounters.  A claim is reliably present
     in a configuration when the mean of its effect lies more than two standard errors above zero.

The configurations are those of ../sensitivity.py (same generator, same order), and the script checks that it reproduces
the saved effects of that script before it does anything else.  Nothing that ../sensitivity.py wrote is changed.

Run after ../sensitivity.py:  python3 rr_sensitivity_noise.py      (about half a minute; writes out/S7_sensitivity_noise.json)
"""
import json, pathlib, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "out"
sys.path.insert(0, str(HERE.parent))
import world_model_sim as wm

N_ENC, N_CONF, N_SEEDS = 300, 200, 20
RANGES = dict(tau_prune=(1.5, 3.0), K=(2, 16), beta=(1.0, 4.0), sigma_r=(1.5, 4.5), r_rebuff=(-8.0, -4.0), r_laughter=(-4.0, -1.5),
              p_reb_impress=(0.20, 0.40), p_reb_withdraw=(0.02, 0.10))                      # as in ../sensitivity.py
SEEDS = [1000 + 17 * j for j in range(N_SEEDS)]; NULL_SHIFT = 104729                        # the second set of encounters of the null comparison


def apply(cfg):                                                                             # as in ../sensitivity.py
    wm.AGENTS["social_prune"]["tau"] = cfg["tau_prune"]; wm.BETA = cfg["beta"]; wm.SIGMA_R = cfg["sigma_r"]
    wm.R_SOCIAL["rebuff"] = cfg["r_rebuff"]; wm.R_SOCIAL["laughter"] = cfg["r_laughter"]
    pi = cfg["p_reb_impress"]; wm.P_SOCIAL["impress"][:] = [(1 - pi) * 0.5, (1 - pi) * 0.5, pi]
    pb = min(pi - 0.05, 0.9); wm.P_SOCIAL["banter"][:] = [(1 - pb) * 0.47, (1 - pb) * 0.53, pb]
    pw = cfg["p_reb_withdraw"]; wm.P_SOCIAL["withdraw"][:] = [0.01, 0.99 - pw, pw]


def claims(cfg, seed):
    """The eight signed effects of ../sensitivity.py on the encounters of one seed, followed by the two null differences."""
    apply(cfg); K = int(round(cfg["K"])); sim = lambda **kw: wm.simulate(n=N_ENC, seed=seed, **kw)
    h, a_, s, p = (sim(agent=x, K=K) for x in wm.KEYS)
    o = [a_["exposed"] - h["exposed"], min(s["withdraw"], p["withdraw"]) - h["withdraw"], s["rebuff_simulated"] - s["rebuff_believed"],
         1.0 - p["impress_represented"]]
    inc_s = sim(agent="social_sim", K=K, bonus=6.0)["exposed"] - s["exposed"]; inc_p = sim(agent="social_prune", K=K, bonus=6.0)["exposed"] - p["exposed"]
    o.append(inc_s - inc_p)
    t_s = sim(agent="social_sim", K=None)["withdraw"] - sim(agent="social_sim", K=1)["withdraw"]
    t_p = sim(agent="social_prune", K=None)["withdraw"] - sim(agent="social_prune", K=1)["withdraw"]
    o += [t_s, t_s - t_p]
    o.append(sim(agent="social_sim", K=None, c=20.0)["withdraw_sd"] - sim(agent="healthy", K=None, c=20.0)["withdraw_sd"])
    h2 = wm.simulate(n=N_ENC, seed=seed + NULL_SHIFT, agent="healthy", K=K); s2 = wm.simulate(n=N_ENC, seed=seed + NULL_SHIFT, agent="social_sim", K=K)
    return o + [h2["exposed"] - h["exposed"], s2["withdraw"] - s["withdraw"]]


def main():
    keep = (dict(wm.AGENTS["social_prune"]), wm.BETA, wm.SIGMA_R, dict(wm.R_SOCIAL), {a: list(v) for a, v in wm.P_SOCIAL.items()})
    rng = np.random.default_rng(7); cfgs = [{k: rng.uniform(*RANGES[k]) for k in RANGES} for _ in range(N_CONF)]
    saved = np.load(HERE.parent / "sensitivity_effects.npy"); names = json.loads((HERE.parent / "sensitivity_summary.json").read_text())["names"]
    once = np.array([claims(c, wm.SEED) for c in cfgs])
    assert np.allclose(once[:, :8].T, saved), "the configurations do not reproduce the saved effects of ../sensitivity.py"
    R = np.array([[claims(c, sd) for c in cfgs] for sd in SEEDS])                           # seeds x configurations x (8 effects + 2 null differences)
    wm.AGENTS["social_prune"].update(keep[0]); wm.BETA, wm.SIGMA_R = keep[1], keep[2]; wm.R_SOCIAL.update(keep[3])
    for a, v in keep[4].items(): wm.P_SOCIAL[a][:] = v
    null = R[:, :, 8:].ravel(); lo, hi = (float(x) for x in np.percentile(null, [2.5, 97.5]))
    res = dict(n_conf=N_CONF, n_enc=N_ENC, n_seeds=N_SEEDS, seeds=SEEDS, null_band=[lo, hi], null_share_positive=float((null > 0).mean()),
               null_sd=float(null.std()), null_n=int(null.size), claims={})
    for i, k in enumerate(names):
        x = R[:, :, i]; m = x.mean(0); sd = x.std(0, ddof=1); se = sd / np.sqrt(N_SEEDS)
        res["claims"][k] = dict(reliably_above=int((m - 2 * se > 0).sum()), not_distinguishable=int(((m - 2 * se <= 0) & (m + 2 * se >= 0)).sum()),
                                reliably_below=int((m + 2 * se < 0).sum()), lowest_mean=float(m.min()), noise_sd_median=float(np.median(sd)),
                                saved_run_above_zero=int((saved[i] > 0).sum()), saved_run_above_band=int((saved[i] > hi).sum()),
                                mean_above_band=int((m > hi).sum()))
    (OUT / "S7_sensitivity_noise.json").write_text(json.dumps(res, indent=1))
    print(f"null comparison: positive in {res['null_share_positive']:.1%} of {res['null_n']} differences; 95% between {lo:+.3f} and {hi:+.3f}")
    for k, v in res["claims"].items():
        print(f"{k[:50]:50s} reliably above 0: {v['reliably_above']:3d}  not distinguishable: {v['not_distinguishable']:3d}  reliably below: {v['reliably_below']:3d}"
              f"  lowest mean {v['lowest_mean']:+.4f}  noise SD {v['noise_sd_median']:.3f}  saved run above band: {v['saved_run_above_band']:3d}")


if __name__ == "__main__":
    main()
