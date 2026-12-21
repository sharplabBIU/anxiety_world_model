"""Supplementary sensitivity analysis: do the qualitative claims of the main text survive
changes to the hand-set parameters?  Random joint perturbations of the key parameters
(seeded), each claim scored as a signed effect; reports the fraction of configurations
in which each claim holds and writes figS1_sensitivity.png + sensitivity_table.md."""
import numpy as np, importlib, json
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
import world_model_sim as wm

N_ENC = 300; N_CONF = 200; rng = np.random.default_rng(7)
P_SOC_DEFAULT = {a: list(v) for a, v in wm.P_SOCIAL.items()}; R_SOC_DEFAULT = dict(wm.R_SOCIAL)
BASE = dict(tau_prune=2.0, K=8, beta=2.0, sigma_r=3.0, r_rebuff=-6.0, r_laughter=-3.0, p_reb_impress=0.30, p_reb_withdraw=0.02)
RANGES = dict(tau_prune=(1.5, 3.0), K=(2, 16), beta=(1.0, 4.0), sigma_r=(1.5, 4.5), r_rebuff=(-8.0, -4.0), r_laughter=(-4.0, -1.5), p_reb_impress=(0.20, 0.40), p_reb_withdraw=(0.02, 0.10))

def apply(cfg):
    wm.AGENTS["social_prune"]["tau"] = cfg["tau_prune"]; wm.BETA = cfg["beta"]; wm.SIGMA_R = cfg["sigma_r"]
    wm.R_SOCIAL["rebuff"] = cfg["r_rebuff"]; wm.R_SOCIAL["laughter"] = cfg["r_laughter"]
    pi = cfg["p_reb_impress"]; wm.P_SOCIAL["impress"][:] = [(1 - pi) * 0.5, (1 - pi) * 0.5, pi]
    pb = min(pi - 0.05, 0.9); wm.P_SOCIAL["banter"][:] = [(1 - pb) * 0.47, (1 - pb) * 0.53, pb]
    pw = cfg["p_reb_withdraw"]; wm.P_SOCIAL["withdraw"][:] = [0.01, 0.99 - pw, pw]      # round 23: the safety behaviour also covers laughter (.2 x .05)

def claims(cfg):
    apply(cfg); K = int(round(cfg["K"])); sim = lambda **kw: wm.simulate(n=N_ENC, **kw)
    h, a_, s, p = (sim(agent=x, K=K) for x in wm.KEYS)
    out = {}
    out["achievement over-engages ($R$ alone)"] = a_["exposed"] - h["exposed"]
    out["social agents withdraw more than healthy"] = min(s["withdraw"], p["withdraw"]) - h["withdraw"]
    out["simulator over-simulates the rebuff"] = s["rebuff_simulated"] - s["rebuff_believed"]
    out["pruner excludes impressing at $\\mathit{sim}$ = 1"] = 1.0 - p["impress_represented"]
    inc_s = sim(agent="social_sim", K=K, bonus=6.0)["exposed"] - s["exposed"]; inc_p = sim(agent="social_prune", K=K, bonus=6.0)["exposed"] - p["exposed"]
    out["incentive moves simulator more than pruner"] = inc_s - inc_p
    t_s = sim(agent="social_sim", K=None)["withdraw"] - sim(agent="social_sim", K=1)["withdraw"]
    t_p = sim(agent="social_prune", K=None)["withdraw"] - sim(agent="social_prune", K=1)["withdraw"]
    out["time pressure erodes simulator avoidance"] = t_s
    out["time pressure erodes simulator more than pruner"] = t_s - t_p
    e_s = sim(agent="social_sim", K=None, c=20.0)["withdraw_sd"]; e_h = sim(agent="healthy", K=None, c=20.0)["withdraw_sd"]
    out["anxious beliefs more variable across encounters"] = e_s - e_h
    return out

results = {}; cfgs = []
for i in range(N_CONF):
    cfg = {k: (rng.uniform(*RANGES[k])) for k in RANGES}; cfgs.append(cfg)
    for k, v in claims(cfg).items(): results.setdefault(k, []).append(v)
apply(BASE)  # restore defaults
for a, v in P_SOC_DEFAULT.items(): wm.P_SOCIAL[a][:] = v
wm.R_SOCIAL.update(R_SOC_DEFAULT); wm.AGENTS["social_prune"]["tau"] = 2.0; wm.BETA = 2.0; wm.SIGMA_R = 3.0

names = list(results); M = np.array([results[k] for k in names])
frac = (M > 0).mean(1)
# which parameter best predicts failure of each claim (Spearman-ish via rank correlation with the effect)
X = np.array([[c[k] for k in RANGES] for c in cfgs])
def rankcorr(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y)); return np.corrcoef(rx, ry)[0, 1]
driver = []
for row in M:
    cors = [rankcorr(X[:, j], row) for j in range(X.shape[1])]; j = int(np.argmax(np.abs(cors)))
    driver.append(f"{list(RANGES)[j]} ({cors[j]:+.2f})")
lines = ["| Claim | Effect at defaults | Holds in random configurations | Parameter most associated with the effect (rank r) |", "|---|---|---|---|"]
base_effects = claims(dict(BASE))
for a, v in P_SOC_DEFAULT.items(): wm.P_SOCIAL[a][:] = v
wm.R_SOCIAL.update(R_SOC_DEFAULT); wm.AGENTS["social_prune"]["tau"] = 2.0; wm.BETA = 2.0; wm.SIGMA_R = 3.0
for k, f, d in zip(names, frac, driver):
    lines.append(f"| {k} | {base_effects[k]:+.2f} | {f:.0%} | {d} |")
open("sensitivity_table.md", "w").write("\n".join(lines) + "\n")
json.dump({"names": names, "frac": frac.tolist(), "ranges": RANGES, "n_conf": N_CONF}, open("sensitivity_summary.json", "w"), indent=1)
np.save("sensitivity_effects.npy", M)
import textwrap
fig, ax = plt.subplots(figsize=(12.5, 5.6))
for i, k in enumerate(names):
    y = M[i]; xj = i + rng.uniform(-0.22, 0.22, size=len(y))
    ax.scatter(xj, y, s=9, color="#C9645A" if frac[i] < 0.95 else "#1C3040", alpha=0.45, lw=0)
    ax.text(i, 1.04, f"{frac[i]:.0%}", ha="center", va="bottom", fontsize=9, color="#1C3040")
ax.axhline(0, color="#6E7F8C", lw=1); ax.set_ylim(-0.06, 1.13); ax.set_xlim(-0.6, len(names) - 0.4)
ax.set_xticks(range(len(names))); ax.set_xticklabels(["\n".join(textwrap.wrap(k.replace(" ($R$ alone)", ""), 19)) for k in names], fontsize=8.5)
ax.tick_params(axis="y", labelsize=9); ax.set_ylabel("signed effect (probability units)", fontsize=9.5)
ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig("figS1_sensitivity.png", dpi=250, facecolor="white")
print("\n".join(lines))
