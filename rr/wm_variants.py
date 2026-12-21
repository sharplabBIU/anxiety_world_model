"""
Hierarchical world-model account of domain-specific threat in a one-step
social-event task (Figure 1 of "From task models to world models").

The world model of person i has the four components used in the main text,
Phi_i = (pi_i, R_i, P_i, omega_i):

  P_i      transition beliefs   Pbar^c_a(o) = p(outcome o | action a) in prototypical
           instances of the feared category c, held with confidence kappa_i
           (epistemic uncertainty *within* the beliefs)
  R_i      reward function      R^c(o): what each social outcome is worth to this person
           (laughter as amusement, +3, or as mockery, -3)
  pi_i     policy prior         tau_i: actions whose expected punishment exceeds tau_i are
           pruned from the task model (never considered)
  omega_i  internal strategies  (a) generalization: phi_c (belief category: the situations the beliefs are about) and ell_i
           (generalization width) map a situation onto the beliefs;
           (b) planning by utility-weighted simulation with a sample budget K

Situation k with features x_k; action a; outcome o in {laughter, nod, rebuff}:

  (1) s_k        = exp(-c_i d_k),  d_k = d(x_k, phi_c),  c_i = 1/ell_i   applicability of the beliefs (Shepard)
  (2) Pbar_a(s)  = s Pbar^c_a + (1-s) Pbar^0_a,  R(s) = s R^c + (1-s) R^0
  (3) P_a        ~ Dirichlet(kappa_i * Pbar_a(s)),  R_k(o) ~ Normal(Rbar(s)(o), SIGMA_R^2/kappa_i)
                   subjective uncertainty about BOTH components of the beliefs (confidence kappa_i)
  (4) m_a        = 1[ -sum_o P_a(o) min(R(o),0) <= tau_i ]      pruning (policy prior)
  (5) o_1..o_K   ~ q(o|a) ∝ P_a(o) (|R(o)| + eps)               utility-weighted simulation
      Qhat(a)    = sum_j w_j R(o_j) / sum_j w_j,  w_j = P_a(o_j)/q(o_j|a)   (+ bonus)
  (6) pi(a)      ∝ m_a exp(beta Qhat(a))

Qhat is the self-normalised importance-sampling estimate of Lieder, Griffiths & Hsu
(2018).  With few samples (a decision demanded now) it is biased toward the extreme
outcomes that utility weighting over-samples; as K grows it converges to the
expectation Q(a) = sum_o P_a(o) R(o).  K = None means exact planning.

Pbar^0, R^0 are domain-general defaults (= the healthy agent), so at s = 0 every
agent behaves like the healthy agent.  Pruning depends only on the anticipated
aversive outcomes, so an external bonus for an action cannot un-prune it.
"""
import numpy as np

ACTIONS  = ["impress", "banter", "smalltalk", "withdraw"]
EXPOSED  = ["impress", "banter"]
OUTCOMES = ["laughter", "nod", "rebuff"]

BETA   = 2.0           # softmax inverse temperature
C_T    = 60.0          # default confidence in the beliefs (Dirichlet concentration; its inverse is subjective uncertainty)
EPS    = 0.3           # floor so zero-valued outcomes are still occasionally simulated
SIGMA_R = 3.0          # reward-belief spread at kappa = 1 (one reward unit = |R(rebuff)| for the healthy agent)
K_SIM  = 8             # default sample budget per represented action ("a few seconds to think")
N      = 1000          # encounters (task-model draws) per condition
SEED   = 20260902

# domain-general defaults (= healthy agent): p(laughter, nod, rebuff | a) and R(o)
P_DEFAULT = {"impress":   [0.45, 0.40, 0.15],
             "banter":    [0.50, 0.40, 0.10],
             "smalltalk": [0.25, 0.70, 0.05],
             "withdraw":  [0.05, 0.85, 0.10]}
R_DEFAULT = {"laughter": 3.0, "nod": 0.0, "rebuff": -3.0}

# socially undesirable transition beliefs: engaging is likelier to be rebuffed,
# withdrawing is safe (a safety behaviour)
P_SOCIAL  = {"impress":   [0.35, 0.35, 0.30],
             "banter":    [0.35, 0.40, 0.25],
             "smalltalk": [0.30, 0.55, 0.15],
             "withdraw":  [0.01, 0.97, 0.02]}
# ...and laughter is read as mockery, rebuff as catastrophe
R_SOCIAL  = {"laughter": -3.0, "nod": 0.0, "rebuff": -6.0}

AGENTS = {
    "healthy":      {"label": "Healthy anxiety",                  "P": P_DEFAULT, "R": R_DEFAULT, "tau": 4.0},
    # same transitions as healthy; only the reward function differs: an unremarkable
    # outcome (a polite nod) is a failure
    "achievement":  {"label": "Achievement-sensitive",            "P": P_DEFAULT,
                     "R": {"laughter": 3.0, "nod": -3.0, "rebuff": -3.0}, "tau": 4.0},
    # identical P and R; differ only in the pruning threshold (policy prior)
    "social_sim":   {"label": "Socially undesirable — simulator", "P": P_SOCIAL, "R": R_SOCIAL, "tau": 4.0},
    "social_prune": {"label": "Socially undesirable — pruner",    "P": P_SOCIAL, "R": R_SOCIAL, "tau": 2.0},
}
KEYS = list(AGENTS)


def _vec(R): return np.array([R[o] for o in OUTCOMES])

def blended(agent, s, g=0.0):
    """The content of one reading of the task: the schema's (s = 1) or the task as described (s = 0).  Since round 28 the two
    are not blended; simulate() weights the readings (the argument s is kept for the two end points)."""
    A = AGENTS[agent]
    P0 = {a: (1 - g) * np.array(P_DEFAULT[a]) + g * np.array(P_SOCIAL[a]) for a in ACTIONS}   # RR variant (c)
    R0 = (1 - g) * _vec(R_DEFAULT) + g * _vec(R_SOCIAL)
    P = {a: s * np.array(A["P"][a]) + (1 - s) * P0[a] for a in ACTIONS}
    R = s * _vec(A["R"]) + (1 - s) * R0
    return P, R

def expected_punishment(P_a, R):
    """Anticipated aversive value of an action: -sum_o P(o|a) min(R(o), 0)."""
    return -(P_a * np.minimum(R, 0)).sum(-1)

def uws_estimate(P_a, R, K, rng):
    """R may be a (n, n_outcomes) matrix of per-encounter reward beliefs."""
    """Eq. (5): K utility-weighted samples per encounter, self-normalised importance-
    sampling estimate of the action's value.  Returns (Qhat, sampled outcome indices)."""
    R = np.broadcast_to(R, P_a.shape)
    q = P_a * (np.abs(R) + EPS); q /= q.sum(1, keepdims=True)
    cum = q.cumsum(1); u = rng.random((P_a.shape[0], K, 1))
    idx = (u > cum[:, None, :]).sum(2).clip(0, P_a.shape[1] - 1)
    w = np.take_along_axis(P_a, idx, 1) / np.take_along_axis(q, idx, 1)
    return (w * np.take_along_axis(R, idx, 1)).sum(1) / w.sum(1), idx, q

def simulate(agent, s=1.0, bonus=0.0, c=C_T, K=K_SIM, n=N, seed=SEED, prune_rule="punishment", integrate=False, g=0.0):
    """Monte-Carlo expectations over n encounters.  K = None -> exact planning.

    Round 28 (30 Nov 2026): the task is represented under each reading of it, not under a blend of their contents.  With
    similarity s the schema's content has weight s and the task as described weight 1 - s; an outcome is represented
    together with the reading under which it occurs, so P and R below have one column per (reading, outcome) pair, the
    schema's three outcomes first.  Anticipated punishment and value are then averages over readings, and a simulated
    outcome is sampled together with its reading in proportion to probability times magnitude of value.  At s = 1 and
    at s = 0 there is one reading and every number is what it was (same random stream); the content of the second
    reading at 0 < s < 1 is drawn from a stream of its own."""
    rng = np.random.default_rng(seed); rng0 = np.random.default_rng(seed + 7919)
    tau = AGENTS[agent]["tau"]
    Pc, Rc = blended(agent, 1.0); P0, R0 = blended(agent, 0.0, g)
    comps = [(1.0, P0, R0, rng)] if s <= 0 else [(1.0, Pc, Rc, rng)] if s >= 1 else [(float(s), Pc, Rc, rng), (1.0 - float(s), P0, R0, rng0)]
    Pd = [{a: r.dirichlet(c * Pm[a], size=n) for a in ACTIONS} for _, Pm, _, r in comps]                  # (3) causal knowledge, per reading
    Rd = [Rm + r.normal(0.0, SIGMA_R / np.sqrt(c), size=(n, len(OUTCOMES))) for _, _, Rm, r in comps]     # (3) rewards, per reading
    if integrate:                                                    # RR variant (b)
        Pd = [{a: np.tile(Pm[a], (n, 1)) for a in ACTIONS} for _, Pm, _, _ in comps]; Rd = [np.tile(Rm, (n, 1)) for _, _, Rm, _ in comps]
    P = {a: np.concatenate([w * Pd[i][a] for i, (w, *_) in enumerate(comps)], 1) for a in ACTIONS}       # (2) probability of each (reading, outcome)
    R = np.concatenate(Rd, 1); Rbar = np.concatenate([Rm for _, _, Rm, _ in comps])
    n_out = len(OUTCOMES); marg = lambda X, o: sum(X[:, i * n_out + o] for i in range(len(comps)))        # marginal over readings
    A = np.stack([expected_punishment(P[a], R) for a in ACTIONS], 1)
    if prune_rule == "net":                                          # RR variant (a)
        A = np.stack([-((P[a] * R).sum(1) + (bonus if a in EXPOSED else 0.0)) for a in ACTIONS], 1)
    M = A <= tau                                                                      # (4)
    none = ~M.any(1)                       # the least-punishing action is always available
    M[none, A[none].argmin(1)] = True
    m = {a: M[:, i] for i, a in enumerate(ACTIONS)}
    Qexact = {a: (P[a] * R).sum(1) for a in ACTIONS}
    if K is None:
        Qhat = dict(Qexact); q = {a: P[a] * (np.abs(R) + EPS) for a in ACTIONS}
        q = {a: q[a] / q[a].sum(1, keepdims=True) for a in ACTIONS}
    else:
        Qhat, q = {}, {}
        for a in ACTIONS:
            Qhat[a], _, q[a] = uws_estimate(P[a], R, K, rng)                         # (5)
    Qb = {a: Qhat[a] + (bonus if a in EXPOSED else 0.0) for a in ACTIONS}
    logits = np.stack([np.where(m[a], BETA * Qb[a], -np.inf) for a in ACTIONS], 1)  # (6)
    logits -= logits.max(1, keepdims=True)
    pi = np.exp(logits); pi /= pi.sum(1, keepdims=True)
    painful = Rbar < 0; i_reb = OUTCOMES.index("rebuff")          # outcome classes fixed by the mean reward beliefs
    pol = pi.mean(0); wd = pi[:, ACTIONS.index("withdraw")]
    rep_imp = m["impress"]
    return dict(
        include={a: m[a].mean() for a in ACTIONS},
        policy={a: pol[i] for i, a in enumerate(ACTIONS)},
        withdraw=wd.mean(), withdraw_sd=wd.std(),
        exposed=sum(pol[ACTIONS.index(a)] for a in EXPOSED),
        n_rep=M.sum(1).mean(),
        sim_painful={a: (q[a][m[a]][:, painful].sum(1).mean() if m[a].any() else np.nan) for a in ACTIONS},
        bel_painful={a: (P[a][m[a]][:, painful].sum(1).mean() if m[a].any() else np.nan) for a in ACTIONS},
        rebuff_believed=marg(P["impress"], i_reb).mean(),
        rebuff_simulated=(marg(q["impress"][rep_imp], i_reb).mean() if rep_imp.any() else 0.0),
        impress_represented=rep_imp.mean(),
        q_impress_hat=Qhat["impress"].mean(), q_impress_exact=Qexact["impress"].mean(),
        q_withdraw_hat=Qhat["withdraw"].mean(), q_withdraw_exact=Qexact["withdraw"].mean(),
    )


S_GRID = np.linspace(0, 1, 41)
BONUS  = np.linspace(0, 6, 25)
C_GRID = np.array([5, 10, 20, 40, 80, 160, 320], float)
K_GRID = [1, 2, 4, 8, 16, 32, 64, None]           # None = exact (unlimited time to simulate)

baseline  = {k: simulate(k) for k in KEYS}
gradient  = {k: [simulate(k, s=s) for s in S_GRID] for k in KEYS}
incentive = {k: [simulate(k, bonus=b) for b in BONUS] for k in KEYS}
precision = {k: [simulate(k, c=c, K=None) for c in C_GRID] for k in KEYS}   # exact planning isolates beliefs uncertainty
timing    = {k: [simulate(k, K=K) for K in K_GRID] for k in KEYS}

def prune_onset(agent="social_prune", action="impress"):
    tau = AGENTS[agent]["tau"]
    (Pc, Rc), (P0, R0) = blended(agent, 1.0), blended(agent, 0.0)
    Ac, A0 = expected_punishment(Pc[action], Rc), expected_punishment(P0[action], R0)       # under the schema, and as described
    for s in np.linspace(0, 1, 2001):
        if s * Ac + (1 - s) * A0 >= tau: return s
    return np.nan

def bonus_crossover(agent="social_sim"):
    Pbar, R = blended(agent, 1.0); q = {a: Pbar[a] @ R for a in ACTIONS}
    return max(q[a] for a in ACTIONS if a not in EXPOSED) - q["impress"]

if __name__ == "__main__":
    f = lambda d: {a: round(float(v), 2) for a, v in d.items()}
    for k in KEYS:
        r = baseline[k]
        print(f"\n=== {AGENTS[k]['label']}  (tau = {AGENTS[k]['tau']}, K = {K_SIM}) ===")
        print(" P(a in M):", f(r["include"]))
        print(" policy   :", f(r["policy"]), f" withdraw {r['withdraw']:.2f}  exposed {r['exposed']:.2f}  #rep {r['n_rep']:.2f}")
        print(" painful share  believed:", f(r["bel_painful"]))
        print(" painful share simulated:", f(r["sim_painful"]))
        print(f" rebuff|impress believed {r['rebuff_believed']:.2f} simulated {r['rebuff_simulated']:.2f}  (impress represented {r['impress_represented']:.2f})")
    print("\n--- generalization P(withdraw) at s = 0, .25, .5, .75, 1")
    for k in KEYS: print(f" {k:13s}", [round(float(gradient[k][i]['withdraw']), 2) for i in (0, 10, 20, 30, 40)])
    print("--- incentive P(exposed) at bonus 0, 1.5, 3, 4.5, 6")
    for k in KEYS: print(f" {k:13s}", [round(float(incentive[k][i]['exposed']), 2) for i in (0, 6, 12, 18, 24)])
    print("--- subjective uncertainty (exact planning): SD across encounters of P(withdraw), c =", [int(c) for c in C_GRID])
    for k in KEYS: print(f" {k:13s}", [round(float(r['withdraw_sd']), 3) for r in precision[k]])
    print("--- pruner P(impress in M) vs c:", [round(float(r['impress_represented']), 2) for r in precision['social_prune']])
    print("--- time to simulate, K =", K_GRID)
    for k in KEYS:
        print(f" {k:13s} P(withdraw):", [round(float(r['withdraw']), 2) for r in timing[k]])
        print(f" {'':13s} P(exposed) :", [round(float(r['exposed']), 2) for r in timing[k]])
        print(f" {'':13s} Qhat(impress):", [round(float(r['q_impress_hat']), 2) for r in timing[k]], " exact", round(float(timing[k][-1]['q_impress_exact']), 2))
    print(f"\n prune onset s* = {prune_onset():.2f}   bonus crossover b* = {bonus_crossover():.2f}")
