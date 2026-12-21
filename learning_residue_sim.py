"""
Residue of a planning world model in a learning setting (draft companion to
learning_residue.md).

The world model of domain c, (Pbar_a, kappa), is read as the learner's generative
model.  For an aversive outcome y in {0,1} (Gaussian approximation):

    y_t = m_t + u_{a_t} + e_t      e_t ~ N(0, S)    stochasticity
    m_t = m_{t-1} + h_t            h_t ~ N(0, V)    volatility (change)
    u_a ~ N(0, C)                                   controllability (agency)

with the hyperparameters fixed by the world model, not added to it:

    S = mean_a Pbar_a(1 - Pbar_a)          noise implied by the beliefs
    C = var_a Pbar_a                        how much the actions are believed to matter
    V = S * 4 / (kappa (kappa + 2))         volatility implied by kappa (forgetting reading:
                                            steady-state gain 2/(kappa+2))

A Kalman filter on z = (m, u_1, u_2) splits each prediction error into the shares
attributed to noise, change and agency (they sum to 1 for the chosen action).

Parts
  (a) residue: three profiles in a stationary bandit with no true control
  (a') the same profiles predicting outcomes they do not choose (no agency term),
      with S anchored at the world-model value and V revised from the size of the errors
  (b) consolidation, profile A: the task posterior keeps a false contingency because
      the abandoned action stops being sampled; and naive pairwise credit under a
      lose-shift policy manufactures controllability (regression to the mean)
  (c) consolidation, profile B: a controllability-blind learner whose own policy
      drifts reads its own action effects as volatility, and so infers a low kappa
"""
import numpy as np

SEED = 20261103
N_T = 200          # trials per learning task
N_SUB = 2000       # simulated tasks per profile
BETA = 10.0        # softmax inverse temperature on predicted threat

# world models: Pbar_a(bad) for the actions the domain affords, and kappa
PROFILES = {
    "healthy": {"label": "Healthy",                         "Pbar": [0.25, 0.35], "kappa": 60.0},
    # 'everything bad, I caused it': one action reliably brings it, another avoids it
    "control": {"label": "A: confident control (self-blame)", "Pbar": [0.05, 0.95], "kappa": 160.0},
    # 'nothing I do copes with it': actions alike, task model redrawn each encounter
    "diffuse": {"label": "B: diffuse (try everything)",     "Pbar": [0.40, 0.45], "kappa": 5.0},
}
KEYS = list(PROFILES)


def hyper(Pbar, kappa):
    """World model -> learning hyperparameters (S, V, C) and the level prior."""
    p = np.asarray(Pbar)
    S = float((p * (1 - p)).mean())
    C = float(p.var())
    V = S * 4.0 / (kappa * (kappa + 2.0))
    return S, V, C, float(p.mean()), S / (kappa + 1.0)


def run_bandit(key, p_true=(0.3, 0.3), n_t=N_T, n=N_SUB, seed=SEED):
    """Part (a): Kalman learner with world-model hyperparameters, softmax avoidance."""
    rng = np.random.default_rng(seed)
    S, V, C, m0, Pm0 = hyper(**{k: PROFILES[key][k] for k in ("Pbar", "kappa")})
    p_true = np.asarray(p_true)
    z = np.tile([m0, 0.0, 0.0], (n, 1))
    Sig = np.tile(np.diag([Pm0, C, C]), (n, 1, 1))
    Q = np.diag([V, 0.0, 0.0])
    acts = np.empty((n, n_t), int); ys = np.empty((n, n_t)); shares = np.empty((n, n_t, 3))
    threat = np.empty((n, n_t))
    for t in range(n_t):
        Sig = Sig + Q
        pred = z[:, [0]] + z[:, 1:]                                   # predicted threat per action
        logits = -BETA * pred; logits -= logits.max(1, keepdims=True)
        pa = np.exp(logits); pa /= pa.sum(1, keepdims=True)
        a = (rng.random(n) > pa[:, 0]).astype(int)
        y = (rng.random(n) < p_true[a]).astype(float)
        H = np.zeros((n, 3)); H[:, 0] = 1.0; H[np.arange(n), 1 + a] = 1.0
        SH = np.einsum("nij,nj->ni", Sig, H)
        denom = np.einsum("ni,ni->n", H, SH) + S
        K = SH / denom[:, None]
        delta = y - np.einsum("ni,ni->n", H, z)
        z = z + K * delta[:, None]
        Sig = Sig - np.einsum("ni,nj->nij", K, SH)
        shares[:, t] = np.stack([S / denom, K[:, 0], K[np.arange(n), 1 + a]], 1)  # noise, change, agency
        acts[:, t] = a; ys[:, t] = y
        threat[:, t] = z[:, 0] + z[:, 1:].mean(1)
    return dict(acts=acts, ys=ys, shares=shares, threat=threat, z=z)


def switch_rates(acts, ys):
    sw = acts[:, 1:] != acts[:, :-1]; bad = ys[:, :-1] == 1
    return sw[bad].mean(), sw[~bad].mean()


def naive_pairwise(acts, ys):
    """Part (b): lag-1 semivariances split by whether the action was repeated.
    S_hat = same-action semivariance; C_hat = extra semivariance across an action change."""
    d2 = 0.5 * (ys[:, 1:] - ys[:, :-1]) ** 2
    same = acts[:, 1:] == acts[:, :-1]
    S_hat = d2[same].mean(); C_hat = d2[~same].mean() - S_hat
    return S_hat, C_hat


def run_observational(key, p_true=0.3, n_t=300, n=N_SUB, eta=0.02, seed=SEED):
    """Part (a'): local-level learner, S anchored, V raised whenever errors exceed
    what (V, S) predict and lowered otherwise.  Returns the mean gain per trial."""
    rng = np.random.default_rng(seed)
    S, V, C, m0, Pm0 = hyper(**{k: PROFILES[key][k] for k in ("Pbar", "kappa")})
    m = np.full(n, m0); P = np.full(n, Pm0); Vt = np.full(n, V); gain = np.empty(n_t)
    for t in range(n_t):
        P = P + Vt
        y = (rng.random(n) < p_true).astype(float)
        d = y - m; K = P / (P + S); m = m + K * d
        Vt = np.maximum(Vt + eta * (d ** 2 - (P + S)) * K, 0.0)
        P = (1 - K) * P; gain[t] = K.mean()
    return gain


def lockin(r, start=20):
    """Share of trials after `start` spent on the action believed riskier at the end."""
    worse = np.where(r["z"][:, 1] > r["z"][:, 2], 0, 1)
    return (r["acts"][:, start:] == worse[:, None]).mean()


def strict_lose_shift(p=0.3, n_t=N_T, n=N_SUB, seed=SEED):
    """Data from a pure lose-shift policy in a world with no control."""
    rng = np.random.default_rng(seed)
    acts = np.zeros((n, n_t), int); ys = np.zeros((n, n_t))
    for t in range(n_t):
        if t: acts[:, t] = np.where(ys[:, t - 1] == 1, 1 - acts[:, t - 1], acts[:, t - 1])
        ys[:, t] = rng.random(n) < p
    return acts, ys


def kappa_from_q(q):
    return -1.0 + np.sqrt(1.0 + 4.0 / q) if q > 0 else np.inf


def aliasing(kappa_policy, p_true=(0.2, 0.5), n_t=400, n=N_SUB, lags=range(1, 9), seed=SEED):
    """Part (c): the policy drifts as the diffuse task model does (AR(1) preference
    with gain 2/(kappa+2), independent of outcomes: 'try everything').  The world
    is stationary but the actions differ (C* > 0).  A learner that believes actions
    don't matter pools across them; one that conditions on the action does not."""
    rng = np.random.default_rng(seed)
    alpha = 2.0 / (kappa_policy + 2.0)
    x = np.zeros(n); acts = np.empty((n, n_t), int)
    for t in range(n_t):
        x = (1 - alpha) * x + alpha * rng.standard_normal(n)
        acts[:, t] = (x > 0).astype(int)
    ys = (rng.random((n, n_t)) < np.asarray(p_true)[acts]).astype(float)
    pooled, cond = [], []
    for L in lags:
        d2 = 0.5 * (ys[:, L:] - ys[:, :-L]) ** 2
        same = acts[:, L:] == acts[:, :-L]
        pooled.append(d2.mean()); cond.append(d2[same].mean())
    L = np.array(list(lags), float)
    out = {}
    for name, g in (("blind", pooled), ("aware", cond)):
        slope, icpt = np.polyfit(L, g, 1)           # semivariance = S + L V / 2
        S_hat, V_hat = icpt, 2 * slope
        out[name] = dict(S=S_hat, V=V_hat, kappa=kappa_from_q(V_hat / S_hat), gamma=np.array(g))
    out["switch"] = (acts[:, 1:] != acts[:, :-1]).mean()
    return out


if __name__ == "__main__":
    print("World model -> learning hyperparameters")
    for k in KEYS:
        S, V, C, m0, Pm0 = hyper(PROFILES[k]["Pbar"], PROFILES[k]["kappa"])
        print(f" {PROFILES[k]['label']:36s} S={S:.3f}  C/S={C/S:7.3f}  V/S={V/S:.4f}")

    print("\n(a) Residue: stationary bandit, p(bad)=.3 for both actions (no true control)")
    res = {k: run_bandit(k) for k in KEYS}
    for k in KEYS:
        r = res[k]; ls, ws = switch_rates(r["acts"], r["ys"])
        sh = r["shares"]
        early, late = sh[:, :10].mean((0, 1)), sh[:, -50:].mean((0, 1))
        sd = r["threat"][:, 100:].std(1).mean()
        print(f" {PROFILES[k]['label']:36s} lose-shift {ls:.2f}  win-shift {ws:.2f}  "
              f"shares[noise,change,agency] early {np.round(early, 2)} late {np.round(late, 2)}  "
              f"SD threat {sd:.3f}")
        els, ews = switch_rates(r["acts"][:, :15], r["ys"][:, :15])
        print(f" {'':36s} first 15 trials: lose-shift {els:.2f}  win-shift {ews:.2f}")

    print("\n(a') Observational: predict p(bad)=.3, S anchored, V revised; mean gain (learning rate)")
    for k in KEYS:
        g = run_observational(k)
        print(f" {PROFILES[k]['label']:36s} trials 1-10 {g[:10].mean():.3f}  51-100 {g[50:100].mean():.3f}  251-300 {g[250:].mean():.3f}")

    print("\n(b) Consolidation A: what the task returns to the world model (true difference between actions = 0)")
    for k in KEYS:
        r = res[k]
        print(f" {PROFILES[k]['label']:36s} believed |u1-u2| at end {np.abs(r['z'][:, 1] - r['z'][:, 2]).mean():.3f}"
              f"   trials 21-200 on the abandoned action {lockin(r):.2f}")
    p = 0.3; S_hat, C_hat = naive_pairwise(*strict_lose_shift(p))
    print(f" strict lose-shift, naive pairwise credit: S_hat {S_hat:.3f} (true {p*(1-p):.3f})  C_hat {C_hat:+.3f} (true 0)"
          f"  C/S {C_hat/S_hat:.2f} (analytic (1-2p)/p = {(1-2*p)/p:.2f})")

    print("\n(c) Consolidation B: drifting policy, stationary world with real control (p = .2 vs .5)")
    for kp in (5.0, 20.0, 60.0):
        o = aliasing(kp)
        print(f" policy kappa {kp:4.0f} (switch rate {o['switch']:.2f}):"
              f"  action-blind V/S {o['blind']['V']/o['blind']['S']:.4f} -> kappa_hat {o['blind']['kappa']:6.1f}"
              f" | action-aware V/S {o['aware']['V']/o['aware']['S']:+.4f} -> kappa_hat {o['aware']['kappa']:6.1f}")
