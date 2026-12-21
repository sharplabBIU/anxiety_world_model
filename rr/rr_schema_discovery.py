"""Supplementary Methods S16, "Inferring which schemas a person holds": which schemas does a person hold, given their
worry prompts?  (Round 89, Paul, 16 Dec 2026.)

This is a MEASUREMENT model of the experimenter, and it is deliberately not the model of Section II.2 of the main text.
Eq. 4 describes how a person applies schemas that they already hold to a new task.  The step before that, finding the
schemas from a series of worry prompts, is done here by a clustering model whose latent clusters have to explain two
kinds of data: the texts of the prompts and the person's judgments of which prompts are alike.

  prompts      the 17 situations described for the four anxious schemas of S13 (social evaluation, bodily catastrophe,
               illness, reminders of a trauma), each as one text, embedded as a whole (schema_features.EXEMPLARS)
  latent       a partition z of the prompts into schemas; the number of schemas is not given (Chinese restaurant
               process, concentration ALPHA)
  texts        the embeddings of the prompts of one schema scatter around a common direction (a mixture of von
               Mises-Fisher distributions, Banerjee et al., 2005; the direction is integrated out, the concentration
               kappa is inferred).  Because the dimensions of an embedding are not independent, the log likelihood of
               the texts is divided by a constant tau, the weight of the wording.  tau is set for the sample, as the
               value under which judgments held out from fitting are predicted best (it is not the scale T of S3)
  judgments    on each trial the person sees one prompt (the target) and two others and says which of the two is more
               like the target.  P(choose a) = logistic(beta [same(t, a) - same(t, b)] + gamma [cos(t, a) - cos(t, b)]):
               beta is how strongly sharing a schema decides the judgment, gamma how strongly the wording does
  inference    Gibbs sampling of z (one prompt at a time, plus proposals to merge two schemas, to split one around two
               of its prompts, or to jump between the cuts of a hierarchical clustering of the texts), with beta, gamma
               and kappa summed out on grids under flat priors

Simulated people hold one of three sets of schemas over the same 17 prompts: four narrower schemas; three schemas, of
which one is a general schema of physiological anxiety (bodily catastrophe and illness together; S12); one general
schema.  Their judgments are generated with BETA_TRUE and GAMMA_TRUE.  For each person the model is fitted to 0, 20, 40,
80 or 160 trials (0: the texts alone), and it is scored by whether the set of schemas is recovered and by how well it
predicts 200 judgments that were not used for fitting.  The trials are chosen in two ways: at random, or adaptively, in
blocks of BATCH: after each block the model is fitted and the next block consists of the triplets whose answer would
tell most about the partition (the mutual information between the answer and the posterior samples).

    python3 rr_schema_discovery.py            (sets tau, then writes out/S16_schema_discovery.json)
    python3 rr_schema_discovery.py --check    (a small run that compares two starting points of the sampler)
"""
import sys, json, pathlib, itertools, time
import numpy as np
from scipy.special import expit, logsumexp
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

ANXIOUS = ["social evaluation", "bodily catastrophe", "illness", "reminders of a trauma"]
SETS = {"narrow": [0, 1, 2, 3], "physiological": [0, 1, 1, 2], "single": [0, 0, 0, 0]}      # the schema of each of the four groups of prompts
SET_LABEL = {"narrow": "four narrower schemas", "physiological": "a general schema of physiological anxiety", "single": "one general schema"}
TRIALS = [0, 20, 40, 80, 160]
BETA_TRUE, GAMMA_TRUE = 3.0, 4.0
BETA_NOISY = 1.5                                   # a second condition: judgments follow the schemas less reliably
N_PEOPLE, N_TEST = 100, 200
BATCH = 20                                         # trials per block of the adaptive design
SWEEPS, BURN = 200, 80
ALPHA = 1.0
TAU_GRID = [5, 10, 20, 40, 80, 160]                # candidate weights of the wording (the log likelihood of the texts is divided by tau)
N_CAL, M_CAL = 40, 80                              # people per set and trials per person used to set tau
B_GRID = np.arange(0.0, 8.01, 0.5); G_GRID = np.arange(0.0, 12.01, 1.0); K_GRID = np.geomspace(30, 3000, 21)
OUT = HERE / "out" / "S16_schema_discovery.json"
_D = {}


def data():
    """Embeddings of the 17 prompts (unit vectors), their cosines, the group of each prompt, and the normalizer of the
    von Mises-Fisher distribution in the dimension of the embedding (the mathematical function of schema_recognition)."""
    if _D: return _D
    import schema_recognition as SR, schema_features as F
    L = SR.load(0); texts = [t for c in ANXIOUS for t in F.EXEMPLARS[c]]; group = np.array([g for g, c in enumerate(ANXIOUS) for _ in F.EXEMPLARS[c]])
    X = np.asarray(L["e"](texts), float); X /= np.linalg.norm(X, axis=1, keepdims=True)
    _D.update(X=X, W=X @ X.T, group=group, texts=texts, d=L["d"], log_c=lambda k: SR.log_c_ratio(np.asarray(k, float), L["d"]))
    _D["lcr"] = _D["log_c"](K_GRID)
    from scipy.cluster.hierarchy import linkage, fcluster          # the cuts of a hierarchical clustering of the texts: partitions the sampler may jump between
    Z = linkage(X, "average", metric="cosine"); _D["cuts"] = sorted({canon(fcluster(Z, k, "maxclust")) for k in range(1, len(X) + 1)})
    return _D


def text_ll(members, D, tau):
    """Log marginal likelihood of the prompts of one schema, relative to the uniform density, for every kappa of the grid:
    [n log C(kappa) - log C(kappa R)] / tau, with R the length of the sum of their embeddings."""
    n = len(members)
    if n <= 1: return np.zeros(len(K_GRID))
    R = float(np.linalg.norm(D["X"][members].sum(0)))
    return (n * D["lcr"] - D["log_c"](K_GRID * R)) / tau


def choice_ll(z, tr, y, W, b, g):
    """Log likelihood of the judgments under partition z (tr: target, a, b; y = 1 if a was chosen)."""
    if len(tr) == 0: return 0.0
    t, a, c = tr[:, 0], tr[:, 1], tr[:, 2]
    u = b * ((z[t] == z[a]).astype(float) - (z[t] == z[c])) + g * (W[t, a] - W[t, c])
    return float(np.sum(np.where(y == 1, -np.logaddexp(0, -u), -np.logaddexp(0, u))))


def simulate(z, m, beta, gamma, W, rng):
    n = len(z); tr = np.array([rng.choice(n, 3, replace=False) for _ in range(m)]).reshape(m, 3)
    if m == 0: return tr, np.zeros(0, int)
    u = beta * ((z[tr[:, 0]] == z[tr[:, 1]]).astype(float) - (z[tr[:, 0]] == z[tr[:, 2]])) + gamma * (W[tr[:, 0], tr[:, 1]] - W[tr[:, 0], tr[:, 2]])
    return tr, (rng.random(m) < expit(u)).astype(int)


def n_ways(mem, side, W):
    """The number of pairs of prompts of a schema around which splitting it (each prompt goes with the one of the two it is
    more like) gives the two parts `side` and not-`side`."""
    k = 0
    for i, j in itertools.combinations(range(len(mem)), 2):
        s = W[mem, mem[i]] >= W[mem, mem[j]]
        if (s == side).all() or (s == ~side).all(): k += 1
    return k


def canon(z):
    seen = {}; return tuple(seen.setdefault(v, len(seen)) for v in z)


def fit(tr, y, rng, tau, start="singletons", sweeps=SWEEPS, burn=BURN):
    """Posterior over partitions, with beta, gamma and kappa summed out at every step (a collapsed sampler).  Returns the
    most frequently sampled partition, the co-clustering matrix, and posterior means of beta, gamma and kappa."""
    D = data(); X, W = D["X"], D["W"]; n = len(X); m = len(tr)
    z = np.arange(n) if start == "singletons" else np.zeros(n, int)
    inv = [np.where((tr == i).any(1))[0] for i in range(n)] if m else [np.zeros(0, int)] * n
    tl = lambda mem: text_ll(mem, D, tau)
    if m:                                           # log likelihood of every trial for same(t, a) - same(t, b) = -1, 0, 1 and every (beta, gamma)
        t_, a_, c_ = tr[:, 0], tr[:, 1], tr[:, 2]; dw = W[t_, a_] - W[t_, c_]; sgn = np.where(y == 1, 1.0, -1.0)
        u = B_GRID[None, :, None, None] * np.array([-1.0, 0.0, 1.0])[:, None, None, None] + G_GRID[None, None, :, None] * dw
        LL = -np.logaddexp(0, -sgn * u); AR = np.arange(m)                                  # (3, beta, gamma, trial)
    def ds_of(zz): return ((zz[t_] == zz[a_]).astype(int) - (zz[t_] == zz[c_])) if m else None
    def grid(ds): return LL[ds + 1, :, :, AR].sum(0) if m else np.zeros((1, 1))             # (beta, gamma)
    def choice(ds): g = grid(ds); return logsumexp(g) - np.log(g.size)
    def text(zz): return sum(tl(np.where(zz == k)[0]) for k in np.unique(zz))               # over the grid of kappa
    def crp(zz): return sum(np.log(ALPHA) + np.sum(np.log(np.arange(1, c))) for c in np.bincount(zz)[np.bincount(zz) > 0])
    def post(zz): tx = text(zz); return crp(zz) + logsumexp(tx) - np.log(len(tx)) + choice(ds_of(zz))
    count = {}; co = np.zeros((n, n)); sb = sg = sk = nk = 0.0; kept = 0; samples = []
    for s_ in range(sweeps):
        for i in rng.permutation(n):                # one prompt at a time: join a schema found so far, or found a new one
            z[i] = -1; labs = [k for k in np.unique(z) if k >= 0]; new = max(labs, default=-1) + 1; cand = labs + [new]; lp = np.zeros(len(cand))
            base = sum((tl(np.where(z == k)[0]) for k in labs), np.zeros(len(K_GRID)))
            for j, k in enumerate(cand):
                mem = np.where(z == k)[0]; tx = base + ((tl(np.append(mem, i)) - tl(mem)) if len(mem) else 0.0)
                lp[j] = (np.log(len(mem)) if len(mem) else np.log(ALPHA)) + logsumexp(tx)
                if m: z[i] = k; lp[j] += choice(ds_of(z)); z[i] = -1
            z[i] = cand[rng.choice(len(cand), p=np.exp(lp - logsumexp(lp)))]
        for _ in range(6):                          # Metropolis-Hastings: merge two schemas, split one around two of its prompts, or jump
            labs = list(np.unique(z)); K = len(labs); move = rng.random()
            if move < 1 / 3:                        # between two cuts of the hierarchical clustering of the texts (a symmetric proposal)
                if canon(z) not in D["cuts"]: continue
                z2 = np.array(D["cuts"][rng.choice(len(D["cuts"]))])
                if np.log(rng.random()) < post(z2) - post(z): z = z2
            elif move < 2 / 3:
                if K < 2: continue
                a, b_ = rng.choice(K, 2, replace=False); z2 = z.copy(); z2[z2 == labs[b_]] = labs[a]; mem = np.where(z2 == labs[a])[0]
                q_back = n_ways(mem, z[mem] == labs[a], W) / (len(mem) * (len(mem) - 1) / 2) / (K - 1)       # the split that would undo the merge
                if q_back > 0 and np.log(rng.random()) < post(z2) - post(z) + np.log(q_back) - (-np.log(K * (K - 1) / 2)): z = z2
            else:
                k = labs[rng.choice(K)]; mem = np.where(z == k)[0]
                if len(mem) < 2: continue
                i, j = rng.choice(len(mem), 2, replace=False); side = W[mem, mem[i]] >= W[mem, mem[j]]
                z2 = z.copy(); z2[mem[~side]] = max(labs) + 1
                q_fwd = n_ways(mem, side, W) / (len(mem) * (len(mem) - 1) / 2) / K
                if np.log(rng.random()) < post(z2) - post(z) + (-np.log((K + 1) * K / 2)) - np.log(q_fwd): z = z2
        if s_ >= burn:                              # record the partition, and the posterior means of beta, gamma and kappa given it
            c = canon(z); count[c] = count.get(c, 0) + 1; co += (z[:, None] == z[None, :]); kept += 1; nk += len(np.unique(z))
            g = grid(ds_of(z)); pg = np.exp(g - logsumexp(g)); tx = text(z); pk = np.exp(tx - logsumexp(tx))
            sb += float((pg.sum(1) * B_GRID).sum()) if m else 0.0; sg += float((pg.sum(0) * G_GRID).sum()) if m else 0.0; sk += float((pk * np.log(K_GRID)).sum())
            if m and (s_ - burn) % 4 == 0: j = rng.choice(pg.size, p=pg.ravel()); samples.append((z.copy(), B_GRID[j // len(G_GRID)], G_GRID[j % len(G_GRID)]))
    best = max(count, key=count.get)
    return dict(z=np.array(best), p_best=count[best] / kept, co=co / kept, beta=sb / kept, gamma=sg / kept, kappa=float(np.exp(sk / kept)), n_schemas=nk / kept, samples=samples)


def pair_acc(z, truth):
    i, j = np.triu_indices(len(z), 1); return float(np.mean((z[i] == z[j]) == (truth[i] == truth[j])))


def score(f, truth, te, yt, name, m, beta, tau, design):
    """How well one fit recovers the person's schemas and predicts the judgments held out."""
    W = data()["W"]; z = f["z"]; b, g = (f["beta"], f["gamma"]) if m else (0.0, 1.0)      # with no judgments, held-out judgments are predicted from the wording alone
    dw = W[te[:, 0], te[:, 1]] - W[te[:, 0], te[:, 2]]
    u = b * ((z[te[:, 0]] == z[te[:, 1]]).astype(float) - (z[te[:, 0]] == z[te[:, 2]])) + g * dw
    ut = beta * ((truth[te[:, 0]] == truth[te[:, 1]]).astype(float) - (truth[te[:, 0]] == truth[te[:, 2]])) + GAMMA_TRUE * dw
    iu = np.triu_indices(len(z), 1)
    return dict(design=design, set=name, m=m, beta_true=beta, tau=tau, exact=bool(canon(z) == canon(truth)), pairs=pair_acc(z, truth), n_schemas=len(set(z)), n_true=len(set(truth)),
                co_true=float(np.mean((f["co"] > 0.5)[iu] == (truth[:, None] == truth[None, :])[iu])), beta=f["beta"], gamma=f["gamma"], kappa=f["kappa"], p_best=f["p_best"],
                held_ll=float(np.mean(np.where(yt == 1, -np.logaddexp(0, -u), -np.logaddexp(0, u)))),
                held_model=float(np.mean((u > 0) == (yt == 1))), held_words=float(np.mean((dw > 0) == (yt == 1))), held_true=float(np.mean((ut > 0) == (yt == 1))), z=[int(v) for v in z])


def one(args):
    """One simulated person at one number of trials, the trials chosen at random."""
    name, m, beta, seed, tau = args; D = data(); W = D["W"]; truth = np.array(SETS[name])[D["group"]]; rng = np.random.default_rng(seed)
    tr, y = simulate(truth, m, beta, GAMMA_TRUE, W, rng); te, yt = simulate(truth, N_TEST, beta, GAMMA_TRUE, W, rng)
    return score(fit(tr, y, rng, tau), truth, te, yt, name, m, beta, tau, "random")


def one_adaptive(args):
    """One simulated person whose trials are chosen adaptively, in blocks: the first block at random, each later block the
    triplets with the highest mutual information between the answer and the partition.  Returns one row per number of trials."""
    name, beta, seed, tau = args; D = data(); W = D["W"]; n = len(W); truth = np.array(SETS[name])[D["group"]]; rng = np.random.default_rng(seed)
    ALL = np.array([(t, a, b) for t in range(n) for a in range(n) for b in range(a + 1, n) if a != t and b != t]); DW = W[ALL[:, 0], ALL[:, 1]] - W[ALL[:, 0], ALL[:, 2]]
    key = lambda r: (int(r[0]), int(min(r[1], r[2])), int(max(r[1], r[2]))); index = {key(r): i for i, r in enumerate(ALL)}
    te, yt = simulate(truth, N_TEST, beta, GAMMA_TRUE, W, rng); tr, y = simulate(truth, BATCH, beta, GAMMA_TRUE, W, rng); rows = []
    hb = lambda p: -(p * np.log(np.clip(p, 1e-12, 1)) + (1 - p) * np.log(np.clip(1 - p, 1e-12, 1)))
    while True:
        f = fit(tr, y, rng, tau)
        if len(tr) in TRIALS: rows.append(score(f, truth, te, yt, name, len(tr), beta, tau, "adaptive"))
        if len(tr) >= max(TRIALS): return rows
        P_ = np.array([expit(b * ((z[ALL[:, 0]] == z[ALL[:, 1]]).astype(float) - (z[ALL[:, 0]] == z[ALL[:, 2]])) + g * DW) for z, b, g in f["samples"]])
        mi = hb(P_.mean(0)) - hb(P_).mean(0); mi[[index[key(r)] for r in tr]] = -1.0
        nxt = ALL[np.argsort(-mi)[:BATCH]]
        u = beta * ((truth[nxt[:, 0]] == truth[nxt[:, 1]]).astype(float) - (truth[nxt[:, 0]] == truth[nxt[:, 2]])) + GAMMA_TRUE * (W[nxt[:, 0], nxt[:, 1]] - W[nxt[:, 0], nxt[:, 2]])
        tr = np.vstack([tr, nxt]); y = np.append(y, (rng.random(len(nxt)) < expit(u)).astype(int))


def summarize(rows):
    out = {}
    for design in ("random", "adaptive"):
        for beta in sorted({r["beta_true"] for r in rows}, reverse=True):
            for name in SETS:
                for m in TRIALS:
                    R = [r for r in rows if r.get("design", "random") == design and r["set"] == name and r["m"] == m and r["beta_true"] == beta]
                    if not R: continue
                    mean = lambda k: float(np.mean([r[k] for r in R]))
                    out[f"{design}|{beta}|{name}|{m}"] = dict(n=len(R), exact=mean("exact"), pairs=mean("pairs"), n_right=float(np.mean([r["n_schemas"] == r["n_true"] for r in R])),
                                                              n_schemas=mean("n_schemas"), held_model=mean("held_model"), held_words=mean("held_words"), held_true=mean("held_true"), held_ll=mean("held_ll"),
                                                              beta=float(np.median([r["beta"] for r in R])), gamma=float(np.median([r["gamma"] for r in R])), kappa=float(np.median([r["kappa"] for r in R])))
    return out


if __name__ == "__main__":
    from multiprocessing import Pool
    D = data(); t0 = time.time(); W = D["W"]; g = D["group"]
    same = [W[i, j] for i, j in itertools.combinations(range(len(g)), 2) if g[i] == g[j]]; diff = [W[i, j] for i, j in itertools.combinations(range(len(g)), 2) if g[i] != g[j]]
    print(f"{len(g)} prompts; cosine within a group {np.mean(same):.2f}, between groups {np.mean(diff):.2f}; embedding of {D['d']} dimensions")
    import os
    if "--check" in sys.argv:                       # the two starting points of the sampler should give the same answer
        print("cores:", os.cpu_count())
        for tau in (20, 40):
            for name in SETS:
                for m in (0, 40, 80):
                    truth = np.array(SETS[name])[g]; rng = np.random.default_rng(1); tr, y = simulate(truth, m, BETA_TRUE, GAMMA_TRUE, W, rng); t1 = time.time()
                    fs = [fit(tr, y, np.random.default_rng(7 + k), tau, start=st) for k, st in enumerate(("singletons", "one"))]
                    print(f"tau={tau:3d} {name:14s} m={m:3d}", " | ".join(f"{''.join(map(str, f['z']))} p={f['p_best']:.2f} n={f['n_schemas']:.1f} b={f['beta']:.1f} g={f['gamma']:.1f} k={f['kappa']:.0f}" for f in fs),
                          "| co-clustering differs by", f"{np.abs(fs[0]['co'] - fs[1]['co']).max():.2f}", f"({(time.time() - t1) / 2:.1f} s per fit)")
        sys.exit()
    sid = {"narrow": 1, "physiological": 2, "single": 3}
    adaptive = lambda tau: [(name, BETA_TRUE, 7000000 + 1000 * k + sid[name], tau) for name in SETS for k in range(N_PEOPLE)]
    with Pool() as pool:
        if "--adaptive-only" in sys.argv:           # reuse the saved calibration and the saved people with random trials; run the adaptive design only
            old = json.load(open(OUT)); TAU = old["tau"]; CAL = {int(k): v for k, v in old["tau_grid"].items()}; rows = [dict(r, design=r.get("design", "random")) for r in old["rows"] if r.get("design", "random") == "random"]
        else:
            # 1. the weight of the wording: the value of tau under which held-out judgments are predicted best, over a sample of people who hold
            #    either of the two sets with more than one schema (people simulated for this step only)
            cal = pool.map(one, [(name, M_CAL, BETA_TRUE, 9000000 + 1000 * k + sid[name], tau) for tau in TAU_GRID for name in ("narrow", "physiological") for k in range(N_CAL)], chunksize=4)
            CAL = {tau: dict(held_ll=float(np.mean([r["held_ll"] for r in cal if r["tau"] == tau])), held_model=float(np.mean([r["held_model"] for r in cal if r["tau"] == tau])),
                             exact=float(np.mean([r["exact"] for r in cal if r["tau"] == tau]))) for tau in TAU_GRID}
            TAU = max(TAU_GRID, key=lambda t: CAL[t]["held_ll"])
            # 2. recovery, trials chosen at random
            jobs = [(name, m, beta, 1000 * k + 17 * m + (0 if beta == BETA_TRUE else 500000) + sid[name], TAU)
                    for beta in (BETA_TRUE, BETA_NOISY) for name in SETS for m in TRIALS for k in range(N_PEOPLE) if not (beta == BETA_NOISY and (m == 0 or name == "single"))]
            rows = pool.map(one, jobs, chunksize=4)
        for tau in TAU_GRID: print(f"tau {tau:4d}: held-out log likelihood per judgment {CAL[tau]['held_ll']:.4f}, accuracy {CAL[tau]['held_model']:.3f} (sets recovered {CAL[tau]['exact']:.2f})" + ("  <- chosen" if tau == TAU else ""))
        # 3. recovery, trials chosen adaptively
        rows += [r for rs in pool.map(one_adaptive, adaptive(TAU), chunksize=2) for r in rs]
    S = summarize(rows)
    json.dump(dict(prompts=D["texts"], groups=[ANXIOUS[k] for k in g], sets=SETS, set_labels=SET_LABEL, trials=TRIALS, beta_true=BETA_TRUE, beta_noisy=BETA_NOISY, gamma_true=GAMMA_TRUE,
                   n_people=N_PEOPLE, n_test=N_TEST, sweeps=SWEEPS, burn=BURN, alpha=ALPHA, batch=BATCH, tau=TAU, tau_grid={str(k): v for k, v in CAL.items()}, n_cal=N_CAL, m_cal=M_CAL,
                   cos_within=float(np.mean(same)), cos_between=float(np.mean(diff)), summary=S, rows=rows), open(OUT, "w"), indent=0)
    for k, v in S.items(): print(f"{k:36s} exact {v['exact']:.2f}  pairs {v['pairs']:.2f}  number right {v['n_right']:.2f} (mean {v['n_schemas']:.1f})  held-out: model {v['held_model']:.2f} words {v['held_words']:.2f} ceiling {v['held_true']:.2f}  beta {v['beta']:.1f} gamma {v['gamma']:.1f}")
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")
