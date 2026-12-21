"""Supplementary S12 and Figure 5 of the main text (round 82, 15 Dec 2026): can the SET of schemas that generated a
person's instances be recovered, whichever way the person's anxiety is general?

Three people (Paul, 15 Dec 2026).  Each holds, besides the rest of the deck of S13, schemas about the body:
  "general"          one general schema of physiological anxiety: its content (abstract outcome and action) is general,
                     and its abstract state is the mean of states of every kind of bodily situation;
  "specific narrow"  three specific schemas (heart-related problems, brain-related problems, everyday illness) held
                     narrowly: twice the fitted sharpness in every role, as for the narrow schema of Figure 4A;
  "specific broad"   the same three specific schemas held broadly: half the fitted sharpness in every role.
The bodily schemas of a set share the prior that the schemas of bodily catastrophe and illness have together in S13.

Sixteen states were written for each of four kinds of bodily situation (heart, brain, everyday illness, and other bodily
states typical of none of the three), and eight concrete statements of the feared outcome and of the protective action
of each schema.  In each of RUNS random splits, half of the states and statements define the schemas (abstract state and
fitted sharpness of each role, as in S3 and S13); instances are generated from the other half.

An instance is a description: a state, an action and an outcome.  To generate one, a schema of the set is chosen by its
prior, and each element is drawn from the held-out material of ALL schemas (to which benign outcomes and actions and
everyday states that do not concern the body are added), with probability proportional to its likelihood under that
schema.  A set of N instances is then scored under the three decks (log p(x | deck) = log of the sum, over the schemas
of the deck and "none of my schemas", of prior x likelihood), and the deck with the highest total is the recovered one.
Two scores are computed: "generative", the probability with which a deck generates the instances (reported), and
"recognition", the likelihood of S3 summed over the deck (reported in S12 as the comparison that fails for the broad set).
Reads the saved vectors (schema_embed.py embeds the texts of texts()); writes out/schema_sets.json.
Run:  python rr_schema_sets.py      then, for the figure:  python3 rr_schema_sets_figure.py
"""
import json, pathlib
import numpy as np
import schema_features as F

HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "out"
GENERAL = "physiological anxiety"
PART = ["heart-related problems", "brain-related problems", "everyday illness"]
OTHER = "other bodily states"; KINDS = PART + [OTHER]; SCHEMAS = [GENERAL] + PART; NOT_BODILY = "not about the body"
SETS = {"general": ([GENERAL], 1.0), "specific narrow": (PART, 2.0), "specific broad": (PART, 0.5)}      # schemas held, multiple of the fitted sharpness (2 and 0.5 are NARROW and BROAD of schema_recognition.py, as in Figure 4A; checked in run())
REPLACED = ["bodily catastrophe", "illness"]        # the schemas of S13 that the bodily schemas of every set replace
RUNS = 1000; SIZES = (2, 4, 8, 16, 32); N_DESC = 8; SEED = 20261215

STATES = {
 "heart-related problems": [
  "My heart is racing while I sit at my desk.", "I feel a flutter in my chest when I lie down.", "My chest feels tight when I climb the stairs.",
  "I notice my heart skipping a beat.", "My pulse is pounding in my neck after a coffee.", "I feel a sharp pain on the left side of my chest.",
  "My heart beats hard when I wake in the night.", "I feel pressure in my chest while walking uphill.", "My heartbeat feels irregular while I watch television.",
  "I feel a pain spreading down my left arm.", "My heart thumps after I run for the bus.", "I feel a squeezing in my chest during a meeting.",
  "My pulse feels too fast when I check it.", "I feel my heart pounding in my ears in bed.", "My chest aches after carrying heavy bags.",
  "I feel short of breath and my heart is hammering."],
 "brain-related problems": [
  "I wake up with a headache that will not go away.", "I feel dizzy when I stand up.", "I forget a word in the middle of a sentence.",
  "My vision blurs for a moment while I am reading.", "I feel a sudden stabbing pain in my head.", "One side of my face feels numb for a moment.",
  "I lose my train of thought in a conversation.", "I see flashing lights at the edge of my vision.", "I cannot remember why I walked into the room.",
  "I feel pressure behind my eyes all afternoon.", "The room seems to spin when I turn my head.", "I slur a word while talking on the phone.",
  "I feel confused and foggy all morning.", "My head throbs when I bend down.", "I mix up two familiar names.",
  "I feel faint and my thoughts slow down."],
 "everyday illness": [
  "I have a sore throat and a blocked nose.", "I wake up with a cough and a runny nose.", "I feel feverish and shivery in the evening.",
  "My glands feel swollen when I swallow.", "I have been sneezing all day.", "I feel achy and tired, as if a cold is coming.",
  "My stomach is upset after a meal out.", "I have a cough that has lasted a week.", "I feel sick and have no appetite.",
  "My ears hurt and feel blocked.", "I have a temperature and feel weak.", "My nose keeps running in the cold air.",
  "I feel nauseous on the way to work.", "My throat is dry and scratchy when I wake up.", "I have diarrhoea after eating leftovers.",
  "I feel run down after a week of poor sleep."],
 "other bodily states": [
  "My back hurts when I get out of bed.", "The muscles in my leg keep twitching.", "My knee has been aching since a long walk at the weekend.",
  "In the shower I notice a small lump under my skin.", "I find a new mole on my arm.", "My fingers look pale and feel cold.",
  "I notice a rash on my stomach.", "My ankle is swollen in the evening.", "I see blood on the tissue after brushing my teeth.",
  "My shoulder clicks when I lift my arm.", "I have lost weight without trying.", "My eyelid has been twitching for days.",
  "I notice a bruise I cannot explain.", "My hip aches when I lie on my side.", "My skin itches all over at night.",
  "I need to urinate much more often than usual."]}
EVERYDAY = ["I am watering the plants on my balcony.", "I am reading a novel on the sofa on a quiet evening.", "I am cooking pasta for dinner.", "I am folding laundry in the bedroom.",
            "I am waiting for the kettle to boil.", "I am walking the dog in the park.", "I am paying a bill online.", "I am listening to music on the train."]

# What each schema holds: its abstract outcomes and actions.  The first of each is the feared outcome / the protective action.
ABSTRACT = {
 "physiological anxiety":  dict(outcomes={"something wrong": "Something is seriously wrong with my body.", "nothing": "It turns out to be nothing."},
                                actions={"check": "I check my body and look for reassurance.", "carry on": "I carry on with what I am doing."}),
 "heart-related problems": dict(outcomes={"heart attack": "I have a heart attack.", "nothing": "It turns out to be nothing."},
                                actions={"protect heart": "I rest and check my heart.", "carry on": "I carry on with what I am doing."}),
 "brain-related problems": dict(outcomes={"stroke or tumor": "I have a stroke or a brain tumor.", "nothing": "It turns out to be nothing."},
                                actions={"check brain": "I test my mind and have my head examined.", "carry on": "I carry on with what I am doing."}),
 "everyday illness":       dict(outcomes={"ill for days": "I am ill for a few days.", "nothing": "It turns out to be nothing."},
                                actions={"rest at home": "I stay at home and look after myself.", "carry on": "I carry on with what I am doing."})}
# Concrete statements of the feared outcome and of the protective action, as a person holding the schema might give them.
CONCRETE = {
 "physiological anxiety": dict(
  outcomes=["My body is failing.", "There is something badly wrong with me.", "This is a sign of something serious.", "My health is in danger.",
            "Something inside me is not working as it should.", "I am seriously unwell.", "My body is breaking down.", "This is the start of something bad in my body."],
  actions=["I check my body again.", "I look up what my symptoms could mean.", "I ask someone whether I look unwell.", "I keep watching how my body feels.",
           "I go over my body for anything unusual.", "I ask a doctor to tell me that I am healthy.", "I pay close attention to every sensation.", "I search online for what this could be."]),
 "heart-related problems": dict(
  outcomes=["I am having a heart attack.", "My heart stops.", "My heart gives out.", "I go into cardiac arrest.",
            "An artery to my heart is blocked.", "I have heart disease.", "My heart fails.", "My heart cannot take the strain."],
  actions=["I take my pulse.", "I sit down until my heart slows.", "I avoid climbing the stairs.", "I ask for an ECG.",
           "I put my hand on my chest and count the beats.", "I stop exercising.", "I see a cardiologist.", "I measure my blood pressure."]),
 "brain-related problems": dict(
  outcomes=["I am having a stroke.", "There is a tumor in my brain.", "A blood vessel bursts in my head.", "I have a brain aneurysm.",
            "I am developing dementia.", "I have a bleed in my brain.", "My brain is damaged.", "I am losing my mind to a brain disease."],
  actions=["I ask for a brain scan.", "I test my memory.", "I check my face in the mirror for drooping.", "I see a neurologist.",
           "I check whether I can still speak clearly.", "I lie down in a dark room.", "I ask for an MRI of my head.", "I test whether both of my arms are equally strong."]),
 "everyday illness": dict(
  outcomes=["I have caught a cold.", "I am coming down with the flu.", "I have a stomach bug.", "I have picked up a virus that is going around.",
            "I spend a few days in bed.", "I have a throat infection.", "I am off work for the rest of the week.", "I have caught what my colleague had."],
  actions=["I go to bed early.", "I take a painkiller.", "I stay home from work.", "I drink hot tea with honey.",
           "I buy cough syrup at the pharmacy.", "I take my temperature.", "I cancel my plans and rest.", "I sleep it off."])}
BENIGN = dict(outcomes=["It passes after a while.", "Nothing comes of it.", "I feel fine again by the evening.", "It was nothing to worry about."],
              actions=["I keep doing what I was doing.", "I ignore it.", "I finish my work.", "I go on with my day."])


def texts():
    """Every text of this test, for schema_embed.py."""
    t = [x for v in STATES.values() for x in v] + list(EVERYDAY)
    for c in SCHEMAS: t += list(ABSTRACT[c]["outcomes"].values()) + list(ABSTRACT[c]["actions"].values()) + CONCRETE[c]["outcomes"] + CONCRETE[c]["actions"]
    return t + BENIGN["outcomes"] + BENIGN["actions"]


def run(runs=RUNS, verbose=True):
    import schema_recognition as SR
    lse = np.logaddexp.reduce; RO = ("actions", "outcomes"); NAMES = list(SETS)
    assert SETS["specific narrow"][1] == SR.NARROW and SETS["specific broad"][1] == SR.BROAD
    res = {"general": GENERAL, "part": PART, "other": OTHER, "not_bodily": NOT_BODILY, "sets": {k: {"schemas": v[0], "sharpness_multiple": v[1]} for k, v in SETS.items()},
           "runs": runs, "sizes": list(SIZES), "n_described": N_DESC, "states": STATES, "everyday": EVERYDAY, "abstract": ABSTRACT, "concrete": CONCRETE, "benign": BENIGN, "models": {}}
    for mi, name in enumerate(F.MODELS):
        L = SR.load(mi); e, d, T, M, prior = L["e"], L["d"], L["T"], dict(L["M"]), dict(L["prior"])
        rest = [c for c in M if c not in REPLACED]; p_body = sum(prior[c] for c in REPLACED)
        def loglam(V, Z, th, role):                 # log lambda_c(e) of each row of V (S3): elements against the abstract elements Z of their role
            return np.log(np.exp(SR.log_ell(V @ Z.T, th, T, d)).mean(1))
        # ---- vectors.  States: the 64 bodily ones, then the everyday ones.  Statements of a role: 8 for each schema, then the benign ones.
        SV = np.vstack([e(STATES[k]) for k in KINDS] + [e(EVERYDAY)]); n_body = 16 * len(KINDS); s_kind = [k for k in KINDS for _ in range(16)] + [NOT_BODILY] * len(EVERYDAY)
        CV = {r: np.vstack([e(CONCRETE[c][r]) for c in SCHEMAS] + [e(BENIGN[r])]) for r in RO}; c_src = [c for c in SCHEMAS for _ in range(8)] + ["benign"] * 4
        S_TEXT = [x for k in KINDS for x in STATES[k]] + EVERYDAY; C_TEXT = {r: [x for q in SCHEMAS for x in CONCRETE[q][r]] + BENIGN[r] for r in RO}
        AZ = {c: {r: e(list(ABSTRACT[c][r].values())) for r in RO} for c in SCHEMAS}
        RL = {c: {"states": loglam(SV, M[c]["Z"]["states"], M[c]["th"]["states"], "states"), **{r: loglam(CV[r], M[c]["Z"][r], M[c]["th"][r], r) for r in RO}} for c in rest}
        REST_S = lse(np.vstack([np.log(prior[c]) + RL[c]["states"] for c in rest] + [np.full(len(SV), np.log(SR.P_NONE))]), axis=0)      # states alone
        rng = np.random.default_rng(SEED); nmax = max(SIZES)
        conf = {sc_: {m: {n: np.zeros((3, 3)) for n in SIZES} for m in ("state", "full")} for sc_ in ("generative", "recognition")}; margin = {n: [[] for _ in NAMES] for n in SIZES}
        comp = {g: {"states": [], "outcomes": [], "actions": []} for g in NAMES}; th_all = {c: {r: [] for r in SR.ROLES} for c in SCHEMAS}
        state_cos = {k: [] for k in KINDS}; examples = {}
        for run_ in range(runs):
            sp = {k: rng.permutation(16) for k in KINDS}; cp = {c: {r: rng.permutation(8) for r in RO} for c in SCHEMAS}
            s_desc = {k: 16 * KINDS.index(k) + sp[k][:N_DESC] for k in KINDS}; s_held = {k: 16 * KINDS.index(k) + sp[k][N_DESC:] for k in KINDS}
            c_desc = {c: {r: 8 * SCHEMAS.index(c) + cp[c][r][:4] for r in RO} for c in SCHEMAS}; c_held = {c: {r: 8 * SCHEMAS.index(c) + cp[c][r][4:] for r in RO} for c in SCHEMAS}
            # ---- the four schemas, from the described half (S3, S13): abstract state and fitted sharpness of each role
            FIT = {}
            for c in SCHEMAS:
                idx = np.concatenate([s_desc[k] for k in KINDS]) if c == GENERAL else s_desc[c]
                mu, th_s = SR.fit(SV[idx], d); th = {"states": th_s}
                for r in RO: th[r] = SR.theta_from_mean(float((CV[r][c_desc[c][r]] @ AZ[c][r][0]).mean()), d)
                FIT[c] = (mu, th)
                for r in SR.ROLES: th_all[c][r].append(th[r])
            for k in KINDS:                         # held-out states: cosine with the abstract state of their own (else the nearest) specific schema, and of the general schema
                V = SV[s_held[k]]; near = V @ FIT[k][0] if k in PART else np.max([V @ FIT[q][0] for q in PART], axis=0)
                state_cos[k].append((float(near.mean()), float((V @ FIT[GENERAL][0]).mean())))
            # ---- the three decks: log likelihood of every state and statement under every schema of the deck, at the deck's multiple of the fitted sharpness
            LS, LC, LP = {}, {}, {}
            for g, (held_by, mult) in SETS.items():
                LS[g] = {c: np.asarray(SR.log_ell(SV @ FIT[c][0], mult * FIT[c][1]["states"], T, d)) for c in held_by}
                LC[g] = {c: {r: loglam(CV[r], AZ[c][r], mult * FIT[c][1][r], r) for r in RO} for c in held_by}
                LP[g] = np.log(p_body / len(held_by))
            def score(h, s, a, o, full):            # log p(x | deck h)
                t = [LP[h] + LS[h][c][s] + ((LC[h][c]["actions"][a] + LC[h][c]["outcomes"][o]) if full else 0.0) for c in SETS[h][0]]
                if not full: return lse(t + [REST_S[s]])
                return lse(t + [np.log(prior[c]) + RL[c]["states"][s] + RL[c]["actions"][a] + RL[c]["outcomes"][o] for c in rest] + [np.log(SR.P_NONE)])
            # ---- pools of held-out material, and the probability with which each schema of each deck generates each element
            pool_s = np.concatenate([s_held[k] for k in KINDS] + [np.arange(n_body, len(SV))])
            pool_c = {r: np.concatenate([c_held[c][r] for c in SCHEMAS] + [np.arange(8 * len(SCHEMAS), len(CV[r]))]) for r in RO}
            norm = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
            pr = {g: {c: {"states": norm(LS[g][c][pool_s]), **{r: norm(LC[g][c][r][pool_c[r]]) for r in RO}} for c in SETS[g][0]} for g in SETS}
            for g in SETS:                          # what the deck generates, averaged over its schemas: states by whether they are of the generating schema's kind
                held_by = SETS[g][0]; st = {"own kind": 0.0, "another bodily kind": 0.0, NOT_BODILY: 0.0}; byk = {k: 0.0 for k in KINDS + [NOT_BODILY]}
                el = {r: {"general": 0.0, "own specific": 0.0, "another specific": 0.0, "benign": 0.0} for r in RO}
                for c in held_by:
                    for i, p in zip(pool_s, pr[g][c]["states"]):
                        k = s_kind[i]; byk[k] += p / len(held_by)
                        st[NOT_BODILY if k == NOT_BODILY else ("own kind" if (c == GENERAL or k == c) else "another bodily kind")] += p / len(held_by)
                    for r in RO:
                        for i, p in zip(pool_c[r], pr[g][c][r]):
                            q = c_src[i]; el[r]["benign" if q == "benign" else "general" if q == GENERAL else "own specific" if q == c else "another specific"] += p / len(held_by)
                comp[g]["states"].append({**st, **{"kind: " + k: v for k, v in byk.items()}})
                for r in RO: comp[g][r].append(el[r])
            # ---- generate nmax instances from each deck (positions in the pools), score each under the three decks in two ways:
            #      "generative"   the probability with which the deck generates the instance (the prior-weighted sum, over its schemas, of the
            #                     probabilities with which the schema draws each element from the pool);
            #      "recognition"  the likelihood of S3, relative to a uniform alternative, summed over the schemas of the whole deck and "none".
            lq = {h: {c: {r: np.log(pr[h][c][r]) for r in SR.ROLES} for c in SETS[h][0]} for h in SETS}
            def gen_score(h, js, ja, jo, full):
                return lse([-np.log(len(SETS[h][0])) + lq[h][c]["states"][js] + ((lq[h][c]["actions"][ja] + lq[h][c]["outcomes"][jo]) if full else 0.0) for c in SETS[h][0]])
            for gi, g in enumerate(NAMES):
                held_by = SETS[g][0]; xs = []
                for _ in range(nmax):
                    c = held_by[rng.integers(len(held_by))]
                    xs.append((c, rng.choice(len(pool_s), p=pr[g][c]["states"]), rng.choice(len(pool_c["actions"]), p=pr[g][c]["actions"]), rng.choice(len(pool_c["outcomes"]), p=pr[g][c]["outcomes"])))
                for m in ("state", "full"):
                    full = m == "full"
                    sc = {"generative": np.array([[gen_score(h, js, ja, jo, full) for h in NAMES] for _, js, ja, jo in xs]),
                          "recognition": np.array([[score(h, pool_s[js], pool_c["actions"][ja], pool_c["outcomes"][jo], full) for h in NAMES] for _, js, ja, jo in xs])}
                    for sc_, v in sc.items():
                        for n in SIZES:
                            tot = v[:n].sum(0); conf[sc_][m][n][gi, int(np.argmax(tot))] += 1
                            if full and sc_ == "generative": margin[n][gi].append(float(tot[gi] - np.max(np.delete(tot, gi))))
                if run_ == 0: examples[g] = [[c, S_TEXT[pool_s[js]], C_TEXT["actions"][pool_c["actions"][ja]], C_TEXT["outcomes"][pool_c["outcomes"][jo]]] for c, js, ja, jo in xs[:8]]
        mean_d = lambda rows: {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
        out = {"dim": d, "T": T, "p_body": p_body, "sets": NAMES,
               "theta": {c: {r: float(np.mean(v)) for r, v in th_all[c].items()} for c in SCHEMAS},
               "confusion": {sc_: {m: {str(n): (conf[sc_][m][n] / runs).tolist() for n in SIZES} for m in ("state", "full")} for sc_ in conf},      # rows: generating deck; columns: recovered deck
               "margin": {str(n): [float(np.mean(v)) for v in margin[n]] for n in SIZES},
               "composition": {g: {r: mean_d(comp[g][r]) for r in comp[g]} for g in NAMES}, "examples": examples,
               "state_cos": {k: {"specific": float(np.mean([v[0] for v in state_cos[k]])), "general": float(np.mean([v[1] for v in state_cos[k]]))} for k in KINDS}}
        res["models"][name] = out
        if verbose: report(name, out)
    return res


def report(name, o):
    print(f"\n===== {name.split('/')[-1]}   d = {o['dim']}, T = {o['T']:.1f}; prior of the bodily schemas together {o['p_body']:.2f}")
    print("   mean fitted sharpness (states / actions / outcomes): " + "; ".join(f"{c} {t['states']:.0f} / {t['actions']:.0f} / {t['outcomes']:.0f}" for c, t in o["theta"].items()))
    print("   what each deck generates (share of instances):")
    for g in o["sets"]:
        c = o["composition"][g]
        print(f"        {g:16s} states:   " + ", ".join(f"{k} {v:.2f}" for k, v in c["states"].items() if not k.startswith("kind: ")))
        print(f"        {'':16s}           " + ", ".join(f"{k[6:].split()[0]} {v:.2f}" for k, v in c["states"].items() if k.startswith("kind: ")))
        for r in ("outcomes", "actions"): print(f"        {'':16s} {r}: " + ", ".join(f"{k} {v:.2f}" for k, v in c[r].items()))
    for sc_ in ("generative", "recognition"):
        for m, title in (("full", "state, action and outcome"), ("state", "states alone")):
            for n, cm in o["confusion"][sc_][m].items():
                print(f"   RECOVERY [{sc_} score] from {title}, {n:>2s} instances (rows: generated by; columns: recovered as {o['sets']}):  " + " | ".join(" ".join(f"{v:.2f}" for v in row) for row in cm)
                      + (f"   margin: " + ", ".join(f"{v:+.1f}" for v in o["margin"][n]) if (m == "full" and sc_ == "generative") else ""))


if __name__ == "__main__":
    res = run(); OUT.mkdir(exist_ok=True)
    json.dump(res, open(OUT / "schema_sets.json", "w"), indent=1, ensure_ascii=False)
