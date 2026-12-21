"""Supplementary S12: how general a schema is as a category.

One person holds separate schemas for bodily catastrophe and for illness; another holds, in their place, a single
schema of physiological anxiety, described by the eight situations of those two and four further bodily worries.
Round 72 (Paul, 14 Dec 2026): schemas are recognized from the elements of a situation alone (schema_recognition.py; the
version that compared whole sentences with a prototype is in backup_r71/).  The abstract state of a schema is the mean
embedding of the states of its described instances and its sharpness is fitted to their scatter, so a more general
schema has a broader abstract state without further machinery; the general schema holds the abstract actions and
outcomes of the two schemas it replaces.  The nine bodily situations to be categorized each name a state and nothing
else.  Round 79 (Paul, 15 Dec 2026): a uniform schema (sharpness 0; likelihood 1 for every situation, as for "none of
my schemas") is added to the deck of the person with the general schema, with the same prior as the general schema
("deck_general_uniform"), and held in its place ("deck_uniform"); the priors of the schemas are rescaled to sum to
1 - P_NONE, and "none" keeps P_NONE.  Reads the saved vectors; writes out/S14_general_schema.{json,md}.
Run:  python rr_general_schema.py
"""
import json, pathlib
import numpy as np
import schema_features as F

HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "out"
NARROW = ["bodily catastrophe", "illness"]; GENERAL = "physiological anxiety"; UNIFORM = "uniform"
EXTRA = [   # bodily worries that belong to neither narrower schema, as a person with physiological anxiety might describe them
    "My back hurts when I get out of bed and I worry that I have damaged something.",
    "I feel exhausted for no reason and wonder what is wrong with my body.",
    "My vision blurs for a moment and I am scared of what it means.",
    "The muscles in my leg keep twitching and I cannot stop thinking about it."]
NEW = {     # new situations to be categorized
    "pounding heart":  "My heart is pounding after I run for the bus.",
    "tingling hand":   "My hand tingles and goes numb while I am typing.",
    "headache":        "I wake up with a headache that will not go away.",
    "aching knee":     "My knee has been aching since a long walk at the weekend.",
    "stomach ache":    "My stomach hurts after dinner.",
    "out of breath":   "I get out of breath carrying the shopping up the stairs.",
    "a lump":          "In the shower I notice a small lump under my skin.",
    "tired all week":  "I have felt tired and heavy all week.",
    "sore throat":     "I have a sore throat and a blocked nose.",
    "office party":    F.SITUATIONS["office party"],
    "laboratory task": F.SITUATIONS["laboratory task"],
}
BODY = list(NEW)[:9]


def run():
    import schema_recognition as SR, schema_parse as SP
    res = {"extra": EXTRA, "new": NEW, "body": BODY, "narrow": NARROW, "general": GENERAL, "models": {}}
    for mi, name in enumerate(F.MODELS):
        L = SR.load(mi); e, d, T, M, prior, vec = L["e"], L["d"], L["T"], dict(L["M"]), dict(L["prior"]), L["vec"]
        # the general schema: the states of the twelve described instances, and the abstract actions and outcomes of the two schemas it replaces
        states = [x["states"][0] for c in NARROW for x in SP.EXEMPLARS[c]] + [x["states"][0] for x in SP.EXTRA]
        abstract = {r: {f"{c}: {k}": t for c in NARROW for k, t in L["abstract"][c][r].items()} for r in ("actions", "outcomes")}
        pair_cos = {r: [p[3] for p in L["pairs"] if p[0] in NARROW and p[2] == r] for r in ("actions", "outcomes")}
        pair_cos["outcomes"] += [float(e(t) @ e(L["abstract"]["illness"]["outcomes"][k])) for x in SP.EXTRA for t, k in x["outcomes"]]
        Mg = SR.schema(e, d, states, abstract, pair_cos, L["pooled"])
        MB = {c: v for c, v in M.items() if c not in NARROW}; MB[GENERAL] = Mg
        prB = {c: v for c, v in prior.items() if c not in NARROW}; prB[GENERAL] = sum(prior[c] for c in NARROW)
        parse = lambda s: SP.SITUATIONS[s] if s in SP.SITUATIONS else dict(states=[NEW[s]], actions=[], outcomes=[])     # a bodily situation names a state only
        post = lambda s, Ms, pri: SR.posterior({c: SR.log_lik(vec(parse(s)), Ms[c], T, d) for c in Ms}, pri)
        def post_u(s, Ms, pri):        # round 79: a uniform schema in the deck; the schemas share 1 - P_NONE
            ll = {c: SR.log_lik(vec(parse(s)), Ms[c], T, d) for c in Ms}; ll[UNIFORM] = 0.0
            tot = sum(pri.values()); return SR.posterior(ll, {c: v / tot * (1 - SR.P_NONE) for c, v in pri.items()})
        MU = {c: v for c, v in MB.items() if c != GENERAL}; prU = {c: v for c, v in prB.items() if c != GENERAL}
        th = {**{c: dict(M[c]["th"]) for c in M}, GENERAL: dict(Mg["th"])}
        res["models"][name] = {
            "theta": th, "rstar": {c: {r: SR.rstar(v, d) for r, v in th[c].items()} for c in NARROW + [GENERAL]},
            "deck_narrow": {s: post(s, M, prior) for s in NEW},
            "deck_general": {s: post(s, MB, prB) for s in NEW},
            "deck_general_uniform": {s: post_u(s, MB, dict(prB, **{UNIFORM: prB[GENERAL]})) for s in NEW},
            "deck_uniform": {s: post_u(s, MU, dict(prU, **{UNIFORM: prB[GENERAL]})) for s in NEW},
        }
    json.dump(res, open(OUT / "S14_general_schema.json", "w"), indent=1)
    return res


def table(res):
    f2 = lambda v: f"{v:.2f}"; m1, m2 = (res["models"][m] for m in F.MODELS)
    cell = lambda key, s, c: f"{f2(m1[key][s][c])} ({f2(m2[key][s][c])})"
    rows = ["| New situation | Two narrower schemas: bodily catastrophe | Two narrower schemas: illness | One general schema: physiological anxiety |", "|---|---|---|---|"]
    for s, t in res["new"].items():
        rows.append(f"| {t} | {cell('deck_narrow', s, NARROW[0])} | {cell('deck_narrow', s, NARROW[1])} | {cell('deck_general', s, GENERAL)} |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    res = run(); tab = table(res); (OUT / "S14_general_schema.md").write_text(tab); print(tab)
    for name, d in res["models"].items():
        print(name.split("/")[-1], "sharpness (state, action, outcome):", {c: [round(x) for x in v.values()] for c, v in d["theta"].items()}, "boundary of the state:", {c: round(v["states"], 2) for c, v in d["rstar"].items()})
        rng = lambda key, c, sits: f"{min(d[key][s][c] for s in sits):.2f} to {max(d[key][s][c] for s in sits):.2f}"
        print("   uniform schema as probable as the general schema, nine bodily situations: general", rng("deck_general_uniform", GENERAL, res["body"]),
              "| uniform", rng("deck_general_uniform", UNIFORM, res["body"]))
        print("   uniform schema in place of the general schema: bodily", rng("deck_uniform", UNIFORM, res["body"]),
              "| ratio to none", rng("deck_uniform", UNIFORM, res["body"]).replace(" to ", "/") if False else "",
              {s: round(d["deck_uniform"][s][UNIFORM] / d["deck_uniform"][s]["none"], 3) for s in res["new"] if d["deck_uniform"][s]["none"] > 0},
              "| office party", round(d["deck_uniform"]["office party"][UNIFORM], 3), round(d["deck_general_uniform"]["office party"][UNIFORM], 3),
              "| laboratory task", round(d["deck_uniform"]["laboratory task"][UNIFORM], 3), round(d["deck_general_uniform"]["laboratory task"][UNIFORM], 3))
        for s in res["new"]:
            print(f"   {s:16s} narrow:", {c: round(v, 2) for c, v in d["deck_narrow"][s].items() if v > 0.02}, "| general:", {c: round(v, 2) for c, v in d["deck_general"][s].items() if v > 0.02})
