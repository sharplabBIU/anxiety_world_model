"""Round 87 (16 Dec 2026): supplement_round72.py after the parameter rho_r was removed from the model (Paul, 16 Dec
2026).  Under a schema every element of a role is an instance of one of the schema's abstract elements of that role, so
the factor of an element is the mean of its likelihood ratios and its match is shared among the abstract elements only.
numbers() gives the running example of S3 (the neighborhood barbecue under the narrow schema); the text is assembled in
build_supplement_shortened_r87.py.
"""
import json, pathlib, sys
import numpy as np
from scipy.stats import beta as Beta
HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "out"
sys.path.insert(0, str(HERE.parent))
SIT = "neighborhood BBQ"                      # the running example of S3 (narrow schema)


def numbers(sit=SIT):
    import schema_recognition as SR, schema_features as F, schema_parse as SP, world_model_sim as wm
    REC = json.load(open(OUT / "S15_recognition.json")); m = REC["models"][F.MODELS[0]]; m2 = REC["models"][F.MODELS[1]]
    L = SR.load(0); d, T, M = L["d"], L["T"], L["M"]; SOC, DEF = SR.SOCIAL, SR.DEFAULT
    x = SP.SITUATIONS[sit]; X = L["vec"](x); n = dict(sit=sit, text=F.SITUATIONS[sit], state=x["states"][0], action=(x["actions"] or [None])[0], T=T, T2=m2["T"], dim=d,
                                                      p_c=REC["p_c"], p_0=REC["p_0"], p_none=REC["p_none"], loo=m["loo_hits"], loo2=m2["loo_hits"], n_desc=m["n_described"])
    th, th0 = M[SOC]["th"], M[DEF]["th"]; n["th_fit"] = dict(th); n["th"] = {r: SR.NARROW * v for r, v in th.items()}; n["th0"] = dict(th0)
    n["rs_fit"] = {r: float(SR.rstar(v, d)) for r, v in th.items()}; n["rs"] = {r: float(SR.rstar(v, d)) for r, v in n["th"].items()}; n["rs0"] = {r: float(SR.rstar(v, d)) for r, v in th0.items()}
    n["A_fit"] = {r: float(SR.resultant(v, d)) for r, v in th.items()}
    st = L["vec"](dict(states=[e["states"][0] for e in SP.EXEMPLARS[SOC]], actions=[], outcomes=[]))["states"]; k = len(st)
    n["n_soc"] = k; n["pair_state"] = float(((st @ st.T).sum() - k) / (k * (k - 1))); assert abs(SR.theta_from_cos(n["pair_state"], d) - th["states"]) < 1.0
    n["logc_fit"] = float(SR.log_c_ratio(th["states"], d)); n["logc"] = float(SR.log_c_ratio(n["th"]["states"], d))
    # the state: one abstract state in each schema
    n["r_c"] = float(X["states"][0] @ M[SOC]["Z"]["states"][0]); n["r_0"] = float(X["states"][0] @ M[DEF]["Z"]["states"][0])
    n["u_c"] = float(SR.log_ell(n["r_c"], n["th"]["states"], T, d)); n["u_0"] = float(SR.log_ell(n["r_0"], th0["states"], T, d)); n["ell_c"], n["ell_0"] = float(np.exp(n["u_c"])), float(np.exp(n["u_0"]))
    n["u_fit"] = float(SR.log_ell(n["r_c"], th["states"], T, d))
    # the action: matched to the abstract actions of each schema
    ABS = L["abstract"]; n["abs_actions"] = list(ABS[SOC]["actions"]); n["n_a"], n["n_a0"] = len(ABS[SOC]["actions"]), len(ABS[DEF]["actions"])
    if x["actions"]:
        a = X["actions"][0]; n["cos_a"] = [float(v) for v in M[SOC]["Z"]["actions"] @ a]; n["cos_a0"] = [float(v) for v in M[DEF]["Z"]["actions"] @ a]
        n["ell_a"] = [float(np.exp(SR.log_ell(c, n["th"]["actions"], T, d))) for c in n["cos_a"]]; n["ell_a0"] = [float(np.exp(SR.log_ell(c, th0["actions"], T, d))) for c in n["cos_a0"]]
        n["lam_a"] = sum(n["ell_a"]) / n["n_a"]; n["lam_a0"] = sum(n["ell_a0"]) / n["n_a0"]        # every element is an instance of one of the abstract elements
        n["m_a"] = [v / sum(n["ell_a"]) for v in n["ell_a"]]
    else: n["lam_a"] = n["lam_a0"] = 1.0
    n["L_c"], n["L_0"] = n["ell_c"] * n["lam_a"], n["ell_0"] * n["lam_a0"]
    n["sim"] = n["p_c"] * n["L_c"] / (n["p_c"] * n["L_c"] + n["p_0"] * n["L_0"] + n["p_none"])
    assert abs(n["sim"] - m["sim"]["narrow"][sit]) < 1e-6, (n["sim"], m["sim"]["narrow"][sit])       # the similarity of Figure 4A (narrow schema)
    assert abs(np.log(n["L_c"]) - SR.log_lik(X, M[SOC], T, d, SR.NARROW)) < 1e-9 and abs(np.log(n["L_0"]) - SR.log_lik(X, M[DEF], T, d)) < 1e-9
    n["sim2"] = m2["sim"]["narrow"][sit]
    # steps 2 to 6, as in round 29
    s = n["sim"]; A = wm.ACTIONS; Ps = {a: np.array(wm.P_SOCIAL[a]) for a in A}; P0 = {a: np.array(wm.P_DEFAULT[a]) for a in A}
    Rs, R0 = wm._vec(wm.R_SOCIAL), wm._vec(wm.R_DEFAULT); f = wm.EPS; beta = wm.BETA; kap = wm.C_T
    n.update(Ps=Ps, P0=P0, Rs=Rs, R0=R0, f=f, beta=beta, kappa=kap, sigma=wm.SIGMA_R)
    n["Qc"] = {a: float(Ps[a] @ Rs) for a in A}; n["Q0"] = {a: float(P0[a] @ R0) for a in A}; n["Q"] = {a: s * n["Qc"][a] + (1 - s) * n["Q0"][a] for a in A}
    n["Ac"] = {a: float(-(Ps[a] @ np.minimum(Rs, 0))) for a in A}; n["A0"] = {a: float(-(P0[a] @ np.minimum(R0, 0))) for a in A}
    n["A"] = {a: s * n["Ac"][a] + (1 - s) * n["A0"][a] for a in A}
    n["p_rebuff"] = s * Ps["impress"][2] + (1 - s) * P0["impress"][2]
    tp, ts = wm.AGENTS["social_prune"]["tau"], wm.AGENTS["social_sim"]["tau"]; n["tau_p"], n["tau_s"] = tp, ts
    n["sim_star"] = (tp - n["A0"]["impress"]) / (n["Ac"]["impress"] - n["A0"]["impress"])
    n["kept_p"] = [a for a in A if n["A"][a] <= tp]; n["kept_s"] = [a for a in A if n["A"][a] <= ts]
    P = np.concatenate([s * Ps["impress"], (1 - s) * P0["impress"]]); R = np.concatenate([Rs, R0]); q = P * (np.abs(R) + f); q /= q.sum()
    n["P_joint"], n["q"], n["R_joint"] = P, q, R; n["Q1"] = float(q @ R); assert abs(float(P @ R) - n["Q"]["impress"]) < 1e-12
    def soft(keep): z = np.array([beta * n["Q"][a] for a in keep]); z = np.exp(z - z.max()); return dict(zip(keep, z / z.sum()))
    n["pi_s"], n["pi_p"] = soft(A), soft(n["kept_p"])
    return n


if __name__ == "__main__":
    for sit in ("team dinner", "neighborhood BBQ"):
        n = numbers(sit); f = lambda v: round(float(v), 4)
        print("=====", sit, "| state:", n["state"], "| action:", n["action"])
        print(" state: cos with schema", f(n["r_c"]), "default", f(n["r_0"]), "| narrow theta", f(n["th"]["states"]), "r*", f(n["rs"]["states"]), "exponent", f(n["u_c"]), "ell", f(n["ell_c"]), "| fitted: r*", f(n["rs_fit"]["states"]), "exponent", f(n["u_fit"]), "| default ell", f(n["ell_0"]), "theta0", f(n["th0"]["states"]), "r*0", f(n["rs0"]["states"]))
        print(" action: abstract", n["abs_actions"], "cos", [f(v) for v in n["cos_a"]], "narrow theta", f(n["th"]["actions"]), "r*", f(n["rs"]["actions"]), "ell", [f(v) for v in n["ell_a"]], "lambda", f(n["lam_a"]), "match", [f(v) for v in n["m_a"]], "| default cos", [f(v) for v in n["cos_a0"]], "ell", [f(v) for v in n["ell_a0"]], "lambda0", f(n["lam_a0"]))
        print(" L_c", f(n["L_c"]), "L_0", f(n["L_0"]), "sim", f(n["sim"]), "second model", f(n["sim2"]), "| pair_state", f(n["pair_state"]), "A_fit", {r: f(v) for r, v in n["A_fit"].items()}, "logc_fit", f(n["logc_fit"]), "logc narrow", f(n["logc"]))
        print(" A", {a: f(v) for a, v in n["A"].items()}, "kept pruner", n["kept_p"], "kept simulator", n["kept_s"], "sim*", f(n["sim_star"]))
        print(" Q", {a: f(v) for a, v in n["Q"].items()}, "p_rebuff", f(n["p_rebuff"]), "Q1", f(n["Q1"]), "q", [f(v) for v in n["q"]], "P", [f(v) for v in n["P_joint"]])
        print(" pi_s", {a: f(v) for a, v in n["pi_s"].items()}, "pi_p", {a: f(v) for a, v in n["pi_p"].items()})
