"""Round 23 (29 Nov 2026): every quantity behind Tables S3 to S8 of the supplement and the prose of S4 to S6, written as JSON.

The submitted supplement typed these numbers in by hand from the printout of ../world_model_sim.py.  This file computes
them from the model so that they can be regenerated when the model changes, and so that the old numbers can be checked
against the text before they are replaced:
    python rr_core_tables.py                      -> out/core_tables.json        (the current ../world_model_sim.py)
    python rr_core_tables.py backup_r22/parent    -> out/core_tables_r22.json    (the model as it was until round 22)
"""
import sys, json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
src = (HERE / sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
sys.path.insert(0, str(src))
import world_model_sim as wm
assert pathlib.Path(wm.__file__).resolve().parent == src.resolve()
F = float; KEYS = wm.KEYS; A = wm.ACTIONS
nan = lambda v: None if (isinstance(v, float) and np.isnan(v)) or (hasattr(v, "dtype") and np.isnan(v)) else F(v)
out = {"P_SOCIAL": wm.P_SOCIAL, "R_SOCIAL": wm.R_SOCIAL, "keys": KEYS, "actions": A, "K_grid": [k if k else "exact" for k in wm.K_GRID], "C_grid": [F(c) for c in wm.C_GRID]}
out["baseline"] = {k: dict(include={a: F(wm.baseline[k]["include"][a]) for a in A}, policy={a: F(wm.baseline[k]["policy"][a]) for a in A},
                           n_rep=F(wm.baseline[k]["n_rep"]), withdraw=F(wm.baseline[k]["withdraw"]), exposed=F(wm.baseline[k]["exposed"]),
                           bel_painful={a: nan(wm.baseline[k]["bel_painful"][a]) for a in A}, sim_painful={a: nan(wm.baseline[k]["sim_painful"][a]) for a in A},
                           rebuff_believed=F(wm.baseline[k]["rebuff_believed"]), rebuff_simulated=F(wm.baseline[k]["rebuff_simulated"]),
                           impress_represented=F(wm.baseline[k]["impress_represented"])) for k in KEYS}
out["gradient"] = {k: [F(r["withdraw"]) for r in wm.gradient[k]] for k in KEYS}
out["gradient_impress_represented"] = [F(r["impress_represented"]) for r in wm.gradient["social_prune"]]
out["incentive"] = {k: [F(r["exposed"]) for r in wm.incentive[k]] for k in KEYS}
out["precision_sd"] = {k: [F(r["withdraw_sd"]) for r in wm.precision[k]] for k in KEYS}
out["precision_mean"] = {k: [F(r["withdraw"]) for r in wm.precision[k]] for k in KEYS}
out["precision_impress_represented"] = [F(r["impress_represented"]) for r in wm.precision["social_prune"]]
out["precision_n_rep"] = [F(r["n_rep"]) for r in wm.precision["social_prune"]]
out["timing"] = {k: dict(withdraw=[F(r["withdraw"]) for r in wm.timing[k]], exposed=[F(r["exposed"]) for r in wm.timing[k]],
                         q_impress_hat=[F(r["q_impress_hat"]) for r in wm.timing[k]], q_withdraw_hat=[F(r["q_withdraw_hat"]) for r in wm.timing[k]],
                         q_impress_exact=F(wm.timing[k][-1]["q_impress_exact"]), q_withdraw_exact=F(wm.timing[k][-1]["q_withdraw_exact"])) for k in KEYS}
out["prune_onset"] = F(wm.prune_onset()); out["bonus_crossover"] = F(wm.bonus_crossover())
Pb, R = wm.blended("social_sim", 1.0)
out["A_social"] = {a: F(wm.expected_punishment(Pb[a], R)) for a in A}; out["Q_social"] = {a: F(Pb[a] @ R) for a in A}
Pb, R = wm.blended("healthy", 1.0); out["Q_default"] = {a: F(Pb[a] @ R) for a in A}
name = "core_tables.json" if len(sys.argv) == 1 else "core_tables_r22.json"
json.dump(out, open(HERE / "out" / name, "w"), indent=1); print("wrote", name)
