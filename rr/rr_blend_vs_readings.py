"""Round 28: readings of a task (the current model) against a blend of contents (the model until round 27; backup_r27/world_model_sim.py).
At intermediate similarity the two give similar mean behavior; with few simulated outcomes the readings give behavior that varies
more from one encounter to the next, because each simulated outcome is drawn under one reading.  Writes out/S3_blend_vs_readings.json.
Run:  python rr_blend_vs_readings.py"""
import json, pathlib, importlib.util
HERE = pathlib.Path(__file__).resolve().parent
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
blend = load(HERE / "backup_r27" / "world_model_sim.py", "wm_blend"); read = load(HERE.parent / "world_model_sim.py", "wm_readings")
res = {"sim": 0.5, "n": 4000, "K": {}}
for K in (1, 8, None):
    a, b = blend.simulate("social_sim", s=0.5, K=K, n=4000), read.simulate("social_sim", s=0.5, K=K, n=4000)
    res["K"][str(K)] = {"blend": {"withdraw": float(a["withdraw"]), "sd": float(a["withdraw_sd"])}, "readings": {"withdraw": float(b["withdraw"]), "sd": float(b["withdraw_sd"])}}
res["prune_onset"] = {"blend": float(blend.prune_onset()), "readings": float(read.prune_onset())}
json.dump(res, open(HERE / "out" / "S3_blend_vs_readings.json", "w"), indent=1); print(res)
