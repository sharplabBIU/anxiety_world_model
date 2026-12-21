"""Figure S7 of the Supplementary Methods (S16, "Inferring which schemas a person holds"): recovery of the set of schemas
that a simulated person holds from their worry prompts and their judgments of which prompts are alike.  Nothing is
simulated here; the numbers are those saved by rr_schema_discovery.py (out/S16_schema_discovery.json).
House style of round 6 (Arial, all text black, short labels; what each panel shows is said in its caption).
Run:  python3 rr_schema_discovery_figure.py
"""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rr_style as S

HERE = pathlib.Path(__file__).resolve().parent
GRID, GREY = "#E6E1D6", "#7A7A7A"
COL = {"narrow": "#C9645A", "physiological": "#3D6E8E", "single": "#C77F16"}
LAB = {"narrow": "four narrower schemas", "physiological": "one of three schemas is general", "single": "one general schema"}


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=3); ax.set_axisbelow(True); ax.yaxis.grid(True, color=GRID, lw=0.8)


if __name__ == "__main__":
    S.rc(13)
    d = json.loads((HERE / "out" / "S16_schema_discovery.json").read_text()); R = d["summary"]; M = d["trials"]; x = np.arange(len(M))
    b0, b1 = d["beta_true"], d["beta_noisy"]
    key = lambda design, name, m: f"{design}|{b0}|{name}|{m}"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    for ax, k, yl in ((axes[0], "exact", "set of schemas recovered"), (axes[1], "pairs", "pairs of prompts placed correctly")):
        for name in d["sets"]:                      # adaptive: solid; random: dashed, open markers; 0 judgments (the texts alone) is common to both
            ax.plot(x, [R[key("random", name, M[0])][k]] + [R[key("adaptive", name, m)][k] for m in M[1:]], lw=2.2, marker="o", ms=5, color=COL[name], label=LAB[name])
            ax.plot(x, [R[key("random", name, m)][k] for m in M], lw=1.8, ls=(0, (4, 2)), marker="o", ms=4, mfc="white", color=COL[name])
        ax.set_ylim(-0.03, 1.03); ax.set_xticks(x); ax.set_xticklabels([str(m) for m in M]); ax.set_xlabel("number of judgments"); ax.set_ylabel(yl); clean(ax)
    axes[1].legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=11.5, loc="center", bbox_to_anchor=(0.5, 0.52), handlelength=1.6)
    ax = axes[2]; lo = 1.0
    for name in d["sets"]:
        mod = [R[key("random", name, M[0])]["held_model"]] + [R[key("adaptive", name, m)]["held_model"] for m in M[1:]]
        wor = [R[key("random", name, M[0])]["held_words"]] + [R[key("adaptive", name, m)]["held_words"] for m in M[1:]]
        ax.plot(x, mod, lw=2.2, marker="o", ms=5, color=COL[name]); ax.plot(x, wor, lw=1.6, ls=":", color=COL[name]); lo = min(lo, min(mod + wor))
    ax.set_ylim(np.floor(lo * 20) / 20 - 0.02, 0.82); ax.set_xticks(x); ax.set_xticklabels([str(m) for m in M]); ax.set_xlabel("number of judgments"); ax.set_ylabel("held-out judgments predicted"); clean(ax)
    for ax, letter in zip(axes, "ABC"): ax.set_title(letter, loc="left", fontsize=17, weight="bold")
    fig.tight_layout(w_pad=2.0)
    S.finish(fig, name="figS7")
    for ext in ("png", "pdf"): fig.savefig(HERE / f"figS7_schema_discovery.{ext}", dpi=300, facecolor="white")
    print("wrote", HERE / "figS7_schema_discovery.png")
