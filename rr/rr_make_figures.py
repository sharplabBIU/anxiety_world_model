"""Regenerate the four manuscript figures with the reference agent relabelled "Normative"
(Reviewer #4, minor comment 4).  The parent make_figures.py is read, not modified: its text is
copied with the label strings below replaced, saved here as make_figures_rr.py, and run with
this folder as the working directory, so every output lands in rr/.

  python rr_make_figures.py            relabelled figures
  python rr_make_figures.py --check    regenerate the originals instead (no relabelling) into
                                       rr/check_original/, to confirm they reproduce exactly

Round 6 (Paul, 25 Nov 2026): every figure in Arial with all text black and short labels (rr_style.py).  Labels are
shortened and blackened when a figure is saved (SHORTEN below), the agents' legend names are shortened, and the cell
values of the Figure 2 heat maps are black on a lighter grey scale.  Figure 1 is no longer drawn here: it is
rr_fig1_framework.py, which adds learning.

The two modes must run in separate processes: make_figures.py rescales every font when it is
executed, so executing it twice in one process would scale the fonts twice.
"""
import sys, os, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import world_model_sim as W

REPL = [
    ('"Causal knowledge $P_{i,c,a}(s\')$:\\nhealthy & achievement"', '"Causal knowledge $P_{i,c,a}(s\')$:\\nnormative & achievement"'),
    ('label="healthy agent"', 'label="normative agent"'),
    ('ax.set_xticklabels(["healthy", "achievement", "social\\nsimulator", "social\\npruner"]', 'ax.set_xticklabels(["normative", "achievement", "social\\nsimulator", "social\\npruner"]'),
    ('SHORT = {"healthy": "healthy",', 'SHORT = {"healthy": "normative",'),
    ('"same transitions as healthy,\\ndifferent reward function"', '"same transitions as normative,\\ndifferent reward function"'),    # round 4: similarity is the posterior probability of category membership (Eq. 4), not an exponential of distance
    ('sub="belief category $\\\\phi_{i,c}$;  steepness $\\\\lambda_{i,c}$"', 'sub="belief categories $\\\\phi_{i,c}$: likelihood $p_i(x\\\\,|\\\\,c)$, prior $p_i(c)$"'),
    ('("1", "$\\\\mathit{sim}_k = \\\\exp(-\\\\lambda_{i,c}\\\\, d_k),\\\\;\\\\; d_k = d(x_k,\\\\phi_{i,c})$", "how far the domain beliefs apply to this situation")',
     '("1", "$\\\\mathit{sim}_k = p_i(c\\\\,|\\\\,x_k) \\\\propto p_i(x_k\\\\,|\\\\,c)\\\\,p_i(c)$", "how probable it is that this situation is an instance of the belief category")'),
    ('"applied beliefs: domain beliefs integrated with a default"', '"applied beliefs: domain beliefs integrated with the task as instructed"'),
    # round 21: sharpness is the precision of the Dirichlet over features obtained from text (schema_features.py)
    ('ELLS = {"narrow": 0.6, "wide": 2.5}', 'ELLS = {"narrow": _SR.NARROW, "broad": _SR.BROAD}   # schema sharpness as a multiple of the value fitted to the described instances (round 28; Supplementary S3 and S15)'),
    ('s_vals = [np.exp(-d / ell) for _, d in SITUATIONS]',
     # round 21: the features of the six situations are computed from their descriptions (normalized similarities to the
     # topics), and similarity is the posterior of Eq. 4 under the Dirichlet likelihood; the alternative is the default schema
     # round 28: the likelihood is on the embedding of the description (schema_recognition.py); alternatives are the default schema and none of my schemas
     's_vals = [_REC["sim"](_SF.SITUATIONS[k_], ell) for k_ in _SF.FIG4A]; print("Fig 4A sims", name, [round(v, 3) for v in s_vals])'),
    ('SITUATIONS = [("office\\nparty", 0.0),', 'import schema_features as _SF, schema_recognition as _SR; _REC = _SR.load()\nSITUATIONS = [("office\\nparty", 0.0),'),
    ('label=f"{name} ($\\\\ell$ = {ell})", **styles[name])', 'label=name, **styles[name])'),
    ('"wide": dict(color=COL["social_sim"], ec=INK, lw=0.5)}', '"broad": dict(color=COL["social_sim"], ec=INK, lw=0.5)}'),
    ('ax.set_xlabel("situations, increasingly distant from the feared category")', 'ax.set_xlabel("situations sharing fewer features with the feared category")'),
    ('title="generalization width"', 'title="breadth of the belief category"'),
]

REPL += [   # round 6: black cell values on a lighter grey scale; tighter canvases, so that text prints larger at page width
    ('ax.imshow(M, cmap="Greys", vmin=0, vmax=1, aspect="auto")', 'ax.imshow(M, cmap="Greys", vmin=0, vmax=1.9, aspect="auto")'),
    ('color="white" if M[i, j] > 0.55 else INK)', 'color="black")'),
    ('def agent_legend(fig, y, keys=KEYS, ncol=4, fs=13):', 'def agent_legend(fig, y, keys=KEYS, ncol=4, fs=16.5):'),
    ('def panel_label(fig, x, y, s): fig.text(x, y, s, fontsize=23.5, weight="bold", color=INK)', 'def panel_label(fig, x, y, s): fig.text(x, y, s, fontsize=19, weight="bold", color=INK)'),
    # Figure 4 (generalization)
    ('fig = plt.figure(figsize=(20, 6.8))', 'fig = plt.figure(figsize=(17, 5.4))'),
    ('wspace=0.3, left=0.05, right=0.985, top=0.78, bottom=0.22)', 'wspace=0.3, left=0.06, right=0.985, top=0.79, bottom=0.2)'),
    ('ax.legend(frameon=False, fontsize=11.5, loc="upper right", title="breadth of the belief category", title_fontsize=11.5, labelspacing=1.0, handlelength=2.2); _clean(ax)',
     'ax.legend(frameon=False, fontsize=14.5, loc="upper right", ncol=3, columnspacing=1.4, handlelength=1.8, borderaxespad=0.1); _clean(ax)'),
    ('panel_label(fig, 0.012, 0.9, "A"); panel_label(fig, 0.345, 0.9, "B"); panel_label(fig, 0.675, 0.9, "C")', 'panel_label(fig, 0.012, 0.835, "A"); panel_label(fig, 0.432, 0.835, "B"); panel_label(fig, 0.722, 0.835, "C")'),
    ('gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1, 1],', 'gs = fig.add_gridspec(1, 3, width_ratios=[1.75, 1, 1],'),
    ('ax.set_xticklabels([n for n, _ in SITUATIONS], fontsize=9.5)', 'ax.set_xticklabels([n for n, _ in SITUATIONS], fontsize=8.8)'),
    ('agent_legend(fig, 0.985)', 'agent_legend(fig, 0.955)'),
    # Figure 5 (simulation and pruning)
    ('ax.set_xticklabels(["normative", "achievement", "social\\nsimulator", "social\\npruner"], fontsize=11)', 'ax.set_xticklabels(["normative", "achievement", "social\\nsimulator", "social\\npruner"], fontsize=9.3)'),
    ('ax.legend(frameon=False, fontsize=10.5, loc="center right", labelspacing=1.0, handlelength=2.2); _clean(ax)', 'ax.legend(frameon=False, fontsize=14, loc="center right", labelspacing=0.8, handlelength=1.8); _clean(ax)'),
    ('hspace=0.5, wspace=0.9, left=0.05, right=0.985, top=0.9, bottom=0.08)', 'hspace=0.5, wspace=1.0, left=0.055, right=0.985, top=0.875, bottom=0.08)'),
    ('for lab, xx, yy in [("A", 0.012, 0.93), ("B", 0.345, 0.93), ("C", 0.675, 0.93), ("D", 0.18, 0.47), ("E", 0.51, 0.47)]: panel_label(fig, xx, yy, lab)',
     'for lab, xx, yy in [("A", 0.012, 0.915), ("B", 0.345, 0.915), ("C", 0.675, 0.915), ("D", 0.18, 0.455), ("E", 0.51, 0.455)]: panel_label(fig, xx, yy, lab)'),
    ('agent_legend(fig, 0.965)', 'agent_legend(fig, 0.975)'),
]
REPL += [   # round 19: "belief" is kept for what a person says; the legend of Figure 5B names the schemas
    ('for k, lab in [("social_sim", "social beliefs"), ("healthy", "default beliefs")]:', 'for k, lab in [("social_sim", "social schema"), ("healthy", "default schema")]:'),
]
AGENT_LABELS = {"healthy": "Normative", "achievement": "Achievement", "social_sim": "Social simulator", "social_prune": "Social pruner"}
FONT_SCALE_RR = 1.45
SHORTEN = {
    "fig2_core_beliefs": {
        # round 34 (Paul, 30 Nov 2026): what the person holds carries i, the situation k, and transitions are conditionals
        "Causal knowledge $P_{i,c,a}(s')$:\nnormative & achievement": "$P_{i,c,k}(s'\\,|\\,s, a)$: normative, achievement",
        "Causal knowledge $P_{i,c,a}(s')$:\nsocially undesirable": "$P_{i,c,k}(s'\\,|\\,s, a)$: social",
        "$R_{i,c}(s')$": "$R_{i,c,k}(s')$",
        "$p(a \\in M_k)$": "$p(a \\in M_{i,k})$",
        "Intrinsic reward function $R_{i,c}$": "Intrinsic reward",
        "Policy ($K$ = 8 simulations)": "Policy",
    },
    "fig3_generalization": {
        "How many situations the beliefs reach": "Breadth of the schema",
        "situations sharing fewer features with the feared category": "situation",      # round 28: similarity of embeddings, not shared features; the six are not ordered by it exactly
        "$\\pi(\\mathrm{withdraw})$, socially undesirable simulator": "$\\pi(\\mathrm{withdraw})$",
        "normative agent": "normative",
        "similarity of this situation to the feared category, $\\mathit{sim}$": "similarity, $\\mathit{sim}$",
        "Subjective uncertainty\n(exact planning)": "Subjective uncertainty",
        "confidence in the beliefs, $\\kappa_{i,c}$\n(higher $\\kappa_{i,c}$ = lower subjective uncertainty)": "confidence, $\\kappa_{i,c}$",
        "SD of $\\pi(\\mathrm{withdraw})$ across encounters": "SD of $\\pi(\\mathrm{withdraw})$",
    },
    "fig4_simulation_pruning": {
        "What planning dwells on: the rebuff after impressing": "Simulating the rebuff",
        "believed probability (open) /\nshare of simulations (filled)": "probability",
        "Value of impressing estimated with $K$ simulations": "Value of impressing",
        "simulations per action, $K$": "simulations, $K$",
        "Time to simulate and behavior": "Time pressure",
        "The pruning rule": "Pruning rule",
        "anticipated punishment  $-\\sum_{s'} P_{k,a}(s')\\min(R_k(s'),0)$": "anticipated punishment",
        "Incentive test: a prize for impressing": "Incentive test",
        "bonus added to impress / banter": "bonus",
    },
}


def _install_style(ns):
    """Arial, black text and short labels for the figures drawn by the copied make_figures source."""
    import matplotlib
    from matplotlib.figure import Figure
    import rr_style as S
    matplotlib.rcParams.update({"font.family": "Arial", "mathtext.fallback": "stixsans", "font.size": 13 * FONT_SCALE_RR / 1.2})
    ns["FONT_SCALE"] = FONT_SCALE_RR
    orig = Figure.savefig
    def savefig(self, fname, *a, **k):
        key = pathlib.Path(str(fname)).stem
        if not getattr(self, "_rr_styled", False):
            S.finish(self, SHORTEN.get(key), key); self._rr_styled = True
        return orig(self, fname, *a, **k)
    Figure.savefig = savefig


def run(relabel, outdir):
    src = (HERE.parent / "make_figures.py").read_text()
    if relabel:
        for k_, lab_ in AGENT_LABELS.items(): W.AGENTS[k_]["label"] = lab_
        for a, b in REPL:
            assert a in src, f"label string not found: {a}"
            src = src.replace(a, b)
        (HERE / "make_figures_rr.py").write_text(src)
    outdir.mkdir(exist_ok=True); os.chdir(outdir)
    ns = {"__name__": "make_figures_rr"}
    exec(compile(src, "make_figures_rr.py", "exec"), ns)
    if relabel: _install_style(ns)
    for f in (("figure2", "figure3", "figure4_merged") if relabel else ("figure1", "figure2", "figure3", "figure4_merged")): ns[f]()
    os.chdir(HERE)

if __name__ == "__main__":
    if "--check" in sys.argv:
        run(False, HERE / "check_original"); print("wrote unrelabelled figures to", HERE / "check_original")
    else:
        run(True, HERE); print("wrote fig2_core_beliefs, fig3_generalization, fig4_simulation_pruning (.png/.pdf) to", HERE)
