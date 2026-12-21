# anxiety_world_model

Code for the simulations and analyses of the article "A World-Model Theory of Trait Anxiety" and its Supplementary Methods. No data from participants are involved: every figure and number is computed by the scripts in this repository.

## Requirements

Python 3 with NumPy, SciPy and Matplotlib. The figures are set in Arial.

The sentence embeddings of every text used in the worked examples are saved in `rr/out/` (`embeddings_all-mpnet-base-v2.npz`, `embeddings_all-MiniLM-L6-v2.npz`, `embeddings_texts.json`, `S18_features.json`), so nothing has to be downloaded to run the analyses. Recomputing the embeddings (`rr/schema_embed.py`) also needs the Sentence-Transformers library.

## Layout

- `world_model_sim.py`: the model. One situation of the one-step social-event task, the four simulated agents, and the simulations (Supplementary Methods S1 to S6).
- `make_figures.py`, `sensitivity.py`, `learning_residue_sim.py`: figures and analyses that use the model directly.
- `rr/`: the analyses and figures added in revision. These scripts import the model from the folder above.
- `rr/out/`: the saved embeddings. The analysis scripts write their results here.

## What computes what

Main text

| Item | Script |
| --- | --- |
| Figure 1 (the generative model) | `rr/rr_fig1_framework.py` |
| Figures 2, 4 and 6 (schema content and policy; generalization; simulation and pruning) | `rr/rr_make_figures.py`, which runs `make_figures.py` with the labels of the revision |
| Figure 3 (recognizing a schema in a situation) | `rr/rr_fig3_categorization.py` |
| Figure 5 (recovering the set of schemas that generated a person's instances) | `rr/rr_schema_sets.py` (results), `rr/rr_schema_sets_figure.py` (figure) |

Supplementary Methods

| Section | Script |
| --- | --- |
| S2 to S4: content of the schemas and how a schema is applied to the task (Tables S1 and S2) | `rr/schema_content.py`, `rr/schema_recognition.py` |
| S3: numbers of the running example | `rr/supplement_round87.py` |
| S3: schemas kept apart compared with a blend of their content | `rr/rr_blend_vs_readings.py` (the blended model is `rr/backup_r27/world_model_sim.py`) |
| S4 to S6: values of the simulations (Tables S3 to S6) | `rr/rr_core_tables.py` |
| S7: sensitivity to the hand-set parameters (Table S7, Figure S1) | `sensitivity.py`, then `rr/rr_sensitivity_noise.py` |
| S8: parameter recovery (Table S8, Figure S2) | `rr/rr_recovery_bayes.py` |
| S9 to S11: sampling floor, time pressure, and the planner that integrates over uncertainty (Tables S9 and S10, Figures S3 and S4) | `rr/rr_analyses.py`, with the model variants in `rr/wm_variants.py` |
| S12: general and specific schemas (Figure S5; Figure 5 of the main text) | `rr/rr_general_schema.py`, `rr/rr_schema_sets.py` |
| S13: from text to a schema (Tables S11 to S13) | `rr/schema_parse.py`, `rr/schema_embed.py`, `rr/schema_features.py`, `rr/schema_recognition.py` |
| S14: model recovery against a similarity-blind model (Tables S14 and S15) | `rr/rr_model_recovery.py` |
| S15: a learner that takes its expectations from the world model (Tables S16 and S17) | `learning_residue_sim.py` |
| S16: measurement designs (Figure S6) | `rr/rr_fig6_methods.py` |
| S16: inferring which schemas a person holds (Figure S7) | `rr/rr_schema_discovery.py` (results), `rr/rr_schema_discovery_figure.py` (figure) |
| Figures S1 to S5 | `rr/rr_supp_figures.py`, from the results that the analysis scripts save |

`rr/rr_style.py` holds the style shared by all figures.

## Running

Run the scripts of the top folder from the top folder, and the scripts of `rr/` from `rr/`, for example:

```
python sensitivity.py
cd rr
python rr_sensitivity_noise.py
python rr_supp_figures.py
```

Run the analyses before the figures that draw their results:

- `rr/rr_sensitivity_noise.py` after `sensitivity.py`;
- `rr/rr_supp_figures.py` after `sensitivity.py`, `rr/rr_sensitivity_noise.py`, `rr/rr_recovery_bayes.py`, `rr/rr_analyses.py` and `rr/rr_general_schema.py`;
- `rr/rr_schema_sets_figure.py` after `rr/rr_schema_sets.py`;
- `rr/rr_schema_discovery_figure.py` after `rr/rr_schema_discovery.py`.

All simulations are seeded. A full run takes about half an hour on a laptop, most of it in `rr/rr_schema_discovery.py`.

## A note on numbering

The comments inside the scripts were written across several drafts, and the section, table and figure numbers they mention are those of the draft in which each script was written. The tables above give the numbers of the final article and Supplementary Methods.
