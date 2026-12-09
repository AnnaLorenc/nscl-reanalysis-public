# Step 02: Data summary — how to rerun

Report: [`reports/02_data_summary.qmd`](../../reports/02_data_summary.qmd)

Runtime: under a minute. Works on small per-sample tables from step 01 (no `.h5ad` is loaded), so step 01 must have run.

## Run
```bash
micromamba run -n scpbmc snakemake step02 --cores 4 --resources mem_gb=28   # targets go BEFORE --resources
micromamba run -n scpbmc python analysis/02_data_summary/01_design_tables.py   # one script on its own
micromamba run -n scpbmc quarto render reports/02_data_summary.qmd
```

## Scripts and outputs (all in `results/02_data_summary/`)
| Script | Plan § | Outputs |
|---|---|---|
| `01_design_tables.py` | 2.1 | `patient_covariates.tsv`, `provisional_links.tsv`, `patients_by_group.tsv`, `crosstab_response_x_irae.tsv`, `crosstab_outcome_x_covariate.tsv` (column `analysable`), `association_tests.tsv`, `figures/design_matrix` |
| `02_cell_counts.py` | 2.2 | `patients_cell_count_flags.tsv`, `figures/cells_per_patient`, `figures/heatmap_patient_x_celltype_{high,low}`, `feasibility_matrix.tsv`, `feasibility_by_arm.tsv`, `feasibility_failures.tsv` (column `min_cells`: main and strict threshold) |
| `03_composition.py` | 2.3 | `proportions_groups_{data,paper}.tsv`, `composition_outliers.tsv`, `figures/composition_by_{response,irae}` |

Parameters: `config/02_summary.yaml` (thresholds: D-008, D-009, D-010) and `config/common.yaml`. Paper covariates come through the sample ↔ paper-patient links of step 01 (`data/metadata/patients_links.tsv`; D-007, D-012). The paper panels of the composition figures are a reconstruction from the digitised Suppl. Fig. 1A bars, grouped with `data/metadata/paper_comparison_celltype_mapping.tsv` (provisional).
Each script writes `results/02_data_summary/logs/<script>.session.json`.

