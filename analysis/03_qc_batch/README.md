# Step 03: QC and batch-effect checks — how to rerun

Report: [`reports/03_qc_and_batch_effect_checks.qmd`](../../reports/03_qc_and_batch_effect_checks.qmd)

Flags only: nothing is filtered or corrected. Runtime about 20 minutes on an 8-vCPU, 31 GB RAM machine;
`04_embedding.py` takes ~12 minutes and ~20 GB, the other scripts 1–2 minutes each. Needs step 01 (sex calls,
patient table) and step 02 (composition outliers, for script 08). DecontX is skipped here (see step 04).

## Run
```bash
micromamba run -n scpbmc snakemake step03 --cores 4 --resources mem_gb=28   # targets go BEFORE --resources
micromamba run -n scpbmc python analysis/03_qc_batch/01_cell_qc.py           # one script on its own
micromamba run -n scpbmc quarto render reports/03_qc_and_batch_effect_checks.qmd
```

## Scripts and outputs (in `results/03_qc_batch/` unless stated)
| Script | Plan § | Outputs |
|---|---|---|

| `01_cell_qc.py` | 3.1 | `data/interim/03_cell_qc.parquet` (per cell); `cell_qc/`: `sample_metrics.tsv`, `sample_x_celltype_medians.tsv`, `mad_flags_by_sample_celltype.tsv`, `platelet_signal_by_celltype.tsv`, `malat1_t_subsets.tsv`, figures |
| `02_lineage_markers.py` | 3.2.1–3.2.3 | `data/interim/03_lineage_flags.parquet`; `lineage_markers/`: `thresholds.tsv`, `off_lineage_summary.tsv`, `marker_conflict_summary.tsv`, `marker_conflict_by_sample.tsv`, `flagged_vs_other_library_size.tsv`, `inspect_labels.tsv`, `ambient_vs_source_by_sample.tsv`, figures |
| `04_embedding.py` | 3.3.1–3.3.3 | `data/interim/03_embeddings.h5ad` (obs + obsm); `embedding/`: `hvg_excluded_genes.tsv`, `hvg_genes_unintegrated.tsv`, `pcs_scan.tsv`, `resolution_scan.tsv`, `subsample_stability.tsv`, `arm_comparison.tsv`, `cluster_summary_*.tsv`, `embedding_settings.json` (incl. Harmony convergence), figures |
| `05_batch_effects.py` | 3.3.4 | `embedding/`: `batch_metrics.tsv` (LISI with shuffled reference, batch silhouette), `pc_variance_explained.tsv`, `pseudobulk_pca_variance.tsv`, `pseudobulk_pca_scores.tsv`, figures (incl. `pseudobulk_pca.{png,pdf}`)  |
| `06_artefact_scores.py` | 3.4 | `artefact/`: `gene_sets_used.tsv`, `gene_set_genes.tsv`, `artefact_scores_by_sample.tsv`, `artefact_scores_by_sample_celltype.tsv`, `artefact_global_vs_celltype.tsv`, figures |
| `07_identity_checks.py` | 3.5 | `identity/`: `sex_mixture.tsv`, `label_consistency.tsv`, figures |
| `08_sample_qc_summary.py` | Deliverables | `sample_qc_summary.tsv`, `sample_metric_vs_outcome.tsv`, `issue_register.tsv` (DRAFT), `sample_issue_matrix.tsv`, `figures/` (summary heatmap, outcome strips) |

Parameters: `config/03_qc.yaml`; lineage markers, label → lineage map and HVG exclusion sets in `config/common.yaml`.
Gene sets for 06 are in `data/external/` (git-ignored; source, date and md5 in `data/external/MANIFEST.tsv`). Shared code: `src/nsclc_pbmc/qc.py`, `embedding.py`, `plotting.py`.
Each script writes `results/03_qc_batch/logs/<script>.session.json`.

