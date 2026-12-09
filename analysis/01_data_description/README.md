# Step 01: Data description — how to rerun

Report: [`reports/01_data_description.qmd`](../../reports/01_data_description.qmd)

Runtime: about 6 minutes on an 8-vCPU, 31 GB RAM machine. Peak memory per script: about 8–12 GB.
No GPU needed.

## 1. One-time setup
```bash
# from the repository root
# Environment (≈10 min)
micromamba create -y -f environment/environment.yml
# exact versions instead: micromamba create -y -n scpbmc -f environment/conda-explicit.txt \
#   && micromamba run -n scpbmc pip install -r environment/requirements.lock

# Project code (src/nsclc_pbmc) as an editable package
micromamba run -n scpbmc pip install -e . --no-deps

# Jupyter kernel "Python (scpbmc)"
micromamba run -n scpbmc python -m ipykernel install --user --name scpbmc --display-name "Python (scpbmc)"
```

## 2. Inputs
See "Inputs" in the top-level [`README.md`](../../README.md): the GEO archive `GSE285888_RAW.tar`, and
`ingested.h5ad` / `annotated.h5ad` built from it, all placed in `data/raw/`.
- `data/raw/MANIFEST.tsv` lists the md5 of each input; `01_object_check.py` rewrites it, so compare with `git diff data/raw/MANIFEST.tsv` (no change = same inputs).
- `data/metadata/patients_paper.tsv` (in git) was transcribed by hand from paper Fig. 1B and Suppl. Table 1 (see its `source` column). It is an input, not generated.

## 3. Run
Everything, in dependency order (Snakemake skips steps whose outputs are up to date):
```bash
micromamba run -n scpbmc snakemake step01 --cores 4 --resources mem_gb=28
# force a full rerun:            add --forceall
# show what would run, no run:   add -n
```
One script on its own (from the repo root):
```bash
micromamba run -n scpbmc python analysis/01_data_description/05_umaps.py
```
Interactively: open the `.py` in JupyterLab → right-click → *Open With → Notebook* (jupytext pairing; kernel "Python (scpbmc)"). Only the `.py` is committed.

Render the report:
```bash
micromamba run -n scpbmc quarto render reports/01_data_description.qmd
```

## 4. Scripts and outputs
| Script | Plan § | Outputs |
|---|---|---|
| `01_object_check.py` | 1.0–1.1 | `results/01_data_description/object_check.{md,tsv}`, `data/raw/MANIFEST.tsv` |
| `02_obs_dictionary.py` | 1.2 | `obs_dictionary.tsv`, `obs_consistency.tsv`, `sample_label_table.tsv` |
| `03_patient_table.py` | 1.3 | `data/metadata/patients.tsv`, `data/metadata/data_dictionary.tsv`, `patient_reconciliation.tsv` |
| `04_annotation_inventory.py` | 1.4 | `annotation/labels_*.tsv`, `annotation/crosstab_*`, `annotation/populations_to_scrutinise.tsv`, `annotation/{counts,proportions}_sample_x_{high,low}.tsv` |
| `05_umaps.py` | 1.2 figure, 1.5 | `figures/umap_*.{png,pdf}`, `figures/bar_celltypist_high_per_patient`, `figures/01_suppfig1_comparison{,_markers}` |
| `06_gene_name_audit.py` (DRAFT) | 1.1 | `gene_name_audit/{alias_hits,top_genes_overall,top_genes_per_sample,expected_genes_rank,odd_gene_names}.tsv` |
| `07_sample_sex.py` (DRAFT) | 1.3 Step A | `sex_calls.tsv` |
| `08_digitise_suppfig1A.py` (DRAFT) | 1.3 Step B | `data/metadata/suppfig1A_proportions.tsv` (reads `docs/paper/suppfig1A_bars.png`, not included; skipped if absent, the output TSV is in git) |
| `09_link_patients.py` (DRAFT) | 1.3 Step B | `data/metadata/patients_links.tsv`, `patient_link/{constrained/,proportions_only/,links_constrained_vs_proportions_only.tsv}` (each run folder: `distance_matrices/`, `distance_matrix_all.tsv`, `link_comparison.{png,pdf}`, `distance_heatmap.{png,pdf}`; `proportions_only/` is the sensitivity run from the cell proportions alone, with response, irAE and sex only reported); uses the PROVISIONAL mapping `data/metadata/suppfig1A_celltype_mapping.tsv` |

Each script writes `results/01_data_description/logs/<script>.session.json` (date, git commit, input md5, package versions).
Parameters: shared ones (paths, seed, paper numbers, colours) in `config/common.yaml`, step 01 ones (markers, UMAP, sex, digitisation, linking) in `config/01_describe.yaml`; shared code in `src/nsclc_pbmc/`. A rule reruns when its script, the two config files or the `src` modules the script imports change.

`results/` and rendered reports are not in git.
