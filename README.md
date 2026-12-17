# Context

This analysis was carried out for [needle.bio](https://needle.bio)
([LinkedIn](https://www.linkedin.com/company/needlebio/)), a company that uses
human immune states to understand and predict immunotherapy outcomes.

It is shared here as a worked example of rapid, dataset-driven analysis.



# Baseline blood immune state and response to immune checkpoint therapy in NSCLC

An independent re-analysis of the public single-cell RNA-seq dataset **GSE285888**: peripheral blood
mononuclear cells (PBMCs) taken **before** immune checkpoint inhibitor (ICI) treatment from 33 patients with advanced
non-small cell lung cancer (Kim *et al.*, *J Immunother Cancer* 2025;13:e011636,
[doi:10.1136/jitc-2025-011636](https://doi.org/10.1136/jitc-2025-011636)).

This work was done by Anna Lorenc for [needle.bio](https://needle.bio)
([GitHub](https://github.com/needlebio), [LinkedIn](https://www.linkedin.com/company/needlebio/)).

**Question.** Does the baseline immune state in blood differ between patients who respond to ICI and patients with
primary resistance, in cell-type composition, cell states or gene expression?

**Approach.** Data audit and QC first; then a patient-level
analysis: pseudobulk differential expression, compositional tests, neighbourhood
differential abundance and pathway activity, each checked against permutation nulls, a handling-artefact covariate and
single-patient influence. The paper's claims are compared only after our own results are recorded.

## Reports

Rendered HTML reports (figures and tables for every step) are attached to the
[latest release](../../releases/latest):
`01_data_description.html`, `02_data_summary.html`, `03_qc_and_batch_effect_checks.html`,
`04_resolving_identified_issues.html`, `06_L1_resp_vs_priR.html`, `06_L1c_resp_vs_priR.html`,
`06_L2_resp_vs_priR.html`, `06_L2_by_celltype_resp_vs_priR.html`.

## Pipeline

| Step | Question | Code`(analysis/)` |
| --- | --- | --- |
| 01 Data description | What is in the deposit? Link samples to the paper's patients | [`01_data_description/`](analysis/01_data_description/) | `01_data_description.qmd` |
| 02 Data summary | Cells per patient, group and cell type; is pseudobulk feasible? | [`02_data_summary/`](analysis/02_data_summary/) | 
| 03 QC and batch checks | Find problems (nothing removed): cell QC, ambient RNA, multiplets, patient effects, handling artefacts, sample identity | [`03_qc_batch/`](analysis/03_qc_batch/) | `reports/03_qc_and_batch_effect_checks.qmd` |
| 04 Cleaning | Flag, then remove; build the cleaned object and the integrated embedding (data freeze) | [`04_cleaning/`](analysis/04_cleaning/) | 
| 06 Biology | Responders vs primary resistance, in layers  | [`06_biology/`](analysis/06_biology/) <br>`06_L1.qmd`, `06_L1c.qmd`, `06_L2.qmd`, `06_L2_by_celltype.qmd` |

Step 06 runs in **layers** that work the same way for any contrast; contrasts used here are defined in
`config/06_biology.yaml` (primary: `resp_vs_priR`, CR + AR vs priR).

| Layer | Content |
| --- | --- |
| L0 shared input | frozen-data check and pseudobulk builder (patient × cell type), cell-type hierarchy, resource snapshots (PROGENy, CollecTRI, MSigDB), kNN graph |
| L1 contrast analyses | **a** variance partitioning (variancePartition); **b** composition (propeller, sccomp) and ratios of cell-type groups (limma, beta-binomial); **c** neighbourhood differential abundance (Milo; neighbourhoods built in Python with the miloR/pertpy algorithm, tested with edgeR in R); **d** pseudobulk DE (PyDESeq2) with group-label permutations |
| L2 interpretation | **a** gene checks (Cook's distance, leave-one-patient-out, nuisance genes); **b** pathway and TF activity (decoupler ULM/GSEA with a permutation null); **d** synthesis per finding: robust / model-dependent / exploratory, artefact checks, candidate explanations |

Models: primary `~ group`; check model `~ artefact_ex_vivo + group` (D-049). Cell types are CellTypist
`Immune_All_High` / `Immune_All_Low` labels; profiles need ≥ 50 cells (D-041).


## Repository layout

| What | Where |
| --- | --- |
| Analysis scripts (thin, numbered; jupytext `py:percent`) | `analysis/<NN_step>/` |
| Shared Python package | `src/nsclc_pbmc/` (install with `pip install -e .`) |
| R helpers | `R/` |
| Tests (pytest; synthetic data) | `tests/` |
| Settings | `config/common.yaml` and one file per step |
| Workflow | Snakemake: `workflow/Snakefile`, `workflow/rules/NN_*.smk` |
| Environments | `environment/`: `environment.yml` (main, `scpbmc`), `r_biology.yml` (R statistics), `scpbmc_milo.yml` (pertpy cross-check), `ambient_r.yml` (DecontX check); lock files next to each |
| Report sources | `reports/*.qmd` (Quarto) |
| Methods, results, data card | `docs/methods.md`, `RESULTS.md`, `docs/data_card.md` |
| Paper-derived metadata (transcribed or digitised) | `data/metadata/` |

`data/` (except `data/metadata/` and the `MANIFEST.tsv` files with md5 checksums) and `results/` are not in git.

## Reproducing the analysis

### 1. Environments
```bash
micromamba create -y -f environment/environment.yml          # or the exact lock: environment/conda-explicit.txt
micromamba run -n scpbmc pip install -e . --no-deps
micromamba create -y -f environment/r_biology.yml            # step 06 R statistics
```

### 2. Inputs (`data/raw/`)
The pipeline expects three files; md5 checksums of the versions analysed are in
[`data/raw/MANIFEST.tsv`](data/raw/MANIFEST.tsv) and [`docs/data_card.md`](docs/data_card.md). Paper-only metadata requires also the paper. Construction of anndata object and annotation with CellTypist was done upstream of this repo (see `docs/data_card.md:10-18`).

- `GSE285888_RAW.tar` from [GEO GSE285888](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE285888):
  expression matrix `GSM8712033_matrix.txt.gz` and cell metadata `GSM8712033_metadata.csv.gz`.
- `ingested.h5ad`: the GEO counts as a sparse **cells × genes** AnnData, `X` = raw integer counts, with the GEO cell
  metadata in `obs` (e.g. `orig.ident`, `nCount_RNA`, `nFeature_RNA`, `SubType`, `irAE`, `SampleID`, `umap1`, `umap2`;
  plus `sample_id`) and the author UMAP in `obsm["X_umap"]`.
- `annotated.h5ad`: the same cells; `layers["counts"]` = raw counts, `X` = `normalize_total(target_sum=1e4)` +
  `log1p`, and CellTypist predictions (per cell, no majority voting) from the public models `Immune_All_High`,
  `Immune_All_Low` and `COVID19_HumanChallenge_Blood` in `obs` columns `celltypist_<model>`.

Step 01  checks these structures and reports any deviation.

### 3. Run
```bash
micromamba run -n scpbmc snakemake step01 --cores 4 --resources mem_gb=28    # then step02, step03, step04
micromamba run -n scpbmc snakemake step06_L1 --cores 8 --resources mem_gb=28 quarto=1
micromamba run -n scpbmc snakemake step06_L1c step06_permutations --cores 8 --resources mem_gb=28 quarto=1
micromamba run -n scpbmc pytest                                               # unit tests
```
Steps 01–04 take about 30 minutes on an 8-vCPU, 31 GB RAM machine; the step-06 permutations take several hours. Each
script writes a session log (date, git commit, input md5, package versions) next to its results. The step-04 objects
are checked against the md5 values in `data/processed/MANIFEST.tsv` before step 06 runs.

The Suppl. Fig. 1A image used to digitise the paper's per-patient bars is not included (journal figure); its
digitised output `data/metadata/suppfig1A_proportions.tsv` is, and the pipeline uses it directly. Similarily, paper-only metadata has to be read by hand (`data/metadata/patients_paper.tsv` was copied out by hand from paper Fig. 1B)

## Limitations

- 33 patients (28 in the primary contrast): power is limited, and results are associations at baseline, not
  treatment effects or predictors.
- Clinical covariates rest on sample-to-patient links inferred from the paper's figures.
- Cell types are CellTypist predictions, not the authors' annotation. As mitochondrial/ribosomal genes are removed, some QC checks/reproducing the authors analysis is not possible.




## Key results

Full list with evidence: [`RESULTS.md`](RESULTS.md). Decisions and reasons: [`docs/methods.md`](docs/methods.md).

- **Metadata audit.** A likely **sample-label swap between two patients (P17/P18)** in the paper's figures, found by
  matching per-sample cell-type proportions to the published per-patient bars and resolved by genetic sex; and an
  **irAE label** for one patient that the paper's own sources contradict.

  ![Paper Suppl. Fig. 1A bars next to the linked samples](figures/patient_linking_suppfig1A.png)
  *For each paper patient, the digitised paper bar (left) next to the cell-type proportions of the linked sample
  (right); labels give sex as paper|data. With P17 and P18 assigned by sex (D-007), paper and data agree on sex for
  all patients and the proportions match closely.*
- **Sample identity.** One female sample carries 2–4× more chrY signal than the other female samples, compatible with
  a small admixture of male cells; the affected cells are flagged and left out.
- **Data quality** is otherwise good: multiplets, red cells, platelets, ambient RNA and low-quality cells are each
  below 1 % of cells; no sample is excluded and counts are left uncorrected (ambient-RNA correction was tested and did
  not change detection-based readings).
- **A handling signature confounds the comparison.** An ex vivo activation score is shared across cell types and is
  lower in responders. With no processing dates, handling and biology cannot be separated, so it is used as a check
  covariate rather than regressed out.

  ![Artefact scores per sample by response group](figures/artefact_scores_by_response.png)
  *Per-patient artefact scores by response group (one point = one patient). First panel: the ex vivo activation
  score used as the check covariate.*

- **Composition does not differ.** No coarse (4 tested) or fine (13) cell type and no ratio of cell-type groups (14)
  differs between responders and primary resistance at FDR < 0.1 (propeller; limma and beta-binomial for ratios). The
  response group explains little expression variance (about 1.5 % per cell type) and goes with irAE category.

- **No differentially abundant cell neighbourhood** between responders (CR + AR, n = 15) and primary resistance
  (n = 13), at three neighbourhood sizes and with irAE or handling covariates. A synthetic positive control shows the
  power limits of this design; modest or state-restricted shifts are not excluded.

  ![Milo log fold change per neighbourhood](figures/milo_logfc_by_label.png)
  *Milo: log fold change per neighbourhood (responders vs primary resistance), by majority cell type. No neighbourhood
  reaches spatial FDR < 0.1 (all grey).*

- **Expression differences sit mainly in monocytes and are entangled with handling.** Pseudobulk DE (PyDESeq2) finds
  more hits than the label permutations give by chance in classical (121 genes) and non-classical monocytes (193),
  CD16− NK cells (48) and MAIT cells (19); B cells and most T-cell types have few or none. In most cell types the hits
  change when the ex vivo activation score is added to the model.
  
- **Few findings pass every check.** After the gene checks (leave-one-patient-out, nuisance genes, expression in other
  cell types) and the handling-adjusted model, 145 genes are robust, 130 of them in non-classical monocytes (75 higher
  and 55 lower in responders), and 140 are model-dependent. Of 1,051 pathway and TF findings, one is robust (lower
  PROGENy p53 activity in MAIT cells of responders), four are model-dependent and the rest are exploratory, including
  TF activities that shift the same way in many cell types (e.g. SMAD3 lower in responders in 8 of 13).



## Copyright, licence and citation
Copyright © 2026 Needle.bio. Developed by Anna Lorenc at Needle.bio.

- Code: [Apache-2.0](LICENSE). Redistributions and derivative works must keep the attribution in [`NOTICE`](NOTICE).

- Text, figures and reports: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Credit as
  "Needle.bio (A. Lorenc), re-analysis of GSE285888, (https://github.com/AnnaLorenc/nscl-reanalysis-public)"

- External data are not covered by these licences and stay under their original terms: the GEO dataset GSE285888,
  the published paper, and the values transcribed or digitised from it (`data/metadata/`, and the paper bars in the
  Suppl. Fig. 1A comparison figure).

To cite this repository, see [`CITATION.cff`](CITATION.cff). Data: GEO GSE285888 (Kim *et al.* 2025); please cite the
original study when using these data.