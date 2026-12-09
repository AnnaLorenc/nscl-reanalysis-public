# Data card

## Source
- GEO **GSE285888** (single sample GSM8712033), Kim GD *et al.*, *J Immunother Cancer* 2025;13:e011636, doi:10.1136/jitc-2025-011636.
- Baseline (pre-ICI) PBMCs, 33 patients with advanced NSCLC, 10x Genomics 3′ v3.1.
- Inputs: the GEO archive and two `.h5ad` files built from it (see README, Inputs; md5 in `data/raw/MANIFEST.tsv`).

| File | md5 | Content |
|---|---|---|
| `GSE285888_RAW.tar` | `6b73d0507db2c573fbbea406e5376fee` | GEO matrix (text) + author cell metadata |
| `ingested.h5ad` | `05b7cad4711f32ae0c8ac0f307920334` | counts in `X` (int32), GEO metadata, author UMAP |
| `annotated.h5ad` | `916b02c3bcb68b9f33a21e68ad865eea` | `X` = log1p(normalise_total 1e4); `layers["counts"]` = ingested `X`; + 3 CellTypist label columns |

## Processing as received (verified in step 01)
- Author pipeline (paper): Cell Ranger 7.1.0 → CellBender 0.2.2 → filters 200–5,000 genes, < 20,000 UMI, < 10 % mito → DoubletFinder → Seurat.
- The deposited counts are the authors' **post-QC** matrix: all 222,144 cells lie inside the gene/UMI filters (227–19,671 UMI; 201–4,903 genes). Counts are integers.
- **Mitochondrial and ribosomal genes were removed** before deposition (D-001). 28,911 genes, symbols only.
- File preparation (not by the authors): normalisation + log1p in `annotated.h5ad` (verified exact), CellTypist labels (`Immune_All_High`, `Immune_All_Low`, `COVID19_HumanChallenge_Blood`; no confidence scores). No filtering, no batch correction.

## Size
- 222,144 cells × 28,911 genes; 33 patients (2,143–10,374 cells each, median 6,885).

## Labels
- Response (`SubType`): CR 7, DR (= AR) 8, PD (= priR) 13, irAE (= not evaluable) 5 patients.
- irAE (`irAE`): none 20, mild 6, severe 7 patients (see D-003 for `DR_KYG`).
- No author cell-type labels (D-005). No batch, doublet or % mito information.

- Paper patients P01–P33 are linked to all 33 samples through cell-type proportions and sex (D-007, D-012); one likely
  label swap in the paper (P17/P18) is resolved by sex (RESULTS F01-03).

## Cleaned objects (step 04; md5 in `data/processed/MANIFEST.tsv`)
Rule: flag first, remove second. Every removal and every flag is a `qc_flag_*` column on all cells.

| File | md5 | Content |
|---|---|---|
| `flagged_v2.h5ad` | `1f4ca2480eb7760df403acb4c2143b41` | all 222,144 cells with every `qc_flag_*` column |
| `clean_v2.h5ad` | `38a9c979ea3c374237a79a9cf9bb9cd7` | 219,018 cells, 33 patients: candidate multiplets (1,218), RBC (1,420) and platelets (493) removed (D-018, D-019); other flags kept as columns. Frozen input of step 06 |
| `clean_v2_embedding_v3.h5ad` | `de6afca226dcc25334d92b13d8016479` | embedding of `clean_v2` without the cells in `exclude_cell_flags` (D-046, D-047): `X_pca` and `X_pca_harmony` (21 PCs, Harmony on `sample_id`), kNN graph, UMAP, Leiden (D-044) |

- **Left out of the embedding and of all step-06 analyses** (`config/common.yaml`, `exclude_cell_flags`): multiplet-cluster
  cells, both nUMI/genes tails and sex-discordant cells (D-046, D-047).
- **Flagged, kept:** MALAT1-high cells, platelet–monocyte complexes, ambient-prone genes (D-020, D-022, D-024).
- **Not done:** ambient-RNA correction (D-025), sample exclusion (D-023), batch correction of counts (Harmony affects
  the embedding only).
- **Cell types:** CellTypist `Immune_All_High` / `Immune_All_Low` labels as received (D-028); improved annotation is
  not part of this version.
- **Step-06 contrast** `resp_vs_priR`: 28 patients (15 CR + AR vs 13 priR), 183,900 cells in the embedding.

## Known limitations
- % mito and % ribo not computable (D-001); no batch or processing-date variable, so sample handling cannot be
  separated from biology (D-027).
- Clinical covariates from the paper rest on the sample-to-patient links (D-007, D-012); age is unavailable.
- CellTypist labels are per-cell predictions without confidence scores; rare fine types may be noisy.
- PD_KMS may contain a small admixture of male cells (D-026); its flagged cells are left out.
