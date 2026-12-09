# Results

Findings of the re-analysis of GSE285888 (baseline PBMCs, 33 patients with advanced NSCLC treated with immune
checkpoint inhibitors). Each finding has an ID (`Fnn-mm` for data, QC and cleaning; `F-nnn` for the biological
analysis), the evidence it rests on and a status: **robust** or **preliminary**. Decisions cited as D-nnn are
explained in [`docs/methods.md`](docs/methods.md). Paths under `results/` are produced by the pipeline (not in git).

**In short**
- The public data contain two inconsistencies in sample metadata relative to the paper: a likely **P17/P18 label
  swap** (F01-03) and a conflicting **irAE label** for one patient (F01-02).
- One sample (**PD_KMS**) shows a small excess of male (chrY) signal, compatible with a minor admixture (F03-01).
- An **ex vivo activation (handling) signature** is shared across cell types and differs between response groups
  (F03-02); it is used as a check covariate, because it cannot be separated from biology.
- Data quality is otherwise good: multiplets, RBC, platelets, ambient RNA and low-quality cells are each below 1 % of
  cells (F03-03, F03-04, F04-01).
- Biological analysis (responders vs primary resistance, 15 vs 13 patients): **no differentially abundant cell
  neighbourhood** (Milo), at several neighbourhood sizes and with covariates (F-001, F-002); **no composition or
  ratio difference** (F-003); expression differences above chance **mainly in monocytes**, most of them changing with the
  handling covariate (F-004); 145 genes and one pathway pass every check (F-005).

---

## Data and metadata

### F01-01 · Mitochondrial and ribosomal genes were removed before deposition · robust
The deposited matrix (28,911 genes) has no `MT-` and no `RPS`/`RPL` genes; they were removed, not renamed. % mito and
% ribo cannot be computed, and the authors' < 10 % mito filter cannot be checked.
*Evidence:* `results/01_data_description/gene_name_audit/`; D-001.

### F01-02 · The irAE status of one patient is inconsistent within the paper · robust (as a discrepancy)
For `DR_KYG`, the deposited `irAE` column says mild irAE and `SampleID` says none. The paper's text, Fig. 1B and
Suppl. Table 1 agree with *mild*; the cell counts of Suppl. Fig. 1C match *none* exactly. No label makes every source
agree. *Mild* is used; a model without this patient is defined as a check.
*Evidence:* `data/metadata/patients.tsv` (`irae_cat`, `irae_flag_SampleID`); D-003.

### F01-03 · Possible sample-label swap in the paper: P17 and P18 · robust (as a discrepancy)
Matching each sample's cell-type proportions to the paper's per-patient bars (Suppl. Fig. 1A) links PD_KMS to bar 18
(distance 0.44, next best 1.16) and PD_SKC to bar 17 (0.60, next 1.10). But Fig. 1B shows P17 as female, and PD_KMS is
the female sample (by XIST). Either Fig. 1B or the bar labels are swapped; the paper alone cannot tell which. The other
31 samples link to the same patient with and without constraints, and no link contradicts Fig. 1B on response or irAE.
Resolved by sex: PD_KMS = P17, PD_SKC = P18 (D-007; not confirmed with the authors).
*Affects* only the clinical covariates taken from the paper for these two samples (ICI agent, PD-L1, stage, smoking);
response and irAE are the same for both.
*Evidence:* `results/01_data_description/patient_link/`, `data/metadata/patients_links.tsv`.

### F01-04 · Links within the priR / no-irAE block are uncertain · preliminary
Seven links have small margins (0.27–0.84) but are identical in the constrained and unconstrained runs, so all 33 are
accepted (D-012). Within the 12-patient priR / no-irAE block, a swap of two patients cannot be excluded; this affects
only their paper covariates. *Evidence:* `data/metadata/patients_links.tsv`.

### F02-01 · irAE and ICI agent go with response · robust (association; small n)
All 5 non-evaluable patients have severe irAE. In the primary contrast, irAE (any) occurs in 7 of 15 responders vs 1 of
13 priR (p = 0.038). CR patients mostly received pembrolizumab (6 of 7), priR patients mostly atezolizumab (8 of 11)
(p = 0.053). Response and irAE effects therefore cannot be fully separated.
*Evidence:* `results/02_data_summary/crosstab_outcome_x_covariate.tsv`; D-011, D-038.

### F02-02 · Fine cell types have few cells per patient · robust
Cells per patient range from 2,143 to 10,374 (median 6,885). At ≥ 50 cells per patient × cell type, 4 coarse and 9 fine
CellTypist types are feasible in all arms; MAIT, CD16− NK, memory B and Tcm/naive cytotoxic T are not.
*Evidence:* `results/02_data_summary/feasibility_by_arm.tsv`; D-008, D-041.

## Quality control and cleaning

### F03-01 · PD_KMS: possible small admixture of male cells · preliminary
PD_KMS (female; XIST in 41.5 % of non-myeloid cells, normal) has 2–4× more chrY signal than the other two female
samples at every UMI threshold (≥ 2 chrY UMI: 1.1 % vs 0.12–0.26 % of non-myeloid cells; male samples 55 %). Most of
its chrY-positive cells carry a single UMI, as background would, but the excess fits male cells at about 1–2 % of the
sample or male-derived RNA in the suspension; these cells are also about 7× more often candidate multiplets. A large
mixture is excluded. Without reads or genotypes the explanations cannot be separated.
*Handling:* 61 sex-discordant cells flagged (45 in PD_KMS, 0.66 % of its cells) and left out of the downstream
analyses; the sample is kept (D-026, D-046).
*Evidence:* `results/03_qc_batch/identity/`; report 04.

### F03-02 · An ex vivo activation signature is global and goes with response and irAE · robust (association)
Per-sample artefact scores are largely shared across cell types (median Spearman between T, NK, B and monocytes: ex vivo
activation 0.81, hypoxia 0.85, storage 0.74, TNF/NF-κB 0.73). The ex vivo activation score (D-040) differs by response
(Kruskal–Wallis BH 0.032) and by irAE (BH 0.032); in the primary contrast it is lower in responders (median 0.08 vs 0.30;
rank-biserial r −0.56; Wilcoxon p 0.011). No processing date or batch variable exists, so sample handling and in vivo
activation cannot be separated. It is the covariate of the check model, which therefore also removes part of the
contrast (D-042, D-049).
*Evidence:* `results/03_qc_batch/artefact/artefact_scores_by_sample.tsv`; `results/06_biology/resp_vs_priR/L1_nuisance/`.

### F03-03 · Residual ambient RNA in a few samples · robust
Haemoglobin and monocyte markers in other lineages are raised in 5 samples (PD_LJC, PD_SKC, DR_KHT, DR_YBM,
DR_irAE_AIS), and on one marker lineage in 4 more; 361 non-RBC cells have high haemoglobin (0.16 % of all cells). The
three smallest samples are all in the high-ambient group. See F04-01 for the size of the effect.
*Evidence:* `results/03_qc_batch/issue_register.tsv`; D-022, D-023.

### F03-04 · Residual multiplets, RBC, platelets and low-quality cells are few · robust
Of 222,144 cells: candidate multiplets 1,218 (0.55 %; median nUMI 8,476 vs 4,066), RBC 1,420 (0.64 %, concentrated in
two samples), platelets 493 (0.22 %), platelet–monocyte complexes 35, low nUMI/genes tail 1,685 (0.76 %), high tail 124
(0.06 %), MALAT1-high 4,106 (1.85 %). No sample is extreme on several independent metrics at once, and none is
excluded. Marker-based detection misses homotypic multiplets.
*Evidence:* `results/03_qc_batch/` (`sample_qc_summary.tsv`, `issue_register.tsv`); D-018–D-021, D-023, D-024.

### F03-05 · Monocytes separate by patient · robust (pattern)
Without integration, sample mixing (LISI relative to shuffled labels) is low in monocytes (0.46) and moderate in T, ILC
and B cells (0.72–0.76); with Harmony 0.87–0.89 in all four. Three monocyte clusters are each dominated by one irAE
patient (78–98 % of the cluster). Outcome is constant within a patient, so a technical and a biological reading cannot
be separated. *Evidence:* `results/03_qc_batch/embedding/batch_metrics.tsv`; D-044.

### F04-01 · Ambient contamination is low and concentrated in small cell types · robust
DecontX (per sample, without empty droplets) estimates median contamination of 0.001–1.3 % per sample (97.3 % of counts
kept), higher in small types (median 5.4 % in DCs) than in T, NK and monocytes (1.5–1.8 %). Detection-based checks did
not change, so the correction could not be confirmed; data are used uncorrected (D-025).
*Evidence:* `results/04_cleaning/decontx/`.

### F04-02 · Low-quality cells cluster together · robust (pattern)
The 1,664 low nUMI/genes cells make up 28 % of one monocyte cluster and 7–10 % of two T-cell clusters, and < 1 % of
every other cluster. They are left out of the embedding and of the biological analyses (D-047); a sensitivity run with
them kept has not been done. *Evidence:* `results/04_cleaning/embedding/cluster_flags_r<res>.tsv`.

## Biological analysis: responders (CR + AR) vs primary resistance

### F-001 · No cell neighbourhood differs in abundance (Milo) · robust (no hits; limited power)
0 of 7,436 neighbourhoods at spatial FDR < 0.1 (lowest 0.9998); uncorrected p-values show no excess of small values
(264 at p < 0.05, 372 expected under no difference). Directions only, not findings: memory B +0.59, naive B +0.20,
Tem/Temra cytotoxic T +0.21 (log2, more in responders); MAIT −0.37, helper T −0.23 to −0.25; classical monocytes +0.02.
*Model:* 28 patients (15 vs 13), 183,900 cells, Harmony embedding, k 60 (median 142 cells per neighbourhood), edgeR
QL F-test `~ group`, spatial FDR (D-048).
*Caveat:* low power. In a synthetic positive control, a planted 1.6-fold shift was found in very few planted
neighbourhoods at this size; modest shifts are not excluded.
*Evidence:* `results/06_biology/resp_vs_priR/L1c_milo/`; report `06_L1c`.

### F-002 · Still no hits with larger neighbourhoods or covariates · robust (no hits; limited power)
No neighbourhood reaches spatial FDR < 0.1 in any of 9 fits: 3 neighbourhood sizes (median 142, 287, 312 cells) × 3
models (`~ group`, `~ artefact_ex_vivo + group`, `~ irae_any + group`); lowest spatial FDR 0.985, and fewer small
p-values than expected under no difference in every fit. The larger sizes are where the synthetic control had some
power (11 % of planted neighbourhoods at about 290 cells), so this is stronger than F-001 alone, but shifts confined to
small states are not excluded.
*Evidence:* [`docs/findings/06L1c_milo_side_runs_resp_vs_priR.tsv`](docs/findings/06L1c_milo_side_runs_resp_vs_priR.tsv)
(rows a–i; row a = F-001). These were side runs with `milo.k_grid.max` 200 and `milo.size_factor` 10 or 10.72 in
`config/06_biology.yaml`, otherwise as F-001.

### F-003 · Composition and ratios of cell-type groups do not differ · robust (no hits; limited power)
No cell type differs in proportion at FDR < 0.1 in the primary model: 4 coarse and 13 fine CellTypist types tested
(propeller; proportions of immune cells, D-053). No ratio of cell-type groups or sister-group share differs either: 14
rows, none at FDR < 0.1 with limma on log ratios or with the beta-binomial check, and the two methods agree on every
row (D-054). One row (CD16+ / CD16− NK cells) changes under the ex vivo check model. In 100 label permutations, some
cell type reached FDR < 0.1 in 11 (coarse) and 14 (fine), and some ratio row in 4. The response group explains little
expression variance (mean fraction 0.014–0.017 per coarse type; fine median 0.017, highest in CD16− NK cells, 0.040),
less than another variable in every cell type, and goes with irAE category (Cramér's V 0.41–0.61); without a
permutation null for variance partitioning these fractions cannot be judged against chance. sccomp was not run.
*Evidence:* `results/06_biology/resp_vs_priR/<level>_min50/L1a_variance/`, `…/L1b_composition/`,
`results/06_biology/resp_vs_priR/L1b_ratios/`; report `06_L1`.

### F-004 · Expression differences are found mainly in monocytes and depend on the handling covariate · robust (above chance; model-dependent)
Pseudobulk DE (PyDESeq2, `~ group`, profiles of ≥ 50 cells, D-041) gives more genes at padj < 0.1 than the 95 %
quantile of 100 label permutations in monocytes at the coarse level (122 genes) and, at the fine level, in classical
monocytes (121), non-classical monocytes (193), CD16− NK cells (48) and MAIT cells (19). B cells and most T-cell types
have no or few hits; the coarse T-cell type is not tested (D-051). Adding the ex vivo activation score
(`~ artefact_ex_vivo + group`, D-049) keeps fewer than half of the hits, or changes their number more than 2-fold, in
most cell types, including all of these; since the score itself differs by response (F03-02), these hits cannot be
assigned to biology or handling. A second DE method was not run.
*Evidence:* `results/06_biology/resp_vs_priR/<level>_min50/L1d_de/`; report `06_L1`.

### F-005 · 145 genes and one pathway pass every check · robust (as labelled)
Each DE gene and pathway/TF set was labelled (D-052): **robust** = significant in the primary model, every gene check
passed (leave-one-patient-out, nuisance gene lists, higher expression in another cell type) and every check model
agrees; **model-dependent** = as robust, but a check model differs; **exploratory** = the rest.
- Genes (fine level): 145 robust, 140 model-dependent, 103 exploratory. 130 of the robust genes are in non-classical
  monocytes (75 higher, 55 lower in responders), 13 in classical monocytes, 1 each in CD16+ and CD16− NK cells.
- Pathway and TF sets (PROGENy, Hallmark, CollecTRI, GO BP; D-050): 1 robust (PROGENy p53, lower activity in MAIT cells
  of responders), 4 model-dependent (TGFβ, androgen and early/late oestrogen response, all lower in MAIT cells of
  responders), 1,046 exploratory. CollecTRI and GO BP are ranked by permutation z without a p-value, so their findings
  are exploratory by construction; among them, 39 sets shift the same way in ≥ 3 coarse cell types (e.g. SMAD3 activity
  lower in responders in 8 of 13 cell types, SRF lower in 7 of 13).
- Most common reasons a finding is not robust: z-ranked resource (1,040), check model differs (1,021), nuisance-driven
  (93), higher expression in another cell type (80).
*Evidence:* `results/06_biology/resp_vs_priR/<level>_min50/L2a_gene_checks/`, `…/L2b_activity/`, `…/L2d_synthesis/`;
reports `06_L2`, `06_L2_by_celltype`.

