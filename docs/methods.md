# Methods and key decisions

Each analysis choice is recorded once, under an ID (D-001 … D-054) that the code, configs and reports cite.
Entries state the choice as it stands in this version and the reason for it; entries that a later one
replaced point to it. Patient (= sample) is the unit of inference throughout.

**Contents:** [Data and metadata](#data-and-metadata-steps-0102) · [Cell and sample QC](#cell-and-sample-qc-steps-0304) ·
[Embedding](#embedding-step-04) · [Step 06 design](#step-06-design) · [Step 06 methods](#step-06-methods-by-layer)

---

## Data and metadata (steps 01–02)

### D-001 · Mitochondrial and ribosomal genes are absent
The deposited matrix (28,911 genes) has no `MT-` and no `RPS`/`RPL` genes; they were removed, not renamed (gene-name
audit: no aliases, normal top-gene lists, all expected PBMC genes present). % mito cannot be computed, so cell QC uses
UMI and gene counts, lineage markers, haemoglobin/platelet scores and MALAT1 instead.

### D-002 · `harmonized_response` is not used
It is empty for all 42,554 acquired-resistance cells. Response is taken from `SubType`, mapped to the paper's terms
(CR → CR, DR → AR, PD → priR, irAE → NE; `config/common.yaml`, `vocab`).

### D-003 · irAE status of patient `DR_KYG`
The two deposited columns disagree (`irAE` = mild, `SampleID` = none), and so do the paper's own sources: the text,
Fig. 1B and Suppl. Table 1 fit *mild*, the cell counts of Suppl. Fig. 1C fit *none*. The `irAE` column is used
(three patient-level sources against one figure legend); a model without DR_KYG is defined as a check.

### D-004 · Patient table: one row per data sample
Samples are coded by group and initials, the paper's patients as P01–P33. `data/metadata/patients.tsv` has one row
per sample; clinical fields come from the sample-to-patient links (D-007, D-012).

### D-005 · CellTypist labels as cell types
The authors' cell-type labels are not in the deposit. CellTypist `Immune_All_High` (coarse) and `Immune_All_Low`
(fine) labels are used throughout (see also D-028).

### D-006 · Clinical data read from a figure
The baseline-characteristics table was not available, so `data/metadata/patients_paper.tsv` was transcribed from
paper Fig. 1B (and Suppl. Table 1 for irAE). Totals match the paper text. Age and collection date are unavailable.

### D-007 · Linking samples to paper patients; the P17/P18 conflict
Per-sample cell-type proportions were matched to the digitised Suppl. Fig. 1A bars (`09_link_patients.py`).
Unconstrained, no link contradicts Fig. 1B on response or irAE, and the two links known from the metadata hold.
One conflict: the female sample PD_KMS (by XIST) matches bar 18, while Fig. 1B shows P17 as the woman. Sex is the only
check independent of the authors' sample labels, so PD_KMS = P17 and PD_SKC = P18. The clinical covariates of these
two patients (ICI agent, PD-L1, stage, smoking) rest on this decision.

### D-008 · Pseudobulk feasibility thresholds
Cells per patient range from 2,143 to 10,374 (median 6,885). Feasibility was tabulated at 20 and 50 cells per
patient × cell type, with at least 3 feasible patients per arm. Step 06 uses 50 cells only (D-041).

### D-009 · Minimum patients per covariate level
Covariate levels with fewer than 3 patients are not shown or tested in the step-02 tables; all step-02 tests are
descriptive.

### D-010 · Composition outliers
Robust z (median/MAD) on per-sample proportions, |z| > 3.5; the proportion and cohort median are reported next to z,
because z is inflated for rare types whose median and MAD are near zero.

### D-011 · ICI agent and NE patients
ICI agent goes with response (CR 6 of 7 pembrolizumab; priR 8 of 11 atezolizumab), descriptive only. All 5 NE patients
have severe irAE; NE patients are excluded from all response contrasts.

### D-012 · Links below the margin threshold
Seven links with a small margin are accepted because both linking runs (constrained by response × irAE × sex, and
proportions only) give the same patient. All 33 samples are linked. Within the large priR/no-irAE block, a swap
between two patients cannot be excluded; their covariates are used with that caveat.

---

## Cell and sample QC (steps 03–04)

Rule: flag first, remove second; every removal is a `qc_flag_*` column on all cells in `flagged_v2`. Decisions were
made without looking at outcome associations.

### D-013 · 21 principal components
The elbow is flat from about PC 15–20, and a PC scan (15–29 PCs) neither favours nor rules out 21. 21 PCs are used,
as in the paper, for comparability (step 03 diagnostics and the final embedding, D-044).

### D-018 · Candidate multiplets removed
1,218 cells positive for two unrelated lineages (0.55 %; median nUMI twice the rest) are removed; a T + B or
T + monocyte multiplet would add another lineage's genes to a pseudobulk profile. The other cells of two clearly
heterotypic clusters are flagged (and left out of step 06, D-046).

### D-019 · Red blood cells and platelets
RBC (1,420 cells, concentrated in two samples) and platelets (493) are flagged and dropped from the clean object; not
analysed.

### D-020 · Platelet–monocyte complexes
35 monocytes with high platelet RNA are flagged only.

### D-021 · Low-quality tails
Cells beyond 4 MADs in nUMI or genes (within sample × coarse cell type) are flagged: 1,685 low, 124 high. No further
filtering beyond the authors'. Both tails are left out of the embedding and of step 06 (D-046, D-047).

### D-022 · Ambient-prone genes
Five samples show raised ambient RNA (haemoglobin and monocyte markers). Haemoglobin genes and LYZ, S100A8, S100A9
are flagged as ambient-prone (not interpreted outside their own cell types), and haemoglobin genes are excluded from
the highly variable genes. Counts are not corrected (D-025).

### D-023 · No sample excluded
No sample is extreme on several independent QC metrics. All 33 samples are kept; the per-sample QC after cleaning is
saved for interpreting findings and for sensitivity analyses.

### D-024 · MALAT1 flag
High-MALAT1 cells are flagged per sample × fine cell type (4 MADs), because T-cell subsets differ in MALAT1 and a
coarse-level rule would flag whole subsets. Flag only.

### D-025 · No ambient-RNA correction
DecontX was tested per sample (no empty droplets are available). Estimated contamination is low (median per sample
≤ 1.3 %) and concentrated in small cell types; it lowered counts but almost never to zero, so detection-based readings
did not change, and it removed the second lineage of multiplets as if it were contamination. Counts are used
uncorrected. The DecontX scripts remain as the record of this check.

### D-026 · Sex-discordant cells (PD_KMS)
PD_KMS (female) has 2–4× more chrY signal than the other two female samples, compatible with about 1–2 % male cells or
male-derived RNA; XIST is normal, so a large mixture is excluded. Cells with ≥ 3 chrY UMI in a female sample, or
≥ 3 XIST UMI in a male sample, are flagged (61 cells, 45 of them in PD_KMS) and left out of step 06 (D-046); the
sample is kept.

### D-027 · Ex vivo artefact scores
Per-sample stress/handling scores are largely global across cell types, and one of them differs by response.
Without processing dates a technical cause cannot be separated from a biological one, so the scores are not
regressed out; one is used as a check covariate (D-040, D-042).

---

## Embedding (step 04)

### D-044 · Harmony on sample, 21 PCs
Without integration, monocytes separate by patient (three clusters each dominated by one patient); with Harmony on
`sample_id`, mixing is even across cell types. The embedding (`X_pca_harmony`, 21 PCs, HVGs scaled and clipped at 10)
is used for clustering, UMAP and Milo only; DE and composition use raw counts per patient.

### D-045 · Embedding on all patients, Milo graph per contrast
The embedding is computed on all 33 patients without outcome labels; the Milo kNN graph is built only from the cells
of the contrast's patients.

### D-046 · Cells left out of the embedding and of step 06
Multiplet-cluster, high-tail and sex-discordant cells (279 cells, 0.13 %) are left out of the embedding and of the
pseudobulk builder, so every step-06 analysis uses the same cells.

### D-047 · Low-tail cells also left out
The low-nUMI/genes cells (1,664) group together in one monocyte and two T-cell clusters of the embedding, so they
could form neighbourhoods of degraded cells rather than cell states. They are left out like D-046. Decided from
cluster distributions only, without outcome labels.

---

## Step 06 design

### D-014 · Scope: an independent analysis of clinical response
Not a reproduction of the paper. Our results are recorded first; the paper's claims are compared afterwards. irAE is a
covariate, not a contrast.

### D-015 · Methods
Pseudobulk per patient × cell type (raw counts summed). Differential expression: PyDESeq2. Composition: propeller,
with sccomp as a second method. Variance partitioning: variancePartition against a label-permutation null. Python
aggregates, R tests, files are the interface.

### D-016 · Data freeze
Step 06 reads a frozen object (`clean_v2`, md5 checked by the pseudobulk builder).

### D-017 · Metacell mixed model (not run)
A metacell analysis with a patient random effect was proposed as a further DE check; not implemented.

### D-028 · Step 06 uses the CellTypist labels
Improved annotation is not needed for pseudobulk DE and composition. Fine (`Immune_All_Low`) types are tested where
feasible; rare fine labels may be noisy.

### D-029, D-037 · Folder and numbering schemes
Replaced by the layer layout (D-039).

### D-038 · Primary contrast: responders vs primary resistance
Responders (CR + AR, 15 patients) vs primary resistance (priR, 13); NE (5) excluded; each fit contains only the
contrast's patients. 15 vs 13 doubles the smaller arm compared with CR vs priR (7 vs 13), which is kept as exploratory.
Caveats: the contrast asks about initial response, not lasting remission; irAE goes with the contrast (7 of 15 vs 1 of
13); one woman in the contrast, so no sex covariate.

### D-039 · Layered layout
Step 06 runs in layers that work the same way for any contrast: L0 shared input; L1 contrast analyses (a variance
partitioning, b composition, c Milo, d DE); L2 interpretation (a gene checks, b pathway/TF activity, d synthesis).
Contrasts are defined once in `config/06_biology.yaml`.

### D-041 · Pseudobulk profiles from at least 50 cells
Profiles from 20 cells are noisy. A cell type is tested only if at least 3 patients per group have a profile of
≥ 50 cells. MAIT, CD16− NK, memory B and Tcm/naive cytotoxic T are not tested as a result.

### D-034 · Variants by cell-type level
Every L1 analysis runs for both CellTypist levels; results go to `<level>_min<n>/` folders.

### D-035 · FDR 10 %
Hits at BH-adjusted p < 0.1 for DE (within cell type × model), composition and ratios; no fold-change threshold.

### D-040 · Ex vivo activation score
The handling score is the nine-gene activation signature of Marsh *et al.* (Nat Neurosci 2022;
doi:10.1038/s41593-022-01022-8), as applied to PBMC by Andriamboavonjy *et al.* (Sci Rep 2023;
doi:10.1038/s41598-023-49611-2): JUNB, JUN, FOS, DUSP1, NFKBIA, ZFP36, DDIT4, CXCR4, CCL4. It replaced an earlier
immediate-early list without a published source (per-patient Spearman 0.965 with it). It is lower in responders than
in priR (Wilcoxon p 0.011), so adjusting for it also removes part of the contrast.

### D-042 · One artefact covariate
Only the ex vivo activation score is used as a covariate: of the artefact scores, it alone is associated with response
after correction, and the scores share genes. Fewer models means fewer tests with 15 vs 13 patients.

### D-049 · Primary and check model; permutations
Primary model `~ group`; check model `~ artefact_ex_vivo + group`. A primary hit is checked for keeping its direction
and padj < 0.1 in the check model. Group labels are permuted 100 times among patients for the primary model (smallest
empirical p 1/101). Other defined models (irAE, without DR_KYG) are not run in this version.

### D-030, D-032, D-033, D-036 · Earlier model and tool choices
Superseded by D-038, D-042 and D-049. The R statistics run in a separate environment (`environment/r_biology.yml`).

---

## Step 06 methods by layer

### D-031 · Which cell types are tested for composition
The same rule as for DE (D-041). Untested types are merged into one unreported row, so every sample keeps its total;
BH is over the tested types only. Applies to propeller and sccomp.

### D-053 · Composition denominator
Shares are of the patient's immune cells (platelets and RBC are already removed, D-019).

### D-054 · Ratios of cell-type groups
Propeller tests each type as a share of all cells, so a shift in one type moves all others. Ratios of sister groups
(CD4/CD8, naive/memory, CD16+/CD16− NK, classical/non-classical monocytes, monocytes/lymphocytes, Treg share of CD4, …)
are tested directly: per-patient log ratio with limma (primary, 100 permutations) and a beta-binomial GLM as a check,
which is the one to trust when counts are small.

### D-051 · Coarse T cells not tested for DE
Summed T-cell profiles mix subsets whose expression differs strongly, so a change in the subset mix would look like DE.
T-cell subsets are tested at the fine level.

### D-048 · Milo neighbourhood differential abundance
Embedding `X_pca_harmony`; k = the smallest of 30, 40, …, 100 giving a median neighbourhood of ≥ 5 × the number of
patients; refined sampling (prop 0.05); edgeR quasi-likelihood test with patient as the replicate; spatial FDR < 0.1.
Neighbourhood construction is re-implemented in `src/nsclc_pbmc/milo.py` (same algorithm as pertpy/miloR, checked to
give identical results in `tests/test_milo.py`), because pertpy is too slow at about 184,000 cells. A synthetic
positive control (planted 1.6-fold shift) showed limited power at the k this rule gives.

### D-043 · Single-patient influence
Two checks per DE hit: DESeq2's Cook's distance (outlier counts, from L1d) and leave-one-patient-out log fold changes
(a patient carrying the effect without an extreme count). A hit is flagged on a sign flip or if less than half of the
effect remains.

### D-050 · Pathway and transcription-factor activity
decoupler 2.2.0 on the Wald statistics of all tested genes (not a hit list). Resources: PROGENy, CollecTRI, MSigDB
Hallmark and GO BP (snapshot with md5 in `data/external/MANIFEST.tsv`). ULM for all resources, preranked GSEA as a
second method for Hallmark and GO BP. P-values are empirical, from the DE group-label permutations, which keep the
gene–gene correlation that parametric p-values ignore. With 100 permutations, GO BP and CollecTRI cannot reach FDR
0.1, so they are ranked by the null-standardised z (top 20, exploratory, no p-values). Hallmark hypoxia and TNF/NF-κB
are nuisance sets (they overlap the handling score) and are not scored. No over-representation analysis.

### D-052 · Synthesis
One row per finding (gene, gene set, composition or ratio hit) with a label: *robust* (significant in the primary
model, all checks passed, check model agrees), *model-dependent* (check model differs) or *exploratory*. Separately,
an artefact check (within-group correlation with the handling score, effect kept in the adjusted model, nuisance
genes) and candidate explanations (tumour inflammation, host immune fitness, earlier treatment, irAE, sample handling,
composition within a cell type, one patient). A *sensitive* finding is ambiguous, not refuted. A baseline difference
is a state that goes with the later outcome, not a treatment effect, and blood is not the tumour.
