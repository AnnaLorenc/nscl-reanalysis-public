# Step 03: QC and batch-effect checks. Flags only, nothing filtered.
# Scripts that load a full .h5ad need ~10-14 GB (resources: mem_gb), so they run one at a time with mem_gb=28.
# DecontX is skipped in the first pass (no R environment).

R03 = config["outputs"]["results_03"]
S3 = "analysis/03_qc_batch"
CFG3 = "config/03_qc.yaml"   # step config; deps() adds config/common.yaml and the src modules each script imports
CELL_QC = config["outputs"]["interim_03_cell_qc"]
EMB = config["outputs"]["interim_03_embeddings"]
GENE_SET_FILES = list(config["artefact"]["gene_set_files"].values())


rule step03:
    input:
        f"{R03}/issue_register.tsv",
        f"{R03}/embedding/batch_metrics.tsv",


rule cell_qc:
    input:
        deps(f"{S3}/01_cell_qc.py", CFG3), config["inputs"]["ingested"], config["inputs"]["annotated"],
        config["outputs"]["patients"], config["outputs"]["sex_calls"], script=f"{S3}/01_cell_qc.py"
    output: CELL_QC, f"{R03}/cell_qc/sample_metrics.tsv", f"{R03}/cell_qc/malat1_t_subsets.tsv"
    resources: mem_gb=12
    shell: "python {input.script}"


rule lineage_markers:
    input:
        deps(f"{S3}/02_lineage_markers.py", CFG3), config["inputs"]["ingested"], config["inputs"]["annotated"],
        CELL_QC, config["outputs"]["patients"], script=f"{S3}/02_lineage_markers.py"
    output:
        f"{R03}/lineage_markers/off_lineage_summary.tsv", f"{R03}/lineage_markers/marker_conflict_by_sample.tsv",
        f"{R03}/lineage_markers/thresholds.tsv", f"{R03}/lineage_markers/ambient_vs_source_by_sample.tsv"
    resources: mem_gb=8
    shell: "python {input.script}"


rule embedding:
    input:
        deps(f"{S3}/04_embedding.py", CFG3), config["inputs"]["annotated"], CELL_QC, config["outputs"]["patients"],
        config["outputs"]["sex_calls"], script=f"{S3}/04_embedding.py"
    output: EMB, f"{R03}/embedding/arm_comparison.tsv", f"{R03}/embedding/resolution_scan.tsv"
    resources: mem_gb=20
    shell: "python {input.script}"


rule batch_effects:
    input:
        deps(f"{S3}/05_batch_effects.py", CFG3), EMB, CELL_QC, config["inputs"]["ingested"],
        script=f"{S3}/05_batch_effects.py"
    output: f"{R03}/embedding/batch_metrics.tsv", f"{R03}/embedding/pseudobulk_pca_variance.tsv",
            f"{R03}/embedding/pseudobulk_pca_scores.tsv", f"{R03}/embedding/figures/pseudobulk_pca.png",
            f"{R03}/embedding/figures/sample_mixing.png"
    resources: mem_gb=10
    shell: "python {input.script}"


rule artefact_scores:
    input:
        deps(f"{S3}/06_artefact_scores.py", CFG3), config["inputs"]["annotated"], CELL_QC,
        config["outputs"]["patients"], GENE_SET_FILES, script=f"{S3}/06_artefact_scores.py"
    output: f"{R03}/artefact/artefact_scores_by_sample.tsv", f"{R03}/artefact/artefact_scores_by_sample_celltype.tsv"
    resources: mem_gb=14
    shell: "python {input.script}"


rule identity_checks:
    input:
        deps(f"{S3}/07_identity_checks.py", CFG3), config["inputs"]["ingested"], CELL_QC,
        config["outputs"]["sex_calls"], script=f"{S3}/07_identity_checks.py"
    output: f"{R03}/identity/sex_mixture.tsv", f"{R03}/identity/label_consistency.tsv"
    resources: mem_gb=8
    shell: "python {input.script}"


rule sample_qc_summary:
    input:
        deps(f"{S3}/08_sample_qc_summary.py", CFG3), f"{R03}/cell_qc/sample_metrics.tsv",
        f"{R03}/lineage_markers/off_lineage_summary.tsv", f"{R03}/lineage_markers/marker_conflict_by_sample.tsv",
        f"{R03}/artefact/artefact_scores_by_sample.tsv", f"{R03}/identity/sex_mixture.tsv",
        f"{R03}/identity/label_consistency.tsv", f"{config['outputs']['results_02']}/composition_outliers.tsv",
        f"{R03}/cell_qc/malat1_t_subsets.tsv", script=f"{S3}/08_sample_qc_summary.py"
    output: f"{R03}/sample_qc_summary.tsv", f"{R03}/issue_register.tsv", f"{R03}/sample_metric_vs_outcome.tsv",
            f"{R03}/sample_issue_matrix.tsv", f"{R03}/figures/summary_heatmap.png"
    shell: "python {input.script}"
