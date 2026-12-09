# Step 04: resolving identified issues. Decisions D-018 to D-026.
# Flags first (01_flag_cells), subset second (05_build_objects). The objects are protected (write-protected after
# creation): a change needs a new clean.object_version, never an overwrite.

R04 = config["clean"]["results"]
S4 = "analysis/04_cleaning"
CFG4 = "config/04_clean.yaml"   # step config; deps() adds config/common.yaml and the src modules each script imports
# WARNING (one-off analysis, not fixed on purpose): two scripts also read keys from other step configs that are NOT
# inputs here, so editing these keys does NOT rerun the 04 rules. After such an edit, rerun by hand:
#   flag_cells     <- config/03_qc.yaml qc.mad_n, qc.mad_min_cells; config/01_describe.yaml sex.y_genes, sex.xist
#   build_objects  <- config/01_describe.yaml celltypist_cols
#   e.g. snakemake step04 --forcerun flag_cells   (build_objects follows; its outputs are protected: new object_version)
CELL_FLAGS = config["clean"]["interim_cell_flags"]


V4 = config["clean"]["object_version"]
FLAGGED = f'{config["clean"]["processed_dir"]}/flagged_v{V4}.h5ad'
CLEAN = f'{config["clean"]["processed_dir"]}/clean_v{V4}.h5ad'
EMB4 = f'{config["clean"]["processed_dir"]}/' + config["clean"]["embedding"]["file"].format(
    v=V4, e=config["clean"]["embedding"]["version"])


rule step04:
    input:
        CLEAN,


rule flag_cells:
    input:
        # 03_lineage_flags path derived from CELL_QC, as in the script (not in config)
        deps(f"{S4}/01_flag_cells.py", CFG4), CELL_QC, EMB, CELL_QC.replace("03_cell_qc", "03_lineage_flags"),
        config["inputs"]["ingested"], config["outputs"]["sex_calls"], script=f"{S4}/01_flag_cells.py"
    output:
        CELL_FLAGS, f"{R04}/flags/flag_definitions.tsv", f"{R04}/flags/flag_counts_by_sample.tsv",
        f"{R04}/flags/heterotypic_clusters.tsv", f"{R04}/flags/flag_overlap.tsv"
    resources: mem_gb=6
    shell: "python {input.script}"


DX = config["clean"]["decontx_dir"]


# DecontX feasibility test (02-04): checked and not used (D-025); not part of step04, kept as the record.
# Run it with: snakemake decontx_check. export_counts and the DecontX rules read only clean.decontx_dir / decontx_threads from config/04_clean.yaml (paths
# and scheduling, not results), so they depend on config/common.yaml (seed) but not on the 04 config: editing the 04
# config for later scripts does not rerun DecontX (~1 h).
# export_counts is a checkpoint: the per-sample DecontX jobs are known only once in/samples.tsv exists.
checkpoint export_counts:
    input:
        deps(f"{S4}/02_export_counts.py", "config/common.yaml"), config["inputs"]["ingested"], config["inputs"]["annotated"],
        script=f"{S4}/02_export_counts.py"
    output: f"{DX}/in/samples.tsv", f"{DX}/in/genes.tsv"
    resources: mem_gb=12
    shell: "python {input.script}"


# One job per sample: an interrupted run resumes (finished samples are kept; add --rerun-incomplete for the sample
# that was running). Force all samples again: --forcerun decontx_sample. Samples at once = --cores / decontx_threads.
rule decontx_sample:
    # R, separate environment (environment/ambient_r.yml)
    input:
        "config/common.yaml", f"{DX}/in/samples.tsv", f"{DX}/in/genes.tsv", f"{DX}/in/{{sample}}/indptr.bin.gz",
        f"{DX}/in/{{sample}}/indices.bin.gz", f"{DX}/in/{{sample}}/data.bin.gz", f"{DX}/in/{{sample}}/cells.tsv",
        script=f"{S4}/03_decontx.R"
    output:
        f"{DX}/out/{{sample}}/indptr.bin.gz", f"{DX}/out/{{sample}}/indices.bin.gz", f"{DX}/out/{{sample}}/data.bin.gz",
        f"{DX}/out/{{sample}}/contamination.tsv", f"{DX}/out/{{sample}}/stats.tsv"
    threads: config["clean"]["decontx_threads"]
    resources: mem_gb=4
    shell: "micromamba run -n ambient_r Rscript {input.script} {wildcards.sample}"


def decontx_stats(wildcards):
    import pandas as pd
    s = pd.read_csv(checkpoints.export_counts.get().output[0], sep="\t")["sample_id"]
    return [f"{DX}/out/{x}/stats.tsv" for x in s]


rule decontx:
    # collects the per-sample stats into out/samples.tsv (read by 04_decontx_check)
    input: decontx_stats, script=f"{S4}/03_decontx.R"
    output: f"{DX}/out/samples.tsv"
    shell: "micromamba run -n ambient_r Rscript {input.script} --collect"


rule decontx_check:
    input:
        deps(f"{S4}/04_decontx_check.py", CFG4), config["inputs"]["ingested"], CELL_QC, config["outputs"]["patients"],
        f"{R03}/lineage_markers/thresholds.tsv", f"{DX}/out/samples.tsv", script=f"{S4}/04_decontx_check.py"
    output:
        f"{R04}/decontx/ambient_before_after_by_sample.tsv", f"{R04}/decontx/ambient_before_after_by_lineage.tsv",
        f"{R04}/decontx/contamination_by_sample.tsv", f"{R04}/decontx/held_out_by_lineage.tsv",
        f"{R04}/decontx/preservation_by_lineage.tsv", f"{R04}/decontx/figures/ambient_before_after.png"
    resources: mem_gb=10
    shell: "python {input.script}"


rule build_objects:
    input:
        deps(f"{S4}/05_build_objects.py", CFG4), config["inputs"]["annotated"], config["outputs"]["patients"],
        config["outputs"]["sex_calls"], CELL_QC, CELL_FLAGS,
        script=f"{S4}/05_build_objects.py"
    output:
        protected(FLAGGED), protected(CLEAN), f"{R04}/objects/removal_log.tsv",
        f"{R04}/objects/before_after_counts.tsv"
    # NOTE: also updates data/processed/MANIFEST.tsv (not declared: the file is shared by all object versions)
    resources: mem_gb=28
    shell: "python {input.script}"


# DRAFT (2026-12-01): final embedding  as a separate file next to clean_vN (clean_vN stays frozen).
# Not in step04 yet. ~15 GB RAM on the full object (estimate).
rule embedding_clean:
    input:
        deps(f"{S4}/06_embedding.py", CFG4), CLEAN, script=f"{S4}/06_embedding.py"
    output:
        protected(EMB4), f"{R04}/embedding/embedding_settings.json", f"{R04}/embedding/hvg_genes.tsv",
        f"{R04}/embedding/pca_variance.tsv"
    # NOTE: also updates data/processed/MANIFEST.tsv (not declared, as in build_objects)
    resources: mem_gb=16
    shell: "python {input.script}"
