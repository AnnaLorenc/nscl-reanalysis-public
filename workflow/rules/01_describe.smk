# Step 01: data description
# Each script loads the 2.3 GB object (~8 GB RAM), so rules run one at a time
# (resources: mem_gb) unless more memory is available.

R01 = config["outputs"]["results_01"]
A = config["inputs"]["annotated"]
I = config["inputs"]["ingested"]
S = "analysis/01_data_description"
CFG = "config/01_describe.yaml"   # step config; deps() adds config/common.yaml and the src modules each script imports
SAMPLE_LABEL_TABLES = [f"{R01}/annotation/{k}_sample_x_{m}.tsv" for k in ("counts", "proportions") for m in ("high", "low")]


rule step01:
    input:
        f"{R01}/object_check.md",
        f"{R01}/obs_dictionary.tsv",
        config["outputs"]["patients"],
        f"{R01}/annotation/populations_to_scrutinise.tsv",
        f"{R01}/figures/01_suppfig1_comparison.png",
        f"{R01}/gene_name_audit/alias_hits.tsv",
        config["outputs"]["patients_links"],


rule object_check:
    input: deps(f"{S}/01_object_check.py", CFG), A, I, config["inputs"]["geo_tar"], script=f"{S}/01_object_check.py"
    # data/raw/MANIFEST.tsv is updated in place and checked, not declared as output:
    # Snakemake deletes outputs before a job, which would skip the "input changed" check
    output: f"{R01}/object_check.md", f"{R01}/object_check.tsv"
    resources: mem_gb=14
    shell: "python {input.script}"


rule obs_dictionary:
    input: deps(f"{S}/02_obs_dictionary.py", CFG), A, I, script=f"{S}/02_obs_dictionary.py"
    output: f"{R01}/obs_dictionary.tsv", f"{R01}/obs_consistency.tsv", f"{R01}/sample_label_table.tsv"
    resources: mem_gb=4
    shell: "python {input.script}"


rule patient_table:
    input: deps(f"{S}/03_patient_table.py", CFG), A, config["inputs"]["patients_paper"], script=f"{S}/03_patient_table.py"
    output: config["outputs"]["patients"], config["outputs"]["data_dictionary"], f"{R01}/patient_reconciliation.tsv"
    resources: mem_gb=4
    shell: "python {input.script}"


rule annotation_inventory:
    input: deps(f"{S}/04_annotation_inventory.py", CFG), A, script=f"{S}/04_annotation_inventory.py"
    output:
        f"{R01}/annotation/populations_to_scrutinise.tsv",
        SAMPLE_LABEL_TABLES,
    resources: mem_gb=4
    shell: "python {input.script}"


rule umaps:
    input: deps(f"{S}/05_umaps.py", CFG), A, script=f"{S}/05_umaps.py"
    output: f"{R01}/figures/01_suppfig1_comparison.png", f"{R01}/figures/umap_patient_facets.png"
    resources: mem_gb=10
    shell: "python {input.script}"


rule gene_name_audit:
    input: deps(f"{S}/06_gene_name_audit.py", CFG), I, script=f"{S}/06_gene_name_audit.py"
    output:
        f"{R01}/gene_name_audit/alias_hits.tsv", f"{R01}/gene_name_audit/top_genes_overall.tsv",
        f"{R01}/gene_name_audit/top_genes_per_sample.tsv", f"{R01}/gene_name_audit/expected_genes_rank.tsv",
        f"{R01}/gene_name_audit/odd_gene_names.tsv",
    resources: mem_gb=10
    shell: "python {input.script}"


rule sample_sex:
    input: deps(f"{S}/07_sample_sex.py", CFG), A, I, script=f"{S}/07_sample_sex.py"
    output: config["outputs"]["sex_calls"]
    resources: mem_gb=12
    shell: "python {input.script}"


# The figure image is not included in the repository (journal figure): without it, the digitised table in git
# (data/metadata/suppfig1A_proportions.tsv) is used as a source file and this rule is not defined.
if Path(config["suppfig1A"]["image"]).exists():
    rule digitise_suppfig1A:
        input: deps(f"{S}/08_digitise_suppfig1A.py", CFG), config["suppfig1A"]["image"], script=f"{S}/08_digitise_suppfig1A.py"
        output: config["outputs"]["suppfig1A_proportions"]
        shell: "python {input.script}"


rule link_patients:
    input:
        deps(f"{S}/09_link_patients.py", CFG), config["outputs"]["patients"], config["inputs"]["patients_paper"], config["outputs"]["sex_calls"],
        config["outputs"]["suppfig1A_proportions"], f"{R01}/annotation/counts_sample_x_low.tsv",
        config["inputs"]["celltype_mapping"], script=f"{S}/09_link_patients.py"
    output: config["outputs"]["patients_links"], f"{R01}/patient_link/constrained/link_comparison.png", f"{R01}/patient_link/constrained/distance_heatmap.png",
            f"{R01}/patient_link/proportions_only/links_proportions_only.tsv",
            f"{R01}/patient_link/links_constrained_vs_proportions_only.tsv",
            f"{R01}/patient_link/proportions_only/link_comparison.png",
            f"{R01}/patient_link/proportions_only/distance_heatmap.png"
    shell: "python {input.script}"
