# Step 02: data summary
# Works on small per-sample tables from step 01 (no .h5ad is loaded), so the rules are fast.

R02 = config["outputs"]["results_02"]
S2 = "analysis/02_data_summary"
SC = config["summary"]
CFG = "config/02_summary.yaml"   # step config; deps() adds config/common.yaml and the src modules each script imports
COUNTS_TABLES = list(SC["counts_tables"].values())


rule step02:
    input:
        f"{R02}/figures/design_matrix.png",
        f"{R02}/feasibility_by_arm.tsv",
        f"{R02}/composition_outliers.tsv",


rule design_tables:
    input:
        deps(f"{S2}/01_design_tables.py", CFG), config["outputs"]["patients"], config["outputs"]["patients_links"], config["outputs"]["sex_calls"],
        config["inputs"]["patients_paper"], script=f"{S2}/01_design_tables.py"
    output:
        f"{R02}/patient_covariates.tsv", f"{R02}/provisional_links.tsv", f"{R02}/patients_by_group.tsv",
        f"{R02}/crosstab_response_x_irae.tsv", f"{R02}/crosstab_outcome_x_covariate.tsv",
        f"{R02}/association_tests.tsv", f"{R02}/figures/design_matrix.png",
    shell: "python {input.script}"


rule cell_counts:
    input: deps(f"{S2}/02_cell_counts.py", CFG), COUNTS_TABLES, config["outputs"]["patients"], script=f"{S2}/02_cell_counts.py"
    output:
        f"{R02}/patients_cell_count_flags.tsv", f"{R02}/feasibility_matrix.tsv", f"{R02}/feasibility_by_arm.tsv",
        f"{R02}/feasibility_failures.tsv",
        expand(f"{R02}/figures/heatmap_patient_x_celltype_{{m}}.png", m=list(SC["counts_tables"])),
    shell: "python {input.script}"


rule composition:
    input:
        deps(f"{S2}/03_composition.py", CFG), COUNTS_TABLES, config["outputs"]["patients"], config["inputs"]["patients_paper"],
        config["outputs"]["suppfig1A_proportions"], SC["paper_comparison_mapping"], script=f"{S2}/03_composition.py"
    output:
        f"{R02}/proportions_groups_data.tsv", f"{R02}/proportions_groups_paper.tsv", f"{R02}/composition_outliers.tsv",
        f"{R02}/figures/composition_by_response.png", f"{R02}/figures/composition_by_irae.png",
    shell: "python {input.script}"
