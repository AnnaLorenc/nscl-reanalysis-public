# Step 06 (layers: D-039).
# L0 (once, no contrast): pseudobulk builder (both CellTypist levels) and cell-type hierarchy.
# L1 (per contrast x variant; contrasts from config `contrasts_run`, variants = CellTypist level x minimum cells per
# profile): L1a variance partitioning, L1b propeller (sccomp separate), L1d PyDESeq2; then one L1 report per contrast.
# Results: results/06_biology/L0_shared/ and results/06_biology/<contrast>/<level>_min<n>/<layer>/; each script's
# session log is the rule's output, and each job's progress goes to a .log file in the same logs/ folder (follow with
# tail -f). Python rules run in the environment Snakemake runs in (scpbmc); R rules through
# `micromamba run -n r_biology` (environment/r_biology.yml), not Snakemake's conda integration.
# Targets:
#   step06_L1            fast parts: builder, L1a variance fractions + PCA, nuisance variables by group, L1b propeller and
#                        ratios, L1d models, L1 report
#   step06_permutations  slow parts, run when convenient: L1a and L1d group permutations (L1d saves the per-gene Wald
#                        statistics for L2b); rerender the report afterwards (snakemake step06_L1 ... --forcerun
#                        report_06_L1)
#   step06_L1d_permutations  only the L1d permutations (perm_models, in parallel: perm_workers cores;
#                        L1a permutations not run)
#   step06_sccomp        L1b sccomp (untested; needs CmdStan)
#   step06_L1c           L1c Milo per contrast (no CellTypist level or cell-count variant): neighbourhoods, edgeR,
#                        spatial FDR, and its own report reports/06_L1c_<contrast>.html (permutations not run;
#                        by hand: 02_edger.R --n-perm=100, then 03_results.py)
# Run: micromamba run -n scpbmc snakemake step06_L1 --cores 8 --resources mem_gb=28 quarto=1

B06 = config["biology06"]
CFG06 = "config/06_biology.yaml"
S06 = "analysis/06_biology"
PB = B06["pseudobulk_dir"]
R06 = B06["results_dir"]
VAR = dict(contrast=B06["contrasts_run"], level=B06["variants"]["levels"], mc=B06["variants"]["min_cells"])
RSCRIPT = "micromamba run -n r_biology Rscript"
R_DEPS = ["config/common.yaml", CFG06, "R/pseudobulk_io.R"]
ARGS_R = "--contrast={wildcards.contrast} --level={wildcards.level} --min-cells={wildcards.mc}"
ARGS_PY = "--contrast {wildcards.contrast} --level {wildcards.level} --min-cells {wildcards.mc}"
VDIR = R06 + "/{contrast}/{level}_min{mc}"

L1A_OUT = VDIR + "/L1a_variance/logs/01_varpart.session.txt"
L1A_PERM_OUT = VDIR + "/L1a_variance/logs/01_varpart_permutations.session.txt"
L1B_OUT = VDIR + "/L1b_composition/logs/01_propeller.session.txt"
SCC_OUT = VDIR + "/L1b_composition/logs/02_sccomp.session.txt"
RAT_OUT = R06 + "/{contrast}/L1b_ratios/logs/03_ratios.session.txt"   # L1b ratios: one folder per contrast (D-054)
NUIS_OUT = R06 + "/{contrast}/L1_nuisance/logs/02_nuisance_by_group.session.json"   # nuisance variables by group, per contrast
L1D_OUT = VDIR + "/L1d_de/logs/01_pydeseq2.session.json"
L1D_PERM_OUT = VDIR + "/L1d_de/logs/01_pydeseq2_permutations.session.json"
HIER = f"{PB}/celltype_hierarchy.tsv"
MILO = R06 + "/{contrast}/L1c_milo"   # L1c Milo: one folder per contrast (D-048)
REPORT_L1C = "reports/06_L1c_{contrast}.html"
REPORT = "reports/06_L1_{contrast}.html"   # one report per contrast: both CellTypist levels, all thresholds

wildcard_constraints:
    contrast="[A-Za-z]+_vs_[A-Za-z]+",
    level="Immune_All_[A-Za-z]+",
    mc=r"\d+",


rule step06_L1:
    input:
        expand(L1A_OUT, **VAR), expand(L1B_OUT, **VAR), expand(L1D_OUT, **VAR),
        expand(RAT_OUT, contrast=B06["contrasts_run"]), expand(NUIS_OUT, contrast=B06["contrasts_run"]),
        expand(REPORT, contrast=B06["contrasts_run"]),


rule step06_permutations:
    input: expand(L1D_PERM_OUT, **VAR), expand(L1A_PERM_OUT, **VAR)


rule step06_L1d_permutations:
    input: expand(L1D_PERM_OUT, **VAR)


rule step06_sccomp:
    input: expand(SCC_OUT, **VAR)


rule step06_L1c:
    input: expand(REPORT_L1C, contrast=B06["contrasts_run"])


rule pseudobulk_06:
    # The frozen object, its manifest and the step-03 artefact scores are read, not tracked as inputs: as inputs they
    # would link step 06 to the step 03/04 rules and could trigger a rebuild of the frozen clean_vN (06 B0: 06 only
    # reads the freeze). The script checks the object's md5 against the manifest instead.
    input:
        deps(f"{S06}/L0_shared/01_pseudobulk.py", CFG06), script=f"{S06}/L0_shared/01_pseudobulk.py"
    params: frozen=[B06["freeze_object"], B06["freeze_manifest"], B06["artefact_scores"]]
    output:
        f"{PB}/patient_meta.tsv", f"{PB}/all_cells_counts.tsv", f"{PB}/pca_excluded_genes.tsv",
        expand(f"{PB}/{{lv}}/index.tsv", lv=B06["build_levels"]),
        expand(f"{PB}/{{lv}}/cell_counts.tsv", lv=B06["build_levels"]),
    log: f"{PB}/logs/01_pseudobulk.log"
    resources: mem_gb=16
    shell: "python {input.script} > {log} 2>&1"


rule celltype_hierarchy_06:
    # fine -> coarse CellTypist assignment from the cell labels (for the report); frozen object read, not tracked
    input: deps(f"{S06}/L0_shared/02_celltype_hierarchy.py", CFG06), script=f"{S06}/L0_shared/02_celltype_hierarchy.py"
    params: frozen=[B06["freeze_object"], B06["freeze_manifest"]]
    output: HIER
    log: f"{PB}/logs/02_celltype_hierarchy.log"
    resources: mem_gb=4
    shell: "python {input.script} > {log} 2>&1"


rule varpart_06:
    input:
        R_DEPS, f"{PB}/patient_meta.tsv", f"{PB}/{{level}}/index.tsv", f"{PB}/all_cells_counts.tsv",
        f"{PB}/pca_excluded_genes.tsv", script=f"{S06}/L1a_variance/01_varpart.R"
    output: L1A_OUT
    log: VDIR + "/L1a_variance/logs/01_varpart.log"
    threads: B06["varpart"]["cores"]
    resources: mem_gb=8
    shell: RSCRIPT + " {input.script} " + ARGS_R + " > {log} 2>&1"


rule varpart_permutations_06:
    input:
        R_DEPS, f"{PB}/patient_meta.tsv", f"{PB}/{{level}}/index.tsv", f"{PB}/pca_excluded_genes.tsv", script=f"{S06}/L1a_variance/01_varpart.R"
    output: L1A_PERM_OUT
    log: VDIR + "/L1a_variance/logs/01_varpart_permutations.log"
    threads: B06["varpart"]["cores"]
    resources: mem_gb=8
    shell: RSCRIPT + " {input.script} " + ARGS_R + " --permutations-only > {log} 2>&1"


rule nuisance_by_group_06:
    # nuisance variables (artefact scores, irAE) compared between the contrast groups: confounding check, per contrast
    input:
        deps(f"{S06}/L1a_variance/02_nuisance_by_group.py", CFG06), f"{PB}/patient_meta.tsv",
        script=f"{S06}/L1a_variance/02_nuisance_by_group.py"
    output: NUIS_OUT
    log: R06 + "/{contrast}/L1_nuisance/logs/02_nuisance_by_group.log"
    resources: mem_gb=2
    shell: "python {input.script} --contrast {wildcards.contrast} > {log} 2>&1"


rule propeller_06:
    input:
        R_DEPS, f"{PB}/patient_meta.tsv", f"{PB}/{{level}}/cell_counts.tsv",
        script=f"{S06}/L1b_composition/01_propeller.R"
    output: L1B_OUT
    log: VDIR + "/L1b_composition/logs/01_propeller.log"
    resources: mem_gb=4
    shell: RSCRIPT + " {input.script} " + ARGS_R + " > {log} 2>&1"


rule ratios_06:
    input:
        R_DEPS, f"{PB}/patient_meta.tsv", f"{PB}/{B06['composition_ratios']['level']}/cell_counts.tsv",
        script=f"{S06}/L1b_composition/03_ratios.R"
    output: RAT_OUT
    log: R06 + "/{contrast}/L1b_ratios/logs/03_ratios.log"
    resources: mem_gb=4
    shell: RSCRIPT + " {input.script} --contrast={wildcards.contrast} > {log} 2>&1"


rule sccomp_06:
    input:
        R_DEPS, f"{PB}/patient_meta.tsv", f"{PB}/{{level}}/cell_counts.tsv",
        script=f"{S06}/L1b_composition/02_sccomp.R"
    output: SCC_OUT
    log: VDIR + "/L1b_composition/logs/02_sccomp.log"
    threads: B06["composition"]["sccomp_cores"]
    resources: mem_gb=8
    shell: RSCRIPT + " {input.script} " + ARGS_R + " > {log} 2>&1"


rule pydeseq2_06:
    input:
        deps(f"{S06}/L1d_de/01_pydeseq2.py", CFG06), f"{PB}/patient_meta.tsv", f"{PB}/{{level}}/index.tsv",
        script=f"{S06}/L1d_de/01_pydeseq2.py"
    output: L1D_OUT
    log: VDIR + "/L1d_de/logs/01_pydeseq2.log"
    threads: B06["pydeseq2"]["n_cpus"]
    resources: mem_gb=8
    shell: "python {input.script} " + ARGS_PY + " --n-perm 0 > {log} 2>&1"


rule pydeseq2_permutations_06:
    input:
        deps(f"{S06}/L1d_de/01_pydeseq2.py", CFG06), f"{PB}/patient_meta.tsv", f"{PB}/{{level}}/index.tsv",
        script=f"{S06}/L1d_de/01_pydeseq2.py"
    output: L1D_PERM_OUT
    log: VDIR + "/L1d_de/logs/01_pydeseq2_permutations.log"
    threads: B06["pydeseq2"]["perm_workers"]   # permutations fitted in parallel, one core each
    resources: mem_gb=8
    shell: "python {input.script} " + ARGS_PY + " --permutations-only > {log} 2>&1"


rule report_06_L1:
    # The contrast reaches the report through the environment variable CONTRAST (Quarto parameters need papermill,
    # which is not installed).
    input:
        lambda w: expand(L1A_OUT, contrast=w.contrast, level=VAR["level"], mc=VAR["mc"]),
        lambda w: expand(L1B_OUT, contrast=w.contrast, level=VAR["level"], mc=VAR["mc"]),
        lambda w: expand(L1D_OUT, contrast=w.contrast, level=VAR["level"], mc=VAR["mc"]),
        RAT_OUT, NUIS_OUT, HIER, qmd="reports/06_L1.qmd"
    output: REPORT
    log: "logs/report_06_L1_{contrast}.log"
    resources: quarto=1
    # rendered from inside reports/: with --output and the qmd in a subfolder, Quarto looks for its support files
    # (06_L1_files/) in the current folder and fails (seen on synthetic data, 2026-11-26)
    shell: "cd reports && CONTRAST={wildcards.contrast} quarto render 06_L1.qmd --output 06_L1_{wildcards.contrast}.html "
           "> ../{log} 2>&1"


rule milo_nhoods_06:
    # L1c part 1: kNN graph, k by the size rule, neighbourhoods, counts per patient. The frozen object, its manifest,
    # the 04 embedding and the artefact scores are read, not tracked (as pseudobulk_06; md5 checked by the script).
    input: deps(f"{S06}/L1c_milo/01_nhoods.py", CFG06), script=f"{S06}/L1c_milo/01_nhoods.py"
    params: frozen=[B06["freeze_object"], B06["freeze_manifest"], B06["milo"]["embedding"], B06["artefact_scores"]]
    output:
        MILO + "/logs/01_nhoods.session.json", MILO + "/milo_counts.tsv", MILO + "/milo_design.tsv",
        MILO + "/milo_nhoods.tsv",
    log: MILO + "/logs/01_nhoods.log"
    resources: mem_gb=8
    shell: "python {input.script} --contrast {wildcards.contrast} > {log} 2>&1"


rule milo_edger_06:
    # L1c part 2: edgeR QL test per model (config milo.models), r_biology environment
    input: R_DEPS, MILO + "/milo_counts.tsv", MILO + "/milo_design.tsv", script=f"{S06}/L1c_milo/02_edger.R"
    output: MILO + "/logs/02_edger.session.txt"
    log: MILO + "/logs/02_edger.log"
    resources: mem_gb=4
    shell: RSCRIPT + " {input.script} --contrast={wildcards.contrast} > {log} 2>&1"


rule milo_results_06:
    # L1c part 3: spatial FDR, summaries per label, figures
    input:
        deps(f"{S06}/L1c_milo/03_results.py", CFG06), MILO + "/milo_nhoods.tsv", MILO + "/logs/02_edger.session.txt",
        script=f"{S06}/L1c_milo/03_results.py"
    output: MILO + "/logs/03_results.session.json"
    log: MILO + "/logs/03_results.log"
    resources: mem_gb=4
    shell: "python {input.script} --contrast {wildcards.contrast} > {log} 2>&1"


rule report_06_L1c:
    # Milo subreport, one per contrast; rendered from inside reports/ (see report_06_L1)
    input: MILO + "/logs/03_results.session.json", qmd="reports/06_L1c.qmd"
    output: REPORT_L1C
    log: "logs/report_06_L1c_{contrast}.log"
    resources: quarto=1
    shell: "cd reports && CONTRAST={wildcards.contrast} quarto render 06_L1c.qmd --output 06_L1c_{wildcards.contrast}.html "
           "> ../{log} 2>&1"
