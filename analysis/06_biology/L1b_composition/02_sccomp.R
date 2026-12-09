# 06 L1b sensitivity: composition by cell type, sccomp (Bayesian sum-constrained beta-binomial), for one contrast.
# UNTESTED: argument names follow the Bioconductor 3.22/3.24 vignette (sample, cell_group, abundance as strings)
# ⚠ check against the installed version (older versions use .sample, .cell_group, .count).
# - Same patients, denominator (immune cells only, D-053) and cell-type rule as 01_propeller.R (collapse_rare() in R/pseudobulk_io.R; D-031,
#   same rule for both methods): untested types are merged into one row, fitted but not reported.
#   c_FDR is sccomp's own and includes that merged row. Primary model only (sensitivity method).
# - formula_composition ~ group (den reference, so the parameter group<num> is num vs den); formula_variability ~ 1.
#   sccomp_test() gives c_effect (logit fold change), its interval, c_pH0 and c_FDR. c_FDR is sccomp's own Bayesian
#   FDR from c_pH0 (posterior probability of no effect), not BH ⚠ check the definition in the sccomp 2.2.0
#   documentation; hit = c_FDR < composition.alpha (0.1, same as propeller).
#   Inference: the sccomp 2.2.0 default, inference_method = "pathfinder" (approximate), not full MCMC ⚠ to decide.
# Run from the repo root: Rscript analysis/06_biology/L1b_composition/02_sccomp.R [--contrast=resp_vs_priR]
#   [--level=Immune_All_Low] [--min-cells=50]
# Outputs go to <results_dir>/<contrast>/<level>_min<n>/L1b_composition/ (one folder per contrast and variant).

source("R/pseudobulk_io.R")
suppressPackageStartupMessages({
  library(sccomp)
  library(dplyr)
})

cfg <- load_cfg("06_biology.yaml")
b <- cfg$biology06
set.seed(cfg$seed)
ctr <- contrast_args(b)  # --contrast=<name>; default the first of contrasts_run
num <- ctr$num; den <- ctr$den
va <- variant_args(b)   # --level=<CellTypist level> --min-cells=<n>; defaults from config
b$levels <- va$level
b$min_cells_profile <- va$min_cells
out <- file.path(b$results_dir, ctr$name, va$tag, "L1b_composition")   # one folder per contrast and variant
inputs <- file.path(b$pseudobulk_dir, "patient_meta.tsv"); written <- character()
pm <- as.data.frame(fread(inputs[1])); rownames(pm) <- pm$sample_id
pm$group <- contrast_group(pm$response, ctr)

for (level in b$levels) {
  f <- file.path(b$pseudobulk_dir, level, "cell_counts.tsv"); inputs <- c(inputs, f)
  cc <- as.data.frame(fread(f)); rownames(cc) <- cc$sample_id; cc$sample_id <- NULL
  nonimm <- intersect(unlist(b$composition$non_immune_types), colnames(cc))
  ids <- intersect(pm$sample_id[!is.na(pm$group)], rownames(cc))
  for (denom in "immune_only") {   # all cells as denominator dropped (D-053); the denominator tag stays in names
    types <- setdiff(colnames(cc), nonimm)
    counts <- t(as.matrix(cc[ids, types]))
    counts <- counts[rowSums(counts) > 0, , drop = FALSE]
    counts <- collapse_rare(counts, pm[ids, "group"], c(num, den), b$min_cells_profile, b$min_patients_per_arm)$counts
    d <- data.frame(sample_id = rep(colnames(counts), each = nrow(counts)),
                    cell_type = rep(rownames(counts), ncol(counts)), count = as.integer(as.vector(counts)))
    d$group <- factor(pm[d$sample_id, "group"], levels = c(den, num))
    fit <- sccomp_estimate(d, formula_composition = ~ group, formula_variability = ~ 1,
                           sample = "sample_id", cell_group = "cell_type", abundance = "count",
                           cores = b$composition$sccomp_cores, verbose = FALSE,
                           # the default cache is a path of the conda build machine (/home/conda/...), not writable
                           cache_stan_model = file.path(Sys.getenv("HOME"), ".cache", "sccomp_models"),
                           output_directory = file.path(out, "sccomp_draws_files"))   # default: the repo root
    res <- sccomp_test(fit)
    res <- as.data.frame(res[res$parameter == paste0("group", num) & res$cell_type != OTHER_TYPES,
                             intersect(c("cell_type", "parameter", "c_lower", "c_effect", "c_upper", "c_pH0", "c_FDR"), colnames(res))])
    res$level <- level; res$denominator <- denom
    f <- file.path(out, level, sprintf("composition_sccomp_%s_%s.tsv", ctr$name, denom))
    dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE)
    fwrite(res, f, sep = "\t"); written <- c(written, f)
    message(sprintf("%s %s: %d cell types, %d at c_FDR < %g", level, denom, nrow(res), sum(res$c_FDR < b$composition$alpha),
                    b$composition$alpha))
  }
}
write_session(out, "analysis/06_biology/L1b_composition/02_sccomp.R", unique(inputs), written)
