# 06 L1b: composition by cell type, propeller (speckle; primary), for one contrast.
# - Cell counts per patient x cell type (all cells of clean_vN, CellTypist level from config); only the patients of
#   the contrast (D-038; resp_vs_priR: CR + AR vs priR), column `group` = contrast group.
# - Logit-transformed proportions (speckle, pseudo-count 0.5), limma with design ~ 0 + group, contrast num - den,
#   eBayes robust = TRUE, trend = FALSE. PropRatio = mean proportion num / den.
# - FDR: Benjamini-Hochberg over the tested cell types of one level, separately for each model,
#   recomputed after the merged row of untested types is dropped; hit = FDR < composition.alpha (0.1, as L1d).
# - Cell types tested: >= min_patients_per_arm patients per group with >= min_cells_profile cells (D-008 rule,
#   provisional for L1b, D-031); the others are merged into one unreported row so totals stay intact, and BH is over
#   the tested types only. List of untested types: composition_not_tested.tsv.
# - Denominator: immune cells only, i.e. all cells without the non-immune types (platelets, erythroid; config);
#   all cells as a second denominator dropped (D-053).
# - Models as in L1d (config `models_run`; definitions in `models`).
# - Permutation: group labels permuted among patients, number of cell types at FDR < alpha.
# - Strip plots of proportions by group, one point per patient, colour = response.
# Run from the repo root: Rscript analysis/06_biology/L1b_composition/01_propeller.R [--contrast=resp_vs_priR]
#   [--level=Immune_All_Low] [--min-cells=50]
# Outputs go to <results_dir>/<contrast>/<level>_min<n>/L1b_composition/ (one folder per contrast and variant).
# Inputs: <pseudobulk_dir>/<level>/cell_counts.tsv, <pseudobulk_dir>/patient_meta.tsv.

source("R/pseudobulk_io.R")
suppressPackageStartupMessages({
  library(speckle)
  library(limma)
  library(ggplot2)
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
dir.create(file.path(out, "figures"), recursive = TRUE, showWarnings = FALSE)
n_perm <- b$composition$n_perm
alpha <- b$composition$alpha
inputs <- file.path(b$pseudobulk_dir, "patient_meta.tsv"); written <- character()
pm <- as.data.frame(fread(inputs[1])); rownames(pm) <- pm$sample_id
pm$irae_any <- ifelse(pm$irae_cat == "none", "none", "any")
pm$group <- contrast_group(pm$response, ctr)

run_propeller <- function(counts, meta, covariates) {
  # counts: cell types x samples; meta rows in the same order. Returns the propeller table for num vs den.
  meta$group <- factor(meta$group, levels = c(den, num))
  # a covariate that is constant or has missing values is dropped (shown in the `design` column)
  covs <- covariates[vapply(covariates, function(v) !anyNA(meta[[v]]) && length(unique(meta[[v]])) > 1, logical(1))]
  design <- model.matrix(as.formula(paste("~ 0 + group", paste(c("", covs), collapse = " + "))), meta)
  contr <- setNames(numeric(ncol(design)), colnames(design))
  contr[paste0("group", num)] <- 1; contr[paste0("group", den)] <- -1
  pl <- suppressMessages(convertDataToList(counts, data.type = "counts", transform = "logit"))
  res <- suppressMessages(propeller.ttest(pl, design = design, contrasts = contr, robust = TRUE, trend = FALSE, sort = FALSE))
  res$cell_type <- rownames(res)
  res$design <- paste("~ 0 + group", paste(c("", covs), collapse = " + "))
  res
}

OTHER <- OTHER_TYPES   # cell-type rule: collapse_rare() in R/pseudobulk_io.R (D-031; same rule in 02_sccomp.R)

tested_only <- function(res) {
  # drop the merged row and recompute BH over the tested cell types only
  res <- res[res$cell_type != OTHER, , drop = FALSE]
  res$FDR <- p.adjust(res$P.Value, method = "BH")
  res
}

summary_rows <- list(); perm_rows <- list(); not_tested_rows <- list()
for (level in b$levels) {
  f <- file.path(b$pseudobulk_dir, level, "cell_counts.tsv"); inputs <- c(inputs, f)
  cc <- as.data.frame(fread(f)); rownames(cc) <- cc$sample_id; cc$sample_id <- NULL
  nonimm <- intersect(unlist(b$composition$non_immune_types), colnames(cc))
  if (length(nonimm) < length(b$composition$non_immune_types))
    message("non-immune types not found in ", level, ": ", paste(setdiff(b$composition$non_immune_types, nonimm), collapse = ", "))
  for (denom in "immune_only") {   # all cells as denominator dropped (D-053); the denominator tag stays in names
    types <- setdiff(colnames(cc), nonimm)
    for (model in unlist(b$models_run)) {   # models fitted (config models_run; definitions in models)
      spec <- b$models[[model]]
      ids <- rownames(pm)[!is.na(pm$group) & !(rownames(pm) %in% unlist(spec$exclude_samples))]
      ids <- intersect(ids, rownames(cc))
      counts <- t(as.matrix(cc[ids, types]))
      counts <- counts[rowSums(counts) > 0, , drop = FALSE]
      cr <- collapse_rare(counts, pm[ids, "group"], c(num, den), b$min_cells_profile, b$min_patients_per_arm)
      counts <- cr$counts
      if (model == "primary" && length(cr$not_tested)) not_tested_rows[[length(not_tested_rows) + 1]] <-
        data.frame(level, denominator = denom, cell_type = cr$not_tested)
      res <- tested_only(run_propeller(counts, pm[ids, ], unlist(spec$covariates)))
      message(sprintf("[%s] %s, %s, %s: %d patients, %d cell types tested (%d not tested), %d at FDR < %g",
                      format(Sys.time(), "%H:%M:%S"), level, denom, model, length(ids), nrow(res),
                      length(cr$not_tested), sum(res$FDR < alpha), alpha))
      res$level <- level; res$denominator <- denom; res$model <- model
      res[[paste0("n_", num)]] <- sum(pm[ids, "group"] == num); res[[paste0("n_", den)]] <- sum(pm[ids, "group"] == den)
      f <- file.path(out, level, sprintf("composition_propeller_%s_%s_%s.tsv", ctr$name, denom, model))
      dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE)
      fwrite(res, f, sep = "\t"); written <- c(written, f)
      summary_rows[[length(summary_rows) + 1]] <- data.frame(level, denominator = denom, model, n_types = nrow(res),
                                                             n_fdr_lt_alpha = sum(res$FDR < alpha), min_p = min(res$P.Value))
      if (model == "primary") {
        message(sprintf("  %d permutations", n_perm))
        for (k in seq_len(n_perm)) {
          mp <- pm[ids, ]; mp$group <- sample(mp$group)
          r <- tested_only(run_propeller(counts, mp, character()))
          perm_rows[[length(perm_rows) + 1]] <- data.frame(level, denominator = denom, perm = k,
                                                           n_fdr_lt_alpha = sum(r$FDR < alpha), min_p = min(r$P.Value))
        }
        # strip plot: proportions by contrast group, one point per patient, colour = response
        props <- sweep(counts, 2, colSums(counts), "/")
        props <- props[rownames(props) != OTHER, , drop = FALSE]
        d <- data.frame(cell_type = rep(rownames(props), ncol(props)), sample_id = rep(colnames(props), each = nrow(props)),
                        proportion = as.vector(props))
        d$group <- factor(pm[d$sample_id, "group"], levels = c(den, num))
        d$response <- pm[d$sample_id, "response"]
        d$cell_type <- sprintf("%s\nFDR %.2g", d$cell_type, res$FDR[match(d$cell_type, res$cell_type)])
        p <- ggplot(d, aes(group, proportion, colour = response)) +
          geom_jitter(width = 0.15, height = 0, size = 1.8) +
          stat_summary(fun = median, geom = "crossbar", width = 0.5, colour = "black", linewidth = 0.3) +
          facet_wrap(~cell_type, scales = "free_y") + scale_colour_manual(values = unlist(cfg$colours$response)) +
          theme_bw() +
          ggtitle(sprintf("%s, %s: proportions by group, one point = one patient; propeller %s vs %s", level, denom, num, den))
        written <- c(written, save_plot(p, file.path(out, "figures", sprintf("proportions_%s_%s", level, denom)), width = 11, height = 8))
      }
    }
  }
}
if (!length(not_tested_rows))   # written even when empty, so the report can say "none"
  not_tested_rows <- list(data.frame(level = character(), denominator = character(), cell_type = character()))
for (x in list(list("composition_propeller_summary.tsv", summary_rows), list("composition_propeller_permutations.tsv", perm_rows),
               list("composition_not_tested.tsv", not_tested_rows))) {
  if (length(x[[2]])) { f <- file.path(out, x[[1]]); fwrite(do.call(rbind, x[[2]]), f, sep = "\t"); written <- c(written, f) }
}
write_session(out, "analysis/06_biology/L1b_composition/01_propeller.R", unique(inputs), written)
