# 06 L1c Milo, part 2: neighbourhood differential abundance with edgeR (Milo's reference test), for one contrast.
# D-048. Input: the files of part 1 (01_nhoods.py).
# - Counts: patients x neighbourhoods (milo_counts.tsv). Library size = the patient's total over all neighbourhoods,
#   TMM normalisation, estimateDisp, glmQLFit(robust = TRUE), QL F-test of the group coefficient (num vs den; logFC
#   > 0 = more cells in num). Same steps as pertpy 1.0.3 `da_nhoods(solver = "edger")` and miloR `testNhoods`.
# - Model `~ [covariates +] group` from config `models` (covariates per patient from milo_design.tsv; continuous
#   ones centred and scaled; a constant or incomplete covariate is dropped and shown in `design`); exclude_samples
#   are dropped after the graph was built (graph unchanged). Neighbourhoods with no cell in the kept patients are
#   not tested.
# - Spatial FDR is added in part 3 (03_results.py), as are annotation and figures.
# - --n-perm=N (second step): group labels permuted among the patients N times (group sizes kept, covariates stay
#   with their patient), the same fit each time; writes the p-values (neighbourhood x permutation) for part 3.
# Run from the repo root: Rscript analysis/06_biology/L1c_milo/02_edger.R [--contrast=resp_vs_priR]
#   [--models=primary,plus_irae] [--n-perm=100]
# Outputs (<results_dir>/<contrast>/L1c_milo/): milo_edger_<model>.tsv; with --n-perm: milo_edger_perm_<model>.tsv.gz
#   and milo_edger_perm_<model>_labels.tsv (permuted labels); session log logs/02_edger[_permutations].session.txt.

source("R/pseudobulk_io.R")
suppressPackageStartupMessages(library(edgeR))

cfg <- load_cfg("06_biology.yaml")
b <- cfg$biology06
set.seed(cfg$seed)
ctr <- contrast_args(b)  # --contrast=<name>; default the first of contrasts_run
num <- ctr$num; den <- ctr$den
models <- strsplit(cli_arg("models", paste(unlist(b$milo$models), collapse = ",")), ",")[[1]]
n_perm <- as.integer(cli_arg("n-perm", 0))
out <- file.path(b$results_dir, ctr$name, "L1c_milo")
inputs <- file.path(out, c("milo_counts.tsv", "milo_design.tsv")); written <- character()
cnt <- fread(inputs[1])
counts <- t(as.matrix(cnt[, -1, with = FALSE])); colnames(counts) <- cnt$sample_id   # neighbourhoods x patients
pm <- as.data.frame(fread(inputs[2])); rownames(pm) <- pm$sample_id
pm <- pm[colnames(counts), , drop = FALSE]
stopifnot(!anyNA(pm$group), setequal(unique(pm$group), c(num, den)))

prepare <- function(model) {
  spec <- b$models[[model]]
  if (is.null(spec)) stop("unknown model: ", model)
  ids <- setdiff(colnames(counts), unlist(spec$exclude_samples))
  meta <- pm[ids, , drop = FALSE]
  covs <- unlist(spec$covariates)
  covs <- covs[vapply(covs, function(v) !anyNA(meta[[v]]) && length(unique(meta[[v]])) > 1, logical(1))]
  for (v in covs) meta[[v]] <- if (is.numeric(meta[[v]])) as.numeric(scale(meta[[v]])) else factor(meta[[v]])
  y <- counts[, ids, drop = FALSE]
  lib <- colSums(y)                                   # over all neighbourhoods, before dropping empty ones
  tested <- rowSums(y) > 0
  list(y = y[tested, , drop = FALSE], lib = lib, meta = meta, covs = covs,
       formula = paste("~", paste(c(covs, "group"), collapse = " + ")))
}

fit_qlf <- function(p, group) {
  meta <- p$meta; meta$group <- factor(group, levels = c(den, num))
  design <- model.matrix(as.formula(p$formula), meta)
  dge <- calcNormFactors(DGEList(counts = p$y, lib.size = p$lib), method = "TMM")
  dge <- estimateDisp(dge, design)
  fit <- glmQLFit(dge, design, robust = TRUE)
  glmQLFTest(fit, coef = paste0("group", num))$table
}

for (model in models) {
  p <- prepare(model)
  if (n_perm == 0) {
    t0 <- Sys.time()
    res <- fit_qlf(p, p$meta$group)
    res <- data.frame(nhood = rownames(res), res, model = model, design = p$formula, n_patients = ncol(p$y),
                      check.names = FALSE)
    f <- file.path(out, sprintf("milo_edger_%s.tsv", model))
    fwrite(res, f, sep = "\t"); written <- c(written, f)
    message(sprintf("%s (%s): %d neighbourhoods tested, %d patients, %.1f s", model, p$formula, nrow(res),
                    ncol(p$y), as.numeric(Sys.time() - t0, units = "secs")))
  } else {
    pv <- matrix(NA_real_, nrow(p$y), n_perm, dimnames = list(rownames(p$y), paste0("perm", seq_len(n_perm))))
    labels <- matrix(NA_character_, ncol(p$y), n_perm, dimnames = list(colnames(p$y), colnames(pv)))
    t0 <- Sys.time()
    for (i in seq_len(n_perm)) {
      labels[, i] <- sample(p$meta$group)
      pv[, i] <- fit_qlf(p, labels[, i])$PValue
      if (i == 1 || i %% 10 == 0) {
        el <- as.numeric(Sys.time() - t0, units = "secs")
        message(sprintf("%s: permutation %d of %d, %.0f s so far (about %.0f s left)", model, i, n_perm, el,
                        el / i * (n_perm - i)))
      }
    }
    f <- file.path(out, sprintf("milo_edger_perm_%s.tsv.gz", model))
    fwrite(data.table(nhood = rownames(pv), pv), f, sep = "\t"); written <- c(written, f)
    f <- file.path(out, sprintf("milo_edger_perm_%s_labels.tsv", model))
    fwrite(data.table(sample_id = rownames(labels), labels), f, sep = "\t"); written <- c(written, f)
  }
}
write_session(out, if (n_perm == 0) "02_edger.R" else "02_edger_permutations.R", inputs, written)
message("wrote ", length(written), " files")
