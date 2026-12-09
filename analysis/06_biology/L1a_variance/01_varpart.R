# 06 L1a: variance partitioning of patient x cell-type pseudobulk profiles, for one contrast.
# - Patients of the contrast only (D-030, D-038; resp_vs_priR: 28); variable `group` = contrast group, next to the
#   nuisance variables of config `varpart.variables` (irAE category, artefact scores, log cells per profile; sex left
#   out for resp_vs_priR, one woman). Variables missing or constant are dropped and logged.
# - Genes: edgeR filterByExpr with group = contrast group (same rule and profiles as L1d).
# - variancePartition (voomWithDreamWeights + fitExtractVarPartModel): categorical variables as random effects,
#   continuous ones as fixed effects. The package requires categorical variables to be random effects; for the
#   two-level contrast group the variance component is estimated from two group means (about one degree of
#   freedom), so it is imprecise and often exactly 0. The fractions are therefore descriptive; the test is the
#   permutation null. share_genes_eq_0 (per variable) = genes whose fraction is 0.
# - Genes fitted: the varpart.fit_genes (2,000) most variable genes by log-CPM after the filter, without the genes of
#   varpart.pca_exclude_sets (was all filtered genes, permutations on a random 2,000). Library sizes
#   stay those of all genes. The fractions therefore describe the most variable genes, not the whole transcriptome
#   (higher than over all genes); the selection does not use the group labels, so the permutation test stays valid.
# - Null (separate run, --permutations-only; slow): group labels permuted among patients (n_perm times) on the same
#   genes; the observed MEAN group fraction is compared with the permutation distribution (the median is 0 when only
#   a minority of genes respond, which hides the effect).
# - Collinearity: group x irAE table with Cramer's V, reported next to every result.
# - PCA cross-check: PCs of log-CPM (most variable genes, after leaving out the genes of varpart.pca_exclude_sets,
#   list from L0: pca_excluded_genes.tsv), R2 of each PC with each variable, Kruskal-Wallis p; per cell type and
#   for the all-cells profile (one profile per patient summed over all cells; same filter and genes rule).
# - Summary figure per level: mean variance fraction per variable x cell type (figures/varpart_summary_<level>).
# Run from the repo root: Rscript analysis/06_biology/L1a_variance/01_varpart.R [--contrast=resp_vs_priR]
#   [--level=Immune_All_Low] [--min-cells=50] [--permutations-only]
# Outputs go to <results_dir>/<contrast>/<level>_min<n>/L1a_variance/ (one folder per contrast and variant).
# Inputs: <pseudobulk_dir>/<level>/.

source("R/pseudobulk_io.R")
suppressPackageStartupMessages({
  library(edgeR)
  library(variancePartition)
  library(BiocParallel)
  library(ggplot2)
})

cfg <- load_cfg("06_biology.yaml")
b <- cfg$biology06
vp_cfg <- b$varpart
set.seed(cfg$seed)
va <- variant_args(b)   # --level=<CellTypist level> --min-cells=<n>; defaults from config
ctr <- contrast_args(b)  # --contrast=<name>; default the first of contrasts_run
b$levels <- va$level
b$min_cells_profile <- va$min_cells

out <- file.path(b$results_dir, ctr$name, va$tag, "L1a_variance")   # one folder per contrast and variant
dir.create(file.path(out, "figures"), recursive = TRUE, showWarnings = FALSE)
bp <- MulticoreParam(vp_cfg$cores)
# --permutations-only: only the group permutations (slow), written to varpart_permutation_summary.tsv and
# varpart_permutations.tsv; the variance fractions and PCA of the main run are left as they are.
perm_only <- "--permutations-only" %in% commandArgs(trailingOnly = TRUE)
inputs <- character(); written <- character()
summary_rows <- list(); perm_rows <- list(); log_rows <- list()

usable_vars <- function(meta, vars) {
  # keep variables present, without missing values, and not constant
  keep <- vars[vars %in% colnames(meta)]
  keep <- keep[vapply(keep, function(v) !anyNA(meta[[v]]) && length(unique(meta[[v]])) > 1, logical(1))]
  keep
}

make_formula <- function(vars, random) {
  terms <- ifelse(vars %in% random, paste0("(1|", vars, ")"), vars)
  as.formula(paste("~", paste(terms, collapse = " + ")))
}

pca_excluded <- fread(file.path(b$pseudobulk_dir, "pca_excluded_genes.tsv"))$gene
inputs <- c(inputs, file.path(b$pseudobulk_dir, "pca_excluded_genes.tsv"))

pca_check <- function(dge, meta, vars, label) {
  # PCA of log-CPM on the most variable genes (excluded genes left out); association of each PC with each variable
  lcpm <- cpm(dge, log = TRUE, prior.count = 2)
  lcpm <- lcpm[!rownames(lcpm) %in% pca_excluded, , drop = FALSE]
  top <- head(order(apply(lcpm, 1, var), decreasing = TRUE), vp_cfg$pca_genes)
  pc <- prcomp(t(lcpm[top, ]), center = TRUE, scale. = FALSE)
  npc <- min(vp_cfg$n_pcs, ncol(pc$x))
  ve <- pc$sdev^2 / sum(pc$sdev^2)
  assoc <- do.call(rbind, lapply(seq_len(npc), function(k) do.call(rbind, lapply(vars, function(v) {
    x <- meta[[v]]
    data.frame(pc = k, var_explained = ve[k], variable = v,
               r2 = summary(lm(pc$x[, k] ~ x))$r.squared,
               kruskal_p = if (is.factor(x)) kruskal.test(pc$x[, k], x)$p.value else NA)
  }))))
  list(assoc = assoc, plot = data.frame(PC1 = pc$x[, 1], PC2 = pc$x[, 2], response = meta$response,
                                        sample_id = rownames(meta),
                                        cell_type = sprintf("%s (PC1 %.0f%%, PC2 %.0f%%)", label, 100 * ve[1], 100 * ve[2])))
}

top_variable <- function(dge) {
  # the fit_genes most variable genes (log-CPM), exclusion-set genes left out; library sizes of all genes kept
  lcpm <- cpm(dge, log = TRUE, prior.count = 2)
  lcpm <- lcpm[!rownames(lcpm) %in% pca_excluded, , drop = FALSE]
  keep <- rownames(lcpm)[head(order(apply(lcpm, 1, var), decreasing = TRUE), vp_cfg$fit_genes)]
  dge[keep, , keep.lib.sizes = TRUE]
}

prepare_meta <- function(meta) {
  # contrast patients, group factor (den, num), log cells per profile, categorical variables as factors
  meta$group <- contrast_group(meta$response, ctr)
  meta <- meta[meta$n_cells >= b$min_cells_profile & !is.na(meta$group), , drop = FALSE]
  meta$log_n_cells <- log10(meta$n_cells)
  meta$group <- factor(meta$group, levels = intersect(c(ctr$den, ctr$num), unique(meta$group)))
  for (v in intersect(c("irae_cat", "sex"), colnames(meta))) meta[[v]] <- factor(meta[[v]])
  meta
}

filtered_dge <- function(counts, meta) {
  dge <- DGEList(counts[, rownames(meta)])
  dge <- dge[filterByExpr(dge, group = meta$group), , keep.lib.sizes = FALSE]
  calcNormFactors(dge)
}

cramers_v <- function(x, y) {
  tab <- table(x, y)
  chi <- suppressWarnings(chisq.test(tab, correct = FALSE)$statistic)
  as.numeric(sqrt(chi / (sum(tab) * (min(dim(tab)) - 1))))
}

for (level in b$levels) {
  cts <- list_celltypes(b$pseudobulk_dir, level)
  pca_plots <- list()
  for (i in seq_len(nrow(cts))) {
    ct <- cts$cell_type[i]; slug <- cts$slug[i]
    inputs <- c(inputs, file.path(b$pseudobulk_dir, level, paste0(slug, c("_counts.tsv", "_meta.tsv"))))
    pr <- read_profile(b$pseudobulk_dir, level, slug)
    message(sprintf("[%s] %s %s (%d of %d): start", format(Sys.time(), "%H:%M:%S"), level, ct, i, nrow(cts)))
    for (set in ctr$name) {   # one patient set: the contrast
      meta <- prepare_meta(pr$meta)
      if (nrow(meta) < 10) {
        log_rows[[length(log_rows) + 1]] <- data.frame(level, cell_type = ct, set, note = "fewer than 10 profiles; skipped")
        message(sprintf("  %s, set %s: fewer than 10 profiles; skipped", ct, set))
        next
      }
      vars <- usable_vars(meta, vp_cfg$variables)
      dropped <- setdiff(vp_cfg$variables, vars)
      if (length(dropped)) log_rows[[length(log_rows) + 1]] <-
        data.frame(level, cell_type = ct, set, note = paste("dropped (missing or constant):", paste(dropped, collapse = ", ")))
      form <- make_formula(vars, vp_cfg$random)

      dge <- filtered_dge(pr$counts, meta)
      vobj <- voomWithDreamWeights(top_variable(dge), form, meta, BPPARAM = bp)

      if (perm_only) {
        # permutation null for the contrast group, on a random gene subset (slow: n_perm refits)
        sub <- rownames(vobj)   # the same genes as the main fit
        # statistic = MEAN group fraction over genes (the median is 0 when only a minority of genes respond)
        obs_sub <- mean(fitExtractVarPartModel(vobj[sub, ], form, meta, BPPARAM = bp)[, "group"])
        message(sprintf("[%s]   %s, set %s: %d patients, %d genes in the subset; %d permutations",
                        format(Sys.time(), "%H:%M:%S"), ct, set, nrow(meta), length(sub), vp_cfg$n_perm))
        perm <- vapply(seq_len(vp_cfg$n_perm), function(k) {
          mp <- meta; mp$group <- sample(mp$group)
          if (k %% 20 == 0) message(sprintf("[%s]   %s: permutation %d of %d", format(Sys.time(), "%H:%M:%S"), ct, k,
                                            vp_cfg$n_perm))
          mean(fitExtractVarPartModel(vobj[sub, ], form, mp, BPPARAM = bp, quiet = TRUE)[, "group"])
        }, numeric(1))
        perm_rows[[length(perm_rows) + 1]] <- data.frame(level, cell_type = ct, set, perm = seq_along(perm),
                                                         mean_group = perm)
        summary_rows[[length(summary_rows) + 1]] <- data.frame(
          level, cell_type = ct, set, n_patients = nrow(meta), n_genes_subset = length(sub), n_perm = length(perm),
          mean_group_subset = obs_sub, perm_mean = mean(perm), perm_q95 = unname(quantile(perm, 0.95)),
          perm_p = (1 + sum(perm >= obs_sub)) / (1 + length(perm)))
        message(sprintf("%s %s %s: mean group fraction %.3f on the subset (perm q95 %.3f, p %.3f)", level, ct, set,
                        obs_sub, quantile(perm, 0.95), (1 + sum(perm >= obs_sub)) / (1 + length(perm))))
        next
      }

      vp <- fitExtractVarPartModel(vobj, form, meta, BPPARAM = bp)
      f <- file.path(out, level, sprintf("variance_fractions_%s_%s.tsv", slug, set))
      dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE)
      fwrite(data.table(gene = rownames(vp), as.data.frame(vp)), f, sep = "\t")
      written <- c(written, f)
      p <- plotVarPart(sortCols(vp)) + ggtitle(sprintf("%s, %s (%s): %d genes, %d patients", level, ct, set, nrow(vp), nrow(meta)))
      written <- c(written, save_plot(p, file.path(out, "figures", sprintf("varpart_%s_%s_%s", level, slug, set))))
      for (v in colnames(vp)) {
        summary_rows[[length(summary_rows) + 1]] <- data.frame(
          level, cell_type = ct, set, variable = v, n_patients = nrow(meta), n_genes = nrow(vp),
          median_fraction = median(vp[, v]), mean_fraction = mean(vp[, v]), share_genes_gt_0.1 = mean(vp[, v] > 0.1),
          share_genes_eq_0 = mean(vp[, v] < 1e-8),   # estimate at the boundary (0) for that gene
          cramers_v_group_irae = cramers_v(meta$group, meta$irae_cat))
      }

      # PCA cross-check on log-CPM of the most variable genes
      pcr <- pca_check(dge, meta, vars, ct)
      f <- file.path(out, level, sprintf("pc_association_%s_%s.tsv", slug, set))
      fwrite(pcr$assoc, f, sep = "\t"); written <- c(written, f)
      pca_plots[[ct]] <- pcr$plot
      message(sprintf("%s %s %s: %d genes, %d patients, mean group fraction %.3f", level, ct, set, nrow(vp),
                      nrow(meta), mean(vp[, "group"])))
    }
  }
  if (!perm_only && length(pca_plots)) {
    # all-cells profile (one per patient, summed over all cells; the same for every level), first panel
    ac <- read_profile(b$pseudobulk_dir, ".", "all_cells")
    inputs <- c(inputs, file.path(b$pseudobulk_dir, c("all_cells_counts.tsv", "all_cells_meta.tsv")))
    am <- prepare_meta(ac$meta)
    pcr <- pca_check(filtered_dge(ac$counts, am), am, usable_vars(am, vp_cfg$variables), "All cells")
    f <- file.path(out, sprintf("pc_association_all_cells_%s.tsv", ctr$name))
    fwrite(pcr$assoc, f, sep = "\t"); written <- c(written, unique(f))
    pca_plots <- c(list(all_cells = pcr$plot), pca_plots)
    d <- do.call(rbind, pca_plots)
    d$cell_type <- factor(d$cell_type, levels = unique(d$cell_type))
    p <- ggplot(d, aes(PC1, PC2, colour = response)) + geom_point(size = 2) +
      facet_wrap(~cell_type, scales = "free") + scale_colour_manual(values = unlist(cfg$colours$response)) +
      theme_bw() + ggtitle(sprintf("%s: pseudobulk PCA, one point = one patient (contrast %s; colour = response)", level, ctr$name))
    written <- c(written, save_plot(p, file.path(out, "figures", paste0("pca_", level)), width = 10, height = 7))

    # summary: mean variance fraction per variable x cell type (descriptive; the test is the permutation null)
    sm <- do.call(rbind, summary_rows); sm <- sm[sm$level == level, ]
    sm$variable <- factor(sm$variable, levels = c("group", setdiff(unique(sm$variable), c("group", "Residuals")), "Residuals"))
    sm$cell_type <- factor(sm$cell_type, levels = rev(unique(sm$cell_type)))
    p <- ggplot(sm, aes(variable, cell_type, fill = mean_fraction)) + geom_tile(colour = "white") +
      geom_text(aes(label = sprintf("%.2f", mean_fraction)), size = 3) +
      scale_fill_gradient(low = "white", high = "#2166AC", limits = c(0, NA), name = "mean\nfraction") +
      theme_bw() + theme(axis.text.x = element_text(angle = 30, hjust = 1)) + labs(x = NULL, y = NULL) +
      ggtitle(sprintf("%s: mean variance fraction over genes, per variable and cell type (contrast %s, >= %d cells)",
                      level, ctr$name, b$min_cells_profile))
    written <- c(written, save_plot(p, file.path(out, "figures", paste0("varpart_summary_", level)),
                                    width = 10, height = 1.5 + 0.35 * length(unique(sm$cell_type))))
  }
}

tables <- if (perm_only) list(list("varpart_permutation_summary.tsv", summary_rows),
                              list("varpart_permutations.tsv", perm_rows)) else
  list(list("varpart_summary.tsv", summary_rows), list("varpart_log.tsv", log_rows))
for (x in tables) {
  if (length(x[[2]])) {
    f <- file.path(out, x[[1]]); fwrite(do.call(rbind, x[[2]]), f, sep = "\t"); written <- c(written, f)
  }
}
write_session(out, if (perm_only) "analysis/06_biology/L1a_variance/01_varpart_permutations.R" else
                "analysis/06_biology/L1a_variance/01_varpart.R", unique(inputs), written)
