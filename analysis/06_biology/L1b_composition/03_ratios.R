# 06 L1b: ratios of cell-type groups (sister groups), for one contrast (D-054).
# Everything named here comes from config `composition_ratios` (groups, ratios, subcompositions, level); nothing is
# hard-coded. One CellTypist level (`composition_ratios.level`), all patients of the contrast (D-038).
# - Groups: a group lists labels or other group names, expanded recursively. The script stops if a group name equals
#   a label of the data, if a group refers to itself, if a listed label is not in the data, if an `unassigned` label
#   is in a group, if a label is on both sides of a row, or if two rows are the same test (same two label sets, in
#   either orientation).
# - Rows: each ratio num / den, and each sister group (subcomposition) expanded into rows <name>__<child> with
#   num = child, den = the other children (= logit of the child's share of the parent, method 2).
# - Per row and patient: num and den = summed counts of the labels; patients with num + den < min_cells_pair are left
#   out of that row; a row needs >= min_patients_per_arm patients per contrast group, else it is not tested.
# - Method 1 (primary): y = log((num + 0.5) / (den + 0.5)); limma over all rows (missing values where a patient is left
#   out), design ~ 0 + group (+ covariates of the model), contrast num - den, eBayes robust = TRUE, trend = FALSE.
#   logFC = difference of the mean log ratio; ratio_fold = exp(logFC) (the ratio in num relative to den).
#   BH over all tested rows of one model; hit = FDR < composition.alpha.
# - Method 3 (check): aod::betabin, cbind(num, den) ~ group (+ covariates), overdispersion ~ 1 (beta-binomial, ML);
#   estimate = log odds ratio of num vs den, on the same scale as the method 1 logFC; Wald p, BH over the rows.
#   small_count = median of num or of den over the row's patients < small_count.median_below: method 3 is the one to
#   trust there. `agree` = same sign, and hit in both or in neither.
# - Models: config `models_run` (definitions in `models`); a covariate that is constant or missing is dropped.
# - Permutation (primary model, method 1): group labels permuted among the patients, composition.n_perm times; the set
#   of tested rows is kept from the observed data.
# - Strip plot of the per-patient log ratio by group, one panel per row, colour = response.
# Run from the repo root: Rscript analysis/06_biology/L1b_composition/03_ratios.R [--contrast=resp_vs_priR]
# Outputs: <results_dir>/<contrast>/L1b_ratios/ (one folder per contrast; no cell-count variant).
# Inputs: <pseudobulk_dir>/<level>/cell_counts.tsv, <pseudobulk_dir>/patient_meta.tsv.

source("R/pseudobulk_io.R")
suppressPackageStartupMessages({
  library(limma)
  library(aod)
  library(ggplot2)
})

cfg <- load_cfg("06_biology.yaml")
b <- cfg$biology06
cr <- b$composition_ratios
set.seed(cfg$seed)
ctr <- contrast_args(b)
num <- ctr$num; den <- ctr$den
alpha <- b$composition$alpha
out <- file.path(b$results_dir, ctr$name, "L1b_ratios")
dir.create(file.path(out, "figures"), recursive = TRUE, showWarnings = FALSE)

inputs <- c(file.path(b$pseudobulk_dir, "patient_meta.tsv"), file.path(b$pseudobulk_dir, cr$level, "cell_counts.tsv"))
written <- character()
pm <- as.data.frame(fread(inputs[1])); rownames(pm) <- pm$sample_id
pm$irae_any <- ifelse(pm$irae_cat == "none", "none", "any")
pm$group <- contrast_group(pm$response, ctr)
cc <- as.data.frame(fread(inputs[2])); rownames(cc) <- cc$sample_id; cc$sample_id <- NULL
labels <- colnames(cc)

# ---- groups and rows (config checks) ----
groups <- lapply(cr$groups, unlist)
clash <- intersect(names(groups), labels)
if (length(clash)) stop("group name(s) equal to a CellTypist label: ", paste(clash, collapse = ", "))
expand <- function(g, path = character()) {
  if (g %in% path) stop("group refers to itself: ", paste(c(path, g), collapse = " -> "))
  unique(unlist(lapply(groups[[g]], function(x) if (x %in% names(groups)) expand(x, c(path, g)) else x)))
}
glab <- setNames(lapply(names(groups), expand), names(groups))
missing <- setdiff(unlist(glab), labels)
if (length(missing)) stop("label(s) in groups but not in ", inputs[2], ": ", paste(missing, collapse = ", "))
unassigned <- unlist(cr$unassigned)
both <- intersect(unassigned, unlist(glab))
if (length(both)) stop("label(s) both unassigned and in a group: ", paste(both, collapse = ", "))
side <- function(x) { x <- unlist(x); if (!all(x %in% names(glab))) stop("unknown group: ", paste(setdiff(x, names(glab)), collapse = ", "))
  unique(unlist(glab[x])) }

rows <- list()
for (r in cr$ratios) rows[[r$name]] <- list(block = r$name, num_group = r$num, den_group = r$den,
                                            num = side(r$num), den = side(r$den))
for (s in cr$subcompositions) {
  kids <- unlist(s$children)
  for (k in kids) rows[[paste0(s$name, "__", k)]] <- list(block = s$name, num_group = k,
    den_group = paste(setdiff(kids, k), collapse = " + "), num = side(k), den = side(setdiff(kids, k)))
}
for (nm in names(rows)) {
  ov <- intersect(rows[[nm]]$num, rows[[nm]]$den)
  if (length(ov)) stop("row ", nm, ": label(s) on both sides: ", paste(ov, collapse = ", "))
}
key <- vapply(rows, function(r) paste(sort(c(paste(sort(r$num), collapse = "|"), paste(sort(r$den), collapse = "|"))),
                                      collapse = " // "), character(1))
if (anyDuplicated(key)) stop("rows testing the same thing: ",
                             paste(names(key)[key %in% key[duplicated(key)]], collapse = ", "))

row_tab <- data.frame(row = names(rows), block = vapply(rows, `[[`, "", "block"),
                      num_group = vapply(rows, `[[`, "", "num_group"), den_group = vapply(rows, `[[`, "", "den_group"),
                      num_labels = vapply(rows, function(r) paste(r$num, collapse = "; "), ""),
                      den_labels = vapply(rows, function(r) paste(r$den, collapse = "; "), ""))
f <- file.path(out, "ratios_rows.tsv"); fwrite(row_tab, f, sep = "\t"); written <- c(written, f)
unl <- data.frame(label = setdiff(labels, c(unlist(glab), unassigned)))
unl$total_cells <- colSums(cc[, unl$label, drop = FALSE])
f <- file.path(out, "ratios_unlisted_labels.tsv"); fwrite(unl, f, sep = "\t"); written <- c(written, f)

# ---- per-patient counts of every row (all patients of the contrast) ----
ids_all <- intersect(rownames(pm)[!is.na(pm$group)], rownames(cc))
sum_lab <- function(lab, ids) rowSums(as.matrix(cc[ids, lab, drop = FALSE]))
N <- sapply(rows, function(r) sum_lab(r$num, ids_all)); D <- sapply(rows, function(r) sum_lab(r$den, ids_all))
N <- t(matrix(N, nrow = length(ids_all), dimnames = list(ids_all, names(rows))))   # rows x patients
D <- t(matrix(D, nrow = length(ids_all), dimnames = list(ids_all, names(rows))))
keep <- (N + D) >= cr$min_cells_pair
Y <- log((N + 0.5) / (D + 0.5)); Y[!keep] <- NA
pp <- data.frame(row = rep(rownames(N), ncol(N)), sample_id = rep(colnames(N), each = nrow(N)),
                 num = as.vector(N), den = as.vector(D), log_ratio = as.vector(log((N + 0.5) / (D + 0.5))),
                 kept = as.vector(keep))
pp$group <- pm[pp$sample_id, "group"]; pp$response <- pm[pp$sample_id, "response"]
f <- file.path(out, sprintf("ratios_per_patient_%s.tsv", ctr$name)); fwrite(pp, f, sep = "\t"); written <- c(written, f)

# ---- fits ----
design_for <- function(meta, covariates) {
  meta$group <- factor(meta$group, levels = c(den, num))
  covs <- covariates[vapply(covariates, function(v) !anyNA(meta[[v]]) && length(unique(meta[[v]])) > 1, logical(1))]
  list(meta = meta, covs = covs, text = paste("~ 0 + group", paste(c("", covs), collapse = " + ")),
       X = model.matrix(as.formula(paste("~ 0 + group", paste(c("", covs), collapse = " + "))), meta))
}
fit_m1 <- function(Ym, meta, covariates) {
  ds <- design_for(meta, covariates)
  contr <- setNames(numeric(ncol(ds$X)), colnames(ds$X)); contr[paste0("group", num)] <- 1; contr[paste0("group", den)] <- -1
  fit <- eBayes(contrasts.fit(lmFit(Ym, ds$X), contr), robust = TRUE, trend = FALSE)
  tt <- topTable(fit, number = Inf, sort.by = "none")
  data.frame(row = rownames(Ym), logFC = tt$logFC, t = tt$t, P.Value = tt$P.Value, design = ds$text)
}
fit_m3 <- function(n, d, meta, covariates) {
  ds <- design_for(meta, covariates)
  dat <- cbind(ds$meta, n = n, d = d)
  fo <- as.formula(paste("cbind(n, d) ~ group", paste(c("", ds$covs), collapse = " + ")))
  term <- paste0("group", num)
  r <- tryCatch({
    fit <- betabin(fo, ~ 1, data = dat)
    co <- summary(fit)@Coef
    c(estimate = co[term, 1], se = co[term, 2], p = co[term, 4], status = if (fit@code == 0) "ok" else paste0("code_", fit@code))
  }, error = function(e) c(estimate = NA, se = NA, p = NA, status = paste("error:", conditionMessage(e))))
  r
}

res_all <- list(); perm_rows <- list()
for (model in unlist(b$models_run)) {
  spec <- b$models[[model]]
  ids <- setdiff(ids_all, unlist(spec$exclude_samples))
  meta <- pm[ids, ]
  covariates <- unlist(spec$covariates)
  Ym <- Y[, ids, drop = FALSE]
  n_arm <- sapply(c(num, den), function(g) rowSums(!is.na(Ym[, meta$group == g, drop = FALSE])))
  tested <- rownames(Ym)[apply(n_arm, 1, min) >= b$min_patients_per_arm]
  res <- data.frame(row = rownames(Ym), n_num = n_arm[, num], n_den = n_arm[, den],
                    n_left_out = rowSums(!keep[, ids, drop = FALSE]), tested = rownames(Ym) %in% tested)
  names(res)[2:3] <- paste0("n_", c(num, den))
  res$median_num <- apply(ifelse(keep[, ids], N[, ids], NA), 1, median, na.rm = TRUE)
  res$median_den <- apply(ifelse(keep[, ids], D[, ids], NA), 1, median, na.rm = TRUE)
  res$small_count <- pmin(res$median_num, res$median_den) < cr$small_count$median_below
  m1 <- fit_m1(Ym[tested, , drop = FALSE], meta, covariates)
  m1$ratio_fold <- exp(m1$logFC); m1$FDR <- p.adjust(m1$P.Value, "BH"); m1$hit <- m1$FDR < alpha
  m3 <- do.call(rbind, lapply(tested, function(r) {
    k <- keep[r, ids]
    x <- fit_m3(N[r, ids][k], D[r, ids][k], meta[k, ], covariates)
    data.frame(row = r, m3_logOR = as.numeric(x["estimate"]), m3_se = as.numeric(x["se"]),
               m3_p = as.numeric(x["p"]), m3_status = x["status"])
  }))
  m3$m3_FDR <- p.adjust(m3$m3_p, "BH"); m3$m3_hit <- m3$m3_FDR < alpha
  res <- merge(merge(res, m1, by = "row", all.x = TRUE), m3, by = "row", all.x = TRUE)
  res$agree <- ifelse(res$tested, sign(res$logFC) == sign(res$m3_logOR) & res$hit == res$m3_hit, NA)
  res <- merge(row_tab[, c("row", "block", "num_group", "den_group")], res, by = "row")
  res <- res[match(row_tab$row, res$row), ]
  res$model <- model
  f <- file.path(out, sprintf("ratios_%s_%s.tsv", ctr$name, model)); fwrite(res, f, sep = "\t"); written <- c(written, f)
  message(sprintf("[%s] %s: %d patients, %d rows tested of %d, method 1 hits %d, method 3 hits %d, %d small-count rows",
                  format(Sys.time(), "%H:%M:%S"), model, length(ids), length(tested), nrow(res), sum(res$hit, na.rm = TRUE),
                  sum(res$m3_hit, na.rm = TRUE), sum(res$small_count & res$tested)))
  if (any(!is.na(res$m3_status) & res$m3_status != "ok"))
    message("  method 3 not converged or failed: ", paste(res$row[!is.na(res$m3_status) & res$m3_status != "ok"], collapse = ", "))
  res_all[[model]] <- res
  if (model == "primary") {
    message(sprintf("  %d permutations", b$composition$n_perm))
    for (k in seq_len(b$composition$n_perm)) {
      mp <- meta; mp$group <- sample(mp$group)
      r <- fit_m1(Ym[tested, , drop = FALSE], mp, character())
      perm_rows[[k]] <- data.frame(perm = k, n_fdr_lt_alpha = sum(p.adjust(r$P.Value, "BH") < alpha), min_p = min(r$P.Value))
    }
    # strip plot of the per-patient log ratio, primary model
    d <- pp[pp$kept & pp$sample_id %in% ids, ]
    d$group <- factor(d$group, levels = c(den, num))
    lab <- setNames(sprintf("%s\n%s / %s\nFDR %.2g%s", res$row, res$num_group, res$den_group, res$FDR,
                            ifelse(res$small_count, " (small)", "")), res$row)
    d$panel <- factor(lab[d$row], levels = lab[row_tab$row])
    p <- ggplot(d, aes(group, log_ratio, colour = response)) +
      geom_jitter(width = 0.15, height = 0, size = 1.6) +
      stat_summary(fun = median, geom = "crossbar", width = 0.5, colour = "black", linewidth = 0.3) +
      facet_wrap(~panel, scales = "free_y") + scale_colour_manual(values = unlist(cfg$colours$response)) +
      theme_bw(base_size = 8) + ylab("log((num + 0.5) / (den + 0.5))") +
      ggtitle(sprintf("%s: log ratio per patient (one point = one patient), %s vs %s; FDR method 1, primary model",
                      cr$level, num, den))
    written <- c(written, save_plot(p, file.path(out, "figures", sprintf("log_ratios_%s", ctr$name)), width = 12, height = 9))
  }
}
f <- file.path(out, "ratios_permutations.tsv"); fwrite(do.call(rbind, perm_rows), f, sep = "\t"); written <- c(written, f)
write_session(out, "analysis/06_biology/L1b_composition/03_ratios.R", unique(inputs), written)
