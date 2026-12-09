# Step 06 R helpers: config, pseudobulk input (layout in src/nsclc_pbmc/pseudobulk.py), contrast, session log.
# Mirrors src/nsclc_pbmc/pseudobulk.py (Python side). Source from the repo root: source("R/pseudobulk_io.R").

suppressPackageStartupMessages({
  library(yaml)
  library(data.table)
})

#' Merged config: common.yaml plus the named step files (e.g. "06_biology.yaml").
load_cfg <- function(files) {
  cfg <- yaml::read_yaml("config/common.yaml")
  for (f in files) cfg <- c(cfg, yaml::read_yaml(file.path("config", f)))
  cfg
}

#' index.tsv of one level: cell_type, slug.
list_celltypes <- function(pb_dir, level) {
  fread(file.path(pb_dir, level, "index.tsv"))
}

#' Counts as genes x samples matrix (edgeR/limma orientation) and metadata (data.frame, rownames = sample_id).
read_profile <- function(pb_dir, level, slug) {
  d <- file.path(pb_dir, level)
  cnt <- fread(file.path(d, paste0(slug, "_counts.tsv")))
  meta <- as.data.frame(fread(file.path(d, paste0(slug, "_meta.tsv"))))
  rownames(meta) <- meta$sample_id
  m <- t(as.matrix(cnt[, -1, with = FALSE]))
  colnames(m) <- cnt[[1]]
  stopifnot(setequal(colnames(m), rownames(meta)))
  meta <- meta[colnames(m), , drop = FALSE]
  meta$irae_any <- ifelse(meta$irae_cat == "none", "none", "any")
  list(counts = m, meta = meta)
}

#' Session log: script, date, git commit, input md5, outputs, sessionInfo (results/<step>/logs/<script>.session.txt).
write_session <- function(outdir, script, inputs, outputs) {
  dir.create(file.path(outdir, "logs"), recursive = TRUE, showWarnings = FALSE)
  commit <- tryCatch(system("git rev-parse --short HEAD", intern = TRUE), error = function(e) "unknown")
  dirty <- length(tryCatch(system("git status --porcelain", intern = TRUE), error = function(e) character())) > 0
  f <- file.path(outdir, "logs", paste0(tools::file_path_sans_ext(basename(script)), ".session.txt"))
  sink(f)
  cat("script:", script, "\ndate_utc:", format(Sys.time(), tz = "UTC"), "\ngit_commit:",
      paste0(commit, if (dirty) "-dirty" else ""), "\n\ninputs (md5):\n")
  for (p in inputs) cat(" ", p, unname(tools::md5sum(p)), "\n")
  cat("\noutputs:\n", paste0("  ", outputs, "\n"), "\n")
  print(sessionInfo())
  sink()
  invisible(f)
}

#' Save a ggplot as PNG and PDF; returns the paths.
save_plot <- function(p, out, width = 8, height = 5) {
  dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
  paths <- paste0(out, c(".png", ".pdf"))
  ggplot2::ggsave(paths[1], p, width = width, height = height, dpi = 200)
  ggplot2::ggsave(paths[2], p, width = width, height = height)
  paths
}

#' Variant of a run from the command line (--level=<CellTypist level>, --min-cells=<n>), defaulting to the first
#' configured level and `min_cells_profile`. Returns list(level, min_cells, tag) with tag "<level>_min<n>", the
#' name of the variant's results folder.
variant_args <- function(b) {
  level <- cli_arg("level", unlist(b$levels)[1])
  min_cells <- as.integer(cli_arg("min-cells", b$min_cells_profile))
  list(level = level, min_cells = min_cells, tag = sprintf("%s_min%d", level, min_cells))
}

#' Value of a command-line argument --<key>=<value>, or the default.
cli_arg <- function(key, default) {
  a <- commandArgs(trailingOnly = TRUE)
  hit <- grep(paste0("^--", key, "="), a, value = TRUE)
  if (length(hit)) sub(paste0("^--", key, "="), "", hit[1]) else default
}

#' Contrast of a run (--contrast=<name>, default the first of `contrasts_run`; D-038). Returns list(name, num, den,
#' groups) with groups = named list group -> response labels.
contrast_args <- function(b) {
  name <- cli_arg("contrast", unlist(b$contrasts_run)[1])
  spec <- b$contrasts[[name]]
  if (is.null(spec)) stop("unknown contrast: ", name)
  list(name = name, num = spec$num, den = spec$den, groups = lapply(spec$groups, unlist))
}

#' Contrast group of each sample from its response label; NA for samples in no group (e.g. NE).
contrast_group <- function(response, ct) {
  lookup <- unlist(lapply(names(ct$groups), function(g) setNames(rep(g, length(ct$groups[[g]])), ct$groups[[g]])))
  unname(lookup[as.character(response)])
}

#' Cell-type rule of L1b (D-031, provisional; same for propeller and sccomp): a cell type is tested
#' only if >= min_patients patients of each group in `groups` have >= min_cells cells of it. The others are merged
#' into one row named OTHER_TYPES, so every sample keeps its total and the other proportions are unchanged; that row
#' is fitted but not reported. counts: cell types x samples; group: contrast group per sample (same order).
OTHER_TYPES <- "other_not_tested"
collapse_rare <- function(counts, group, groups, min_cells, min_patients) {
  ok <- vapply(rownames(counts), function(ct) all(vapply(groups, function(g)
    sum(counts[ct, group == g] >= min_cells) >= min_patients, logical(1))), logical(1))
  out <- counts[ok, , drop = FALSE]
  if (any(!ok)) {
    out <- rbind(out, colSums(counts[!ok, , drop = FALSE]))
    rownames(out)[nrow(out)] <- OTHER_TYPES
  }
  list(counts = out, not_tested = rownames(counts)[!ok])
}
