# 04.3 DecontX per sample (ambient RNA; decision D-022). Run through Snakemake (rules decontx_sample, decontx in
# workflow/rules/04_clean.smk), in the ambient_r environment. One call per sample, then one call to collect:
#   micromamba run -n ambient_r Rscript analysis/04_cleaning/03_decontx.R <sample_id>
#   micromamba run -n ambient_r Rscript analysis/04_cleaning/03_decontx.R --collect
# One Snakemake job per sample, so an interrupted run resumes: finished samples are kept, missing or incomplete ones
# are rerun (--rerun-incomplete). A forced rerun reruns every sample: --forcerun decontx_sample.
# Input (from 02_export_counts.py): data/interim/04_decontx/in/<sample>/ raw counts (CSR of cells x genes, read as
# a genes x cells dgCMatrix) and Immune_All_High labels (`z`). DecontX is run separately for each sample (ambient
# RNA differs between channels), with decontX defaults (maxIter 200, delta c(10, 10) estimated, convergence 0.001)
# and the project seed.
# Output per sample (all binary files gzip-compressed, .bin.gz): data/interim/04_decontx/out/<sample>/{indptr,indices}
# (int32) and data (float32): the
# corrected counts (non-integer), same layout; contamination.tsv (cell, estimated contamination fraction of its
# counts); stats.tsv (one row: sample_id, n_cells, nnz_out, median_contamination, minutes).
# --collect: data/interim/04_decontx/out/samples.tsv (the stats rows of all samples, in the order of in/samples.tsv)
# and the session record results/04_cleaning/logs/03_decontx.session.json.

suppressPackageStartupMessages({
  library(Matrix)
  library(yaml)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript 03_decontx.R <sample_id> | --collect")
root <- normalizePath(".")
common <- yaml::read_yaml(file.path(root, "config/common.yaml"))
cl <- yaml::read_yaml(file.path(root, "config/04_clean.yaml"))$clean
seed <- common$seed
d_in <- file.path(root, cl$decontx_dir, "in")
d_out <- file.path(root, cl$decontx_dir, "out")
samples <- read.delim(file.path(d_in, "samples.tsv"))

read_bin <- function(f, n, what = "integer") {
  con <- gzfile(f, "rb")
  on.exit(close(con))
  readBin(con, what = what, n = n, size = 4, endian = "little")
}
write_bin <- function(v, f) {
  con <- gzfile(f, "wb", compression = 6)
  on.exit(close(con))
  writeBin(v, con, size = 4, endian = "little")
}

run_sample <- function(s) {
  suppressPackageStartupMessages(library(decontX))
  i <- match(s, samples$sample_id)
  if (is.na(i)) stop("sample not in ", file.path(d_in, "samples.tsv"), ": ", s)
  d <- file.path(d_in, s)
  n_genes <- nrow(read.delim(file.path(d_in, "genes.tsv")))
  n_cells <- samples$n_cells[i]
  nnz <- samples$nnz[i]
  x <- new("dgCMatrix", i = read_bin(file.path(d, "indices.bin.gz"), nnz), p = read_bin(file.path(d, "indptr.bin.gz"), n_cells + 1),
           x = as.numeric(read_bin(file.path(d, "data.bin.gz"), nnz)), Dim = c(as.integer(n_genes), as.integer(n_cells)))
  cells <- read.delim(file.path(d, "cells.tsv"))
  t0 <- Sys.time()
  r <- decontX(x, z = cells$label, seed = seed, verbose = FALSE)
  y <- as(r$decontXcounts, "CsparseMatrix")
  o <- file.path(d_out, s)
  dir.create(o, recursive = TRUE, showWarnings = FALSE)
  write_bin(as.integer(y@p), file.path(o, "indptr.bin.gz"))
  write_bin(as.integer(y@i), file.path(o, "indices.bin.gz"))
  write_bin(as.numeric(y@x), file.path(o, "data.bin.gz"))
  write.table(data.frame(cell = cells$cell, contamination = r$contamination), file.path(o, "contamination.tsv"),
              sep = "\t", quote = FALSE, row.names = FALSE)
  # stats.tsv last: Snakemake treats the sample as done only when all outputs exist and the job ended without error
  st <- data.frame(sample_id = s, n_cells = n_cells, nnz_out = length(y@x), median_contamination = median(r$contamination),
                   minutes = as.numeric(difftime(Sys.time(), t0, units = "mins")))
  write.table(st, file.path(o, "stats.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  message(sprintf("%s: %d cells, median contamination %.4f, %.1f min", s, n_cells, st$median_contamination, st$minutes))
}

collect <- function() {
  res <- do.call(rbind, lapply(samples$sample_id, function(s) read.delim(file.path(d_out, s, "stats.tsv"))))
  write.table(res, file.path(d_out, "samples.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  message(sprintf("DecontX: %d samples, median contamination per sample %.3f-%.3f", nrow(res),
                  min(res$median_contamination), max(res$median_contamination)))
  logdir <- file.path(root, cl$results, "logs")
  dir.create(logdir, recursive = TRUE, showWarnings = FALSE)
  commit <- tryCatch(system("git rev-parse --short HEAD", intern = TRUE), error = function(e) NA)
  dirty <- length(system("git status --porcelain", intern = TRUE)) > 0
  write_json(list(script = "03_decontx.R", date_utc = format(Sys.time(), tz = "UTC", usetz = TRUE),
                  git_commit = paste0(commit, if (dirty) "-dirty" else ""),
                  r = R.version.string, packages = list(decontX = as.character(packageVersion("decontX")),
                                                        Matrix = as.character(packageVersion("Matrix"))),
                  seed = seed, inputs = as.list(tools::md5sum(file.path(d_in, c("samples.tsv", "genes.tsv")))),
                  outputs = file.path(d_out, "samples.tsv")),
             file.path(logdir, "03_decontx.session.json"), auto_unbox = TRUE, pretty = TRUE)
}

if (args == "--collect") collect() else run_sample(args)
