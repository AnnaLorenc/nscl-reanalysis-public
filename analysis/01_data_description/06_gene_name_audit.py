# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 01.6 Gene-name audit: are mitochondrial / ribosomal genes removed, or only renamed? (D-001 follow-up)
# Looks at (1) alias patterns in `var_names` and text columns of `var`; (2) the most expressed genes overall
# and per sample (renamed MT/ribosomal genes would still be among them, under an odd name); (3) the rank of
# genes normally near the top in PBMC data; (4) gene names that do not look like gene symbols.
# Input: `ingested.h5ad` (raw counts in `X`). Output: `results/01_data_description/gene_name_audit/*.tsv`.

# %%
from nsclc_pbmc.genes import alias_hits, expected_ranks, gene_stats, odd_names, top_genes_by_group
from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("06_gene_name_audit")
ga = cfg["gene_audit"]
src = path(cfg["inputs"]["ingested"])
out = path(cfg["outputs"]["results_01"]) / "gene_name_audit"
out.mkdir(parents=True, exist_ok=True)
written = []

a = read_h5ad(src)
log.info("%s", a)

# %% (1) Alias patterns
alias = alias_hits(a.var_names, a.var, ga["patterns"])
alias.to_csv(out / "alias_hits.tsv", sep="\t", index=False)
written.append(str(out / "alias_hits.tsv"))
log.info("\n%s", alias.to_string(index=False))

# %% (2) Most expressed genes, overall and per sample
stats = gene_stats(a.X, a.var_names)
stats.head(100).to_csv(out / "top_genes_overall.tsv", sep="\t", index=False)
top = top_genes_by_group(a.X, a.var_names, a.obs["sample_id"], n=ga["top_n"])
top.to_csv(out / "top_genes_per_sample.tsv", sep="\t", index=False)
written += [str(out / "top_genes_overall.tsv"), str(out / "top_genes_per_sample.tsv")]
log.info("top 15 genes overall:\n%s", stats.head(15).to_string(index=False))

# %% (3) Expected top PBMC genes: present? rank?
exp = expected_ranks(stats, ga["expected_genes"])
exp.to_csv(out / "expected_genes_rank.tsv", sep="\t", index=False)
written.append(str(out / "expected_genes_rank.tsv"))
log.info("expected genes missing: %s", ", ".join(exp.loc[~exp["present"], "gene"]) or "none")

# %% (4) Unusual gene names
odd = odd_names(stats, ga["odd_name_regex"])
odd.head(200).to_csv(out / "odd_gene_names.tsv", sep="\t", index=False)
written.append(str(out / "odd_gene_names.tsv"))
log.info("%d genes with unusual names", len(odd))

write_session_info(out.parent, "06_gene_name_audit.py", inputs={str(src): md5sum(src)}, outputs=written)
