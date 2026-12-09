# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 06 L0c: resource snapshots (PROGENy, CollecTRI, MSigDB Hallmark and GO BP, HGNC gene annotation)
# OmniPath is a live web service whose content changes, so each resource is downloaded **once** to `data/external/`
# and L2 reads only the saved files.
# - Downloads only files that are missing (`--refresh` downloads again; a changed md5 then stops unless
#   `--allow-change`). Date, source, decoupler version and md5 go to `data/external/MANIFEST.tsv`.
# - Full tables are stored: PROGENy with all genes at decoupler 2.2.0 defaults (padj < 0.05, no top-N cut; the cut
#   `l2.progeny_top` is applied when scoring), CollecTRI as delivered, Hallmark via `op.hallmark`, GO BP from the
#   same OmniPath MSigDB table (collection `go_biological_process`), with OmniPath complexes (`COMPLEX:A_B`) split
#   into their genes exactly as `op.hallmark` does. Hallmark and GO BP are therefore from the same MSigDB copy.
# - Gene annotation: the HGNC complete set, as downloaded.
# - Symbol check against the genes of the data (`--genes-from`, default the frozen object): per resource, targets
#   found / missing, and missing ones that HGNC previous or alias symbols link to a gene in the data.
# Outputs: the files of `biology06.resources.files`; `<results_dir>/L0_shared/resources/resource_gene_check.tsv`,
# `resource_gene_check_missing.tsv` (one row per missing target), `data_genes_hgnc.tsv` (data genes vs HGNC).

# %%
import argparse
import urllib.request
from datetime import date
from importlib.metadata import version

import anndata as ad
import decoupler as dc
import pandas as pd

from nsclc_pbmc.io import md5sum
from nsclc_pbmc.utils import get_logger, load_config, path, write_session_info

ap = argparse.ArgumentParser()
ap.add_argument("--genes-from", help="h5ad whose var_names are the data genes (default: biology06.freeze_object)")
ap.add_argument("--refresh", action="store_true", help="download again even if the file exists")
ap.add_argument("--allow-change", action="store_true", help="accept a changed md5 on --refresh")
args = ap.parse_args()

cfg = load_config()
b = cfg["biology06"]
log = get_logger("06_L0_03_resources")
files = {k: path(v) for k, v in b["resources"]["files"].items()}
manifest = files["progeny"].parent / "MANIFEST.tsv"
out = path(b["results_dir"]) / "L0_shared" / "resources"
out.mkdir(parents=True, exist_ok=True)
DC = f"decoupler {version('decoupler')}"


# %%
def split_complexes(df: pd.DataFrame) -> pd.DataFrame:
    """OmniPath MSigDB rows (geneset, genesymbol) -> (source, target); COMPLEX:A_B split into A and B (as op.hallmark)."""
    df = df[["geneset", "genesymbol"]].copy()
    df["genesymbol"] = df["genesymbol"].str.replace("COMPLEX:", "").str.split("_")
    df = df.explode("genesymbol").rename(columns={"geneset": "source", "genesymbol": "target"})
    return df.drop_duplicates(["source", "target"]).reset_index(drop=True)


def fetch(name: str) -> tuple[pd.DataFrame | bytes, str]:
    """Download one resource; returns the table (or raw bytes for HGNC) and the MANIFEST source text."""
    if name == "progeny":
        return dc.op.progeny(organism="human"), f"{DC} op.progeny(organism='human'), defaults top=inf, thr_padj=0.05 (OmniPath)"
    if name == "collectri":
        return dc.op.collectri(organism="human"), f"{DC} op.collectri(organism='human') (OmniPath)"
    if name == "hallmark":
        return dc.op.hallmark(organism="human"), f"{DC} op.hallmark (OmniPath copy of MSigDB H; release not stated)"
    if name == "go_bp":
        m = dc.op.resource("MSigDB", organism="human")
        g = split_complexes(m[m["collection"] == "go_biological_process"])
        return g, f"{DC} op.resource('MSigDB'), collection go_biological_process, complexes split (OmniPath; release not stated)"
    if name == "gene_annotation":
        url = b["resources"]["hgnc_url"]
        with urllib.request.urlopen(url, timeout=300) as r:
            return r.read(), f"HGNC complete set, {url}"
    raise ValueError(name)


def add_manifest_row(f, source: str) -> None:
    """One MANIFEST row per file; a different md5 for a listed file stops the run unless --allow-change."""
    man = pd.read_csv(manifest, sep="\t")
    md5, prev = md5sum(f), man.loc[man["file"] == f.name]
    if len(prev) and prev["md5"].iloc[0] != md5 and not args.allow_change:
        raise ValueError(f"{f.name}: md5 {md5} differs from MANIFEST ({prev['md5'].iloc[0]}); rerun with --allow-change")
    row = pd.DataFrame([{"file": f.name, "md5": md5, "size_bytes": f.stat().st_size, "source": source,
                         "date_added": date.today().isoformat()}])
    if len(prev):
        man.loc[man["file"] == f.name, row.columns] = row.iloc[0].to_numpy()
    else:
        man = pd.concat([man, row])
    man.to_csv(manifest, sep="\t", index=False)   # existing rows keep their order


# %% Download what is missing
for name, f in files.items():
    if f.exists() and not args.refresh:
        log.info("%s: %s exists, not downloaded", name, f.name)
        continue
    obj, source = fetch(name)
    if isinstance(obj, bytes):
        f.write_bytes(obj)
    else:
        obj.to_csv(f, sep="\t", index=False)
    add_manifest_row(f, source)
    log.info("%s: written %s", name, f.name)

# %% Data genes against HGNC
genes_h5ad = path(b["freeze_object"]) if args.genes_from is None else args.genes_from
data_genes = pd.Index(ad.read_h5ad(genes_h5ad, backed="r").var_names)
hgnc = pd.read_csv(files["gene_annotation"], sep="\t", dtype=str,
                   usecols=["symbol", "name", "locus_group", "locus_type", "prev_symbol", "alias_symbol"])
other = pd.concat([hgnc[["symbol", c]].rename(columns={c: "other"}).assign(kind=c) for c in ("prev_symbol", "alias_symbol")])
other = other.dropna().assign(other=lambda d: d["other"].str.split("|")).explode("other")
approved = set(hgnc["symbol"])
dg = pd.DataFrame({"gene": data_genes})
dg["hgnc_status"] = "not_found"
dg.loc[dg["gene"].isin(other.loc[other["kind"] == "alias_symbol", "other"]), "hgnc_status"] = "alias_symbol"
dg.loc[dg["gene"].isin(other.loc[other["kind"] == "prev_symbol", "other"]), "hgnc_status"] = "prev_symbol"
dg.loc[dg["gene"].isin(approved), "hgnc_status"] = "approved"
dg.to_csv(out / "data_genes_hgnc.tsv", sep="\t", index=False)
log.info("data genes vs HGNC: %s", dg["hgnc_status"].value_counts().to_dict())

# %% Resource targets against the data genes
in_data = set(data_genes)
# HGNC links from a missing target to data genes, one direction per case (an alias can belong to another gene:
# CCN1 is the approved symbol of the former CYR61 and an old alias of CCNA2):
# - target is an approved symbol -> its own previous / alias symbols that are in the data;
# - target is not approved -> the approved symbol(s) listing it as previous / alias, if in the data.
# A data gene whose name is itself a current approved symbol is never linked (MYL1 has the alias MLC1, but MLC1 in
# the data is the gene MLC1). A target linked to more than one data gene is marked ambiguous in `n_linked`.
own = other[other["other"].isin(in_data) & ~other["other"].isin(approved)]   # approved symbol -> its old names in the data
to_approved = other[~other["other"].isin(approved) & other["symbol"].isin(in_data)]


def link(target: str) -> tuple[str, str]:
    if target in approved:
        hit = own[own["symbol"] == target]
        return ";".join(sorted(set(hit["other"]))), ";".join(sorted(set(hit["kind"])))
    hit = to_approved[to_approved["other"] == target]
    return ";".join(sorted(set(hit["symbol"]))), ";".join(sorted(set(hit["kind"])))

summary, missing = [], []
for name in b["l2"]["resources"]:
    t = pd.read_csv(files[name], sep="\t", usecols=["source", "target"])
    targets = pd.Index(t["target"].unique())
    miss = targets[~targets.isin(in_data)]
    lk = pd.DataFrame([link(g) for g in miss], columns=["data_genes_linked_by_hgnc", "link_kind"], index=miss)
    lk["n_linked"] = lk["data_genes_linked_by_hgnc"].map(lambda s: len(s.split(";")) if s else 0)
    linked = lk[lk["n_linked"] == 1]
    summary.append({"resource": name, "n_sources": t["source"].nunique(), "n_targets": len(targets),
                    "n_in_data": len(targets) - len(miss), "n_missing": len(miss),
                    "n_missing_linked_by_hgnc": len(linked), "n_missing_ambiguous": int((lk["n_linked"] > 1).sum()),
                    "pct_targets_in_data": round(100 * (len(targets) - len(miss)) / len(targets), 1)})
    missing.append(pd.DataFrame({"resource": name, "target": miss,
                                 "hgnc_approved": miss.isin(approved),
                                 "data_genes_linked_by_hgnc": lk["data_genes_linked_by_hgnc"].to_numpy(),
                                 "link_kind": lk["link_kind"].to_numpy(), "n_linked": lk["n_linked"].to_numpy()}))
summary = pd.DataFrame(summary)
summary.to_csv(out / "resource_gene_check.tsv", sep="\t", index=False)
pd.concat(missing).to_csv(out / "resource_gene_check_missing.tsv", sep="\t", index=False)
log.info("resource targets vs data genes (pct_targets_in_data = %% of each resource's distinct targets):\n%s",
         summary.to_string(index=False))

write_session_info(out, __file__, {str(f): md5sum(f) for f in files.values()} | {str(genes_h5ad): "not computed (var_names only)"},
                   [str(out / n) for n in ("data_genes_hgnc.tsv", "resource_gene_check.tsv", "resource_gene_check_missing.tsv")])
