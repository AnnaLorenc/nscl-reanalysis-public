"""Tiny synthetic PBMC dataset with planted effects, for end-to-end checks of the pipeline code (any step).

The object mirrors the layout of the frozen `clean_vN.h5ad` (04 §4.5): raw integer counts in `layers["counts"]`,
log-normalised CP10k in `X`, the obs columns the steps read (sample_id, response, irae_cat, sex, the CellTypist
label columns, QC metrics, `qc_flag_*` all False), `var` with gene_symbol / feature_name / ambient_prone, and an
author-like UMAP in `obsm["X_umap_author"]`. Patients copy the real design: 33 samples with the received
response × irAE table (CR 7, AR 8, priR 13, NE 5) and 3 women (one priR, sex calls of step 01).

Planted truth (stored in `uns["synthetic_truth"]`, so checks read it instead of hard-coding it):
- DE: genes DE_UP (10 genes) x `de_fold` higher in resp (CR + AR) than priR, in the cell types of DE_TYPES only
  (coarse "T cells", i.e. both of its fine types).
- Composition: the coarse type COMP_TYPE ("ILC", fine "CD16+ NK cells") has `comp_fold` x the share in resp.
  Proportions sum to 1, so every other type is lower in resp by the closure factor (about 0.93 with the defaults,
  `uns["synthetic_truth"]["closure_ratio_others"]`); with sampling noise between patients (Dirichlet, concentration
  200) a single draw can show larger differences in other types (seed 0: monocytes 0.79), which propeller then
  reports correctly. Judge composition checks against the realised shares, not only the planted fold.
- Ex vivo activation: per-patient score (Marsh genes up in every cell type), independent of response.
- Everything else is null: patient-level noise only (log-normal per patient x gene, sd `patient_sd`).
- Rare types (Plasma cells, pDC) have too few cells for the D-008 / D-031 rules, so the "not tested" paths run.

Use `make_synthetic()` in tests; `python -m nsclc_pbmc.synthetic --out <repo copy>` writes the object, its md5 in
`data/processed/MANIFEST.tsv` and a step-03 artefact score table, so step 06 runs on it unchanged. Never write
into the real repo: the 06 builder would accept the synthetic object only if the manifest is changed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

# coarse (Immune_All_High) -> fine (Immune_All_Low) types and the mean share of cells per sample
CELL_TYPES = {
    "T cells": {"Tcm/Naive helper T cells": 0.28, "Tem/Effector cytotoxic T cells": 0.14},
    "Monocytes": {"Classical monocytes": 0.22, "Non-classical monocytes": 0.06},
    "ILC": {"CD16+ NK cells": 0.12},
    "B cells": {"Naive B cells": 0.08, "Memory B cells": 0.05},
    "DC": {"DC2": 0.03},
    "Plasma cells": {"Plasma cells": 0.004},
    "pDC": {"pDC": 0.004},
}
MARKERS = {   # high in their lineage; also used by the 03 lineage-marker code
    "T cells": ["CD3D", "CD3E", "IL7R", "CCR7", "CD8A", "GZMK"],
    "Monocytes": ["CD14", "LYZ", "S100A8", "S100A9", "FCGR3A", "VCAN"],
    "ILC": ["NKG7", "GNLY", "KLRD1", "FCGR3A"],
    "B cells": ["CD79A", "CD79B", "MS4A1"],
    "DC": ["CLEC10A", "CD1C", "FCER1A"],
    "Plasma cells": ["JCHAIN", "MZB1"],
    "pDC": ["LILRA4", "IL3RA"],
}
MARSH = ["JUNB", "JUN", "FOS", "DUSP1", "NFKBIA", "ZFP36", "DDIT4", "CXCR4", "CCL4"]   # config/03_qc.yaml (D-040)
SEX_GENES = {"female": ["XIST"], "male": ["RPS4Y1", "DDX3Y", "UTY"]}
OTHER_GENES = ["MALAT1", "HBB", "HBA1", "HBA2", "PPBP", "PF4", "TRAV1-2", "TRBV20-1", "IGHV3-23", "TRAC", "IGKC"]
DE_UP = [f"SYNDE{i}" for i in range(1, 11)]
DE_TYPES = ["T cells"]
COMP_TYPE = "ILC"

# received design: (response, irae_cat) -> number of patients (02 cross-tab of clean_v2)
DESIGN = {("CR", "mild_mod"): 4, ("CR", "none"): 3, ("AR", "none"): 5, ("AR", "mild_mod"): 2, ("AR", "severe"): 1,
          ("priR", "none"): 12, ("priR", "severe"): 1, ("NE", "severe"): 5}
RESPONDERS = {"CR", "AR"}
SAMPLE_PREFIX = {"CR": "CR", "AR": "DR", "priR": "PD", "NE": "NE"}   # as in the received sample_id names


def _patients(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for (resp, irae), n in DESIGN.items():
        rows += [{"response": resp, "irae_cat": irae} for _ in range(n)]
    pm = pd.DataFrame(rows)
    pm["sample_id"] = [f"{SAMPLE_PREFIX[r]}_S{i + 1:02d}" for i, r in enumerate(pm["response"])]
    pm["sex"] = "male"
    pm.loc[pm.index[pm["response"] == "priR"][:1], "sex"] = "female"     # one woman among the 28 resp + priR
    pm.loc[pm.index[pm["response"] == "NE"][:2], "sex"] = "female"       # three women in all
    pm["ex_vivo"] = rng.normal(0, 1, len(pm))                            # independent of response (null)
    return pm.set_index("sample_id")


def make_synthetic(seed: int = 0, cells_per_sample: int = 400, n_background: int = 300, de_fold: float = 2.0,
                   comp_fold: float = 1.6, patient_sd: float = 0.25, mean_umi: float = 2500.0) -> ad.AnnData:
    """Build the synthetic object (about 13,000 cells x 350 genes with the defaults)."""
    rng = np.random.default_rng(seed)
    pm = _patients(rng)
    marker_genes = sorted({g for gs in MARKERS.values() for g in gs})
    genes = list(dict.fromkeys(marker_genes + MARSH + [g for gs in SEX_GENES.values() for g in gs] + OTHER_GENES
                               + DE_UP + [f"SYNBG{i}" for i in range(1, n_background + 1)]))
    gi = {g: i for i, g in enumerate(genes)}
    fine = [(c, f, s) for c, fs in CELL_TYPES.items() for f, s in fs.items()]

    # base expression profile per fine type (relative rates; markers of the coarse lineage x 20)
    base = {}
    for c, f, _ in fine:
        mu = rng.gamma(0.6, 1.0, len(genes))
        mu[[gi[g] for g in MARKERS[c]]] *= 20
        mu[[gi[g] for g in SEX_GENES["female"] + SEX_GENES["male"]]] = 0
        mu[gi["MALAT1"]] = 30
        base[f] = mu

    obs_rows, blocks = [], []
    for sid, p in pm.iterrows():
        resp = p["response"] in RESPONDERS
        share = np.array([s * (comp_fold if (resp and c == COMP_TYPE) else 1.0) for c, _, s in fine])
        share = rng.dirichlet(share / share.sum() * 200)                     # sample-to-sample variation
        n_cells = rng.multinomial(cells_per_sample, share)
        pat = np.exp(rng.normal(0, patient_sd, len(genes)))                  # patient effect per gene (all types)
        for (c, f, _), n in zip(fine, n_cells):
            if n == 0:
                continue
            mu = base[f] * pat
            if resp and c in DE_TYPES:
                mu[[gi[g] for g in DE_UP]] *= de_fold
            mu[[gi[g] for g in MARSH]] *= np.exp(0.4 * p["ex_vivo"])
            for g in SEX_GENES[p["sex"]]:
                mu[gi[g]] = 2.0
            mu = mu / mu.sum()
            lib = rng.lognormal(np.log(mean_umi), 0.3, n)
            blocks.append(sp.csr_matrix(rng.poisson(np.outer(lib, mu)).astype(np.float32)))
            obs_rows += [{"sample_id": sid, "celltypist_Immune_All_High": c, "celltypist_Immune_All_Low": f}] * n
    counts = sp.vstack(blocks).tocsr()
    obs = pd.DataFrame(obs_rows)
    obs.index = [f"{s}_cell{i}" for i, s in enumerate(obs["sample_id"])]
    for col in ("response", "irae_cat", "sex"):
        obs[col] = pm.loc[obs["sample_id"], col].to_numpy()
    obs["orig.ident"] = obs["sample_id"]
    obs["n_umi"] = np.asarray(counts.sum(axis=1)).ravel().astype(np.int64)
    obs["n_genes"] = np.asarray((counts > 0).sum(axis=1)).ravel().astype(np.int32)
    tot = np.maximum(obs["n_umi"].to_numpy(), 1)

    def frac(gs):
        return np.asarray(counts[:, [gi[g] for g in gs]].sum(axis=1)).ravel() / tot

    obs["frac_hb"], obs["frac_platelet"], obs["frac_malat1"] = frac(["HBB", "HBA1", "HBA2"]), frac(["PPBP", "PF4"]), \
        frac(["MALAT1"])
    for flag in ("multiplet", "multiplet_cluster", "rbc", "platelet", "platelet_monocyte", "low_quality_low",
                 "low_quality_high", "malat1_high", "malat1_low", "sex_discordant"):
        obs[f"qc_flag_{flag}"] = False
    obs["qc_remove"] = False
    for col in ("sample_id", "orig.ident", "response", "irae_cat", "sex", "celltypist_Immune_All_High",
                "celltypist_Immune_All_Low"):
        obs[col] = obs[col].astype("category")

    x = counts.multiply(1e4 / tot[:, None]).tocsr()
    x.data = np.log1p(x.data)
    centre = {f: rng.normal(0, 8, 2) for _, f, _ in fine}
    umap = np.vstack([centre[f] for f in obs["celltypist_Immune_All_Low"]]) + rng.normal(0, 1, (len(obs), 2))
    var = pd.DataFrame({"gene_symbol": genes, "feature_name": genes,
                        "ambient_prone": [g in {"HBB", "HBA1", "HBA2", "LYZ", "S100A8", "S100A9"} for g in genes]},
                       index=genes)
    a = ad.AnnData(X=x.astype(np.float32), obs=obs, var=var, layers={"counts": counts},
                   obsm={"X_umap_author": umap.astype(np.float32)})
    a.uns["object_version"] = "synthetic"
    a.uns["synthetic_truth"] = {
        "seed": seed, "de_genes": DE_UP, "de_types_high": DE_TYPES, "de_types_low": list(CELL_TYPES[DE_TYPES[0]]),
        "de_fold": de_fold, "de_direction": "higher in CR and AR than priR",
        "composition_type_high": COMP_TYPE, "composition_types_low": list(CELL_TYPES[COMP_TYPE]),
        "comp_fold": comp_fold, "closure_ratio_others": round(1 / (1 + (comp_fold - 1) * sum(
            CELL_TYPES[COMP_TYPE].values()) / sum(s for _, _, s in fine)), 3),
        "rare_types": ["Plasma cells", "pDC"],
        "ex_vivo_genes": MARSH, "ex_vivo_by_sample": pm["ex_vivo"].round(4).to_dict(),
    }
    return a


def artefact_table(a: ad.AnnData) -> pd.DataFrame:
    """Per-sample table in the layout of results/03_qc_batch/artefact/artefact_scores_by_sample.tsv: the planted
    ex vivo score (plus noise) and null scores for the other columns that step 06 reads."""
    rng = np.random.default_rng(a.uns["synthetic_truth"]["seed"] + 1)
    ev = pd.Series(a.uns["synthetic_truth"]["ex_vivo_by_sample"])
    pm = a.obs.groupby("sample_id", observed=True)[["response", "irae_cat"]].first().loc[ev.index]
    t = pd.DataFrame({"ex_vivo_activation_marsh": (0.4 + 0.1 * ev + rng.normal(0, 0.02, len(ev))).round(4)},
                     index=ev.index)
    for col in ("hallmark_hypoxia", "hallmark_tnfa_nfkb", "storage_score"):
        t[col] = rng.normal(0.2, 0.05, len(ev)).round(4)
    t.index.name = "sample_id"
    return t.join(pm)


def write_synthetic_repo(root: str | Path, seed: int = 0, **kw) -> Path:
    """Write the object as data/processed/clean_v2.h5ad under `root` (a copy of the repo), record its md5 in
    data/processed/MANIFEST.tsv (replacing that file), and write the step-03 artefact table. Returns the object."""
    from nsclc_pbmc.io import md5sum

    root = Path(root)
    if (root / ".git").exists() and not (root / ".synthetic_copy").exists():
        raise RuntimeError(f"{root} looks like a real repo; create {root}/.synthetic_copy to confirm it is a copy")
    a = make_synthetic(seed=seed, **kw)
    obj = root / "data" / "processed" / "clean_v2.h5ad"
    obj.parent.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(obj)
    pd.DataFrame([{"file": obj.name, "md5": md5sum(obj), "size_bytes": obj.stat().st_size,
                   "source": "nsclc_pbmc.synthetic", "date_added": pd.Timestamp.now().date().isoformat()}]).to_csv(
        obj.parent / "MANIFEST.tsv", sep="\t", index=False)
    art = root / "results" / "03_qc_batch" / "artefact" / "artefact_scores_by_sample.tsv"
    art.parent.mkdir(parents=True, exist_ok=True)
    artefact_table(a).to_csv(art, sep="\t")
    return obj


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="root of a COPY of the repo (must contain .synthetic_copy)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    print(write_synthetic_repo(args.out, seed=args.seed))
