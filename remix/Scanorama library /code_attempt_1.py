import anndata as ad
from typing import Dict, Any
import numpy as np
import scanorama

config = {}

def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """Batch effect correction using Scanorama's correct_scanpy.

    Reads adata.X and uses adata.obs['batch'] to split the data into per-batch AnnData objects.
    Runs batch integration with return_dimred=True to obtain integrated embeddings per batch,
    concatenates the results back into a single AnnData, and stores the batch-integrated data in
    .obsm['X_emb'] of the returned AnnData.

    Parameters
    ----------
    adata : AnnData
        Data with gene expression in .X and batch labels in .obs['batch'].
    config : dict, optional
        Not used directly here, kept for API compatibility.

    Returns
    -------
    AnnData
        A single AnnData object containing the corrected data, with integrated embeddings stored in
        .obsm['X_emb'].
    """
    if 'batch' not in adata.obs.columns:
        raise ValueError("adata.obs must contain a 'batch' column indicating batch labels.")

    # Build batch groups in the order of first appearance to preserve original ordering
    batch_order = []
    seen = set()
    for b in adata.obs['batch'].astype(str).tolist():
        if b not in seen:
            seen.add(b)
            batch_order.append(b)

    # Create per-batch AnnData slices
    adatas = [adata[adata.obs['batch'].astype(str) == b].copy() for b in batch_order]

    # Ensure all subsets share identical gene names
    base_vars = adata.var_names
    for a in adatas:
        if not a.var_names.equals(base_vars):
            raise ValueError("All subsets must have identical var_names for batch correction.")

    # Run Scanorama batch correction with embedded low-D embeddings returned
    corrected_adatas = scanorama.correct_scanpy(adatas, return_dimred=True)

    # Concatenate corrected subsets back into a single AnnData
    adata_corrected = ad.concat(corrected_adatas)

    # Assemble integrated embeddings from per-subset embeddings in the same order
    try:
        X_emb = np.vstack([cd.obsm['X_scanorama'] for cd in corrected_adatas])
        adata_corrected.obsm['X_emb'] = X_emb
    except Exception as e:
        raise RuntimeError("Failed to assemble integrated embeddings into .obsm['X_emb']: " + str(e))

    return adata_corrected
