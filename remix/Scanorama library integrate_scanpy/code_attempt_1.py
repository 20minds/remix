import anndata as ad
from typing import Dict, Any
import numpy as np
import scanorama

config = {}


def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """Batch effect correction using Scanorama via integrate_scanpy.

    Reads adata.X and uses adata.obs['batch'] to split into batches, runs the
    integration, and places the batch-integrated embedding in adata.obsm['X_emb'].

    Parameters
    ----------
    adata : AnnData
        Input AnnData containing genes (n_vars) and cells (n_obs).
    config : dict
        Additional keyword arguments forwarded to scanorama.integrate_scanpy.

    Returns
    -------
    AnnData
        The same AnnData object with a new field in .obsm['X_emb'] containing
        the batch-integrated embedding for all cells.
    """
    # Ensure batch information exists
    if 'batch' not in adata.obs.columns:
        raise ValueError("adata.obs must contain a 'batch' column for batch correction.")

    # Split the data by batch into per-batch AnnData objects
    batch_ids = adata.obs['batch'].astype(str).unique().tolist()
    per_batch_adatas = []
    index_maps = []  # maps from per-batch indices back to original indices
    for bid in batch_ids:
        mask = adata.obs['batch'] == bid
        sub = adata[mask].copy()
        per_batch_adatas.append(sub)
        index_maps.append(np.where(mask.values)[0])

    # Run Scanorama integration on the per-batch AnnData objects
    scanorama.integrate_scanpy(per_batch_adatas, **config)

    # Determine embedding dimensionality from the first batch's X_emb
    if 'X_emb' not in per_batch_adatas[0].obsm:
        raise RuntimeError("Batch integration did not produce 'X_emb' in per-batch AnnData objects.")
    emb_dim = per_batch_adatas[0].obsm['X_emb'].shape[1]

    # Assemble the full embedding for all cells in the original order
    X_emb = np.zeros((adata.n_obs, emb_dim), dtype=per_batch_adatas[0].obsm['X_emb'].dtype)
    for idxs, sub in zip(index_maps, per_batch_adatas):
        if 'X_emb' not in sub.obsm:
            raise RuntimeError("One of the per-batch results is missing 'X_emb'.")
        X_emb[idxs, :] = sub.obsm['X_emb']

    # Attach the integrated embedding to the original AnnData object
    if adata.obsm is None:
        adata.obsm = {}
    adata.obsm['X_emb'] = X_emb

    return adata
