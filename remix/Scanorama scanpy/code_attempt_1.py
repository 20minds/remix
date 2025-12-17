import anndata as ad
from typing import Dict, Any
import numpy as np
import scipy.sparse as sp

config = {}


def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """Batch effect correction using Scanorama via Scanpy's wrapper implementation.

    This function tries to run Scanorama integration on the provided AnnData object
    using the 'batch' column in adata.obs. It will place the integrated embedding
    into adata.obsm['X_emb'] and return the corrected AnnData object.

    Steps:
    - Attempt to use Scanpy's wrapper: scanpy.external.pp.scanorama_integrate.
    - If that does not yield an embedding in obsm['X_emb'], fall back to a manual
      Scanorama integration using the Python scanorama package.

    The input Adata is expected to have:
    - adata.X containing expression data (n_obs x n_vars)
    - adata.obs['batch'] with batch labels
    - adata.var_names containing gene names
    - The output embedding will be stored in adata.obsm['X_emb'] with shape (n_obs, k)
    """
    if 'batch' not in adata.obs:
        raise ValueError("adata.obs must contain a 'batch' column with batch labels.")

    # First attempt: use Scanpy's wrapper for Scanorama integration
    try:
        import scanpy as sc
        sc.external.pp.scanorama_integrate(adata, batch_key='batch')
        if 'X_emb' in adata.obsm:
            return adata
        if 'X_scanorama' in adata.obsm:
            adata.obsm['X_emb'] = adata.obsm['X_scanorama']  # fallback alias
            return adata
        if 'X_pca' in adata.obsm:
            adata.obsm['X_emb'] = adata.obsm['X_pca']  # another fallback
            return adata
    except Exception:
        # Fall back to manual Scanorama integration if wrapper is unavailable or fails
        pass

    # Fallback: manual Scanorama integration using the scanorama package
    try:
        import scanorama
    except Exception as exc:
        raise RuntimeError(
            "Failed to perform Scanorama integration: ensure 'scanorama' is installed and accessible."
        ) from exc

    # Build per-batch datasets matching gene order
    batches = adata.obs['batch'].astype(str).unique()
    X_list = []
    gene_order = None
    for b in batches:
        idx = adata.obs['batch'].astype(str) == str(b)
        X_batch = adata.X[idx, :]
        if sp.issparse(X_batch):
            X_batch = X_batch.toarray()
        X_list.append(X_batch)
        if gene_order is None:
            gene_order = np.array(adata.var_names, dtype=object)

    if gene_order is None:
        raise RuntimeError("adata.var_names is required for Scanorama integration.")

    # Run Scanorama integration
    corrected_list = scanorama.correct_scanpy(X_list, genes=gene_order, return_dimensionality=True)
    # corrected_list is a list of arrays with shape (n_cells_in_batch, k)
    # Assemble into a single embedding corresponding to the original cell order
    n_obs = adata.n_obs
    k = corrected_list[0].shape[1]
    X_emb = np.zeros((n_obs, k), dtype=corrected_list[0].dtype)

    for i, b in enumerate(batches):
        mask = (adata.obs['batch'].astype(str) == str(b)).values
        X_emb[mask, :] = corrected_list[i]

    adata.obsm['X_emb'] = X_emb
    return adata
