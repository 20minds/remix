import anndata as ad
from typing import Dict, Any
import numpy as np
import scipy.sparse as sp

config = {}

def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """Batch effect correction using BBKNN with PCA preprocessing.

    This function:
    - creates a copy of the input AnnData to avoid in-place mutations
    - imputes any NaNs in X to allow PCA and BBKNN to run
    - ensures a PCA representation exists (computes one if missing)
    - runs BBKNN to correct for batch effects using adata.obs['batch'] (or configured key)
    - computes a batch-integrated embedding via UMAP
    - stores the resulting embedding in adata.obsm['X_emb']

    Required adata structure:
    - adata.X must be n_obs x n_vars (dense or sparse)
    - adata.obs must contain a column for the batch labels (default 'batch')
    """

    # Work on a corrected copy to avoid mutating the input object outside
    adata_corrected = adata.copy()

    batch_key = config.get('batch_key', 'batch')
    neighbors_within_batch = config.get('neighbors_within_batch', 3)
    n_pcs = config.get('n_pcs', 50)
    bbknn_kwargs = config.get('bbknn_kwargs', {})

    if batch_key not in adata_corrected.obs.columns:
        raise ValueError(
            f"Batch key '{batch_key}' not found in adata.obs. Ensure the correct column name is provided."
        )

    # 0) Impute NaNs in X to allow PCA/BBKNN processing
    X = adata_corrected.X
    if sp.issparse(X):
        X = X.copy()
        if np.isnan(X.data).any():
            X.data[np.isnan(X.data)] = 0.0
        adata_corrected.X = X
    else:
        if np.isnan(X).any():
            # Compute per-feature means ignoring NaNs
            col_means = np.nanmean(X, axis=0)
            # If a column is all-NaN, replace by 0
            col_means[np.isnan(col_means)] = 0.0
            inds = np.where(np.isnan(X))
            X[inds] = np.take(col_means, inds[1])
            adata_corrected.X = X

    # 1) Ensure PCA is computed (useful representation for BBKNN)
    if 'X_pca' not in adata_corrected.obsm:
        try:
            import scanpy as sc
        except Exception as e:
            raise RuntimeError("scanpy is required to compute PCA: import failed.") from e

        if adata_corrected.X is None:
            raise ValueError("adata.X is empty; cannot compute PCA.")
        # Basic preprocessing to stabilize PCA
        sc.pp.normalize_total(adata_corrected, target_sum=1e4)
        sc.pp.log1p(adata_corrected)
        sc.tl.pca(adata_corrected, n_comps=n_pcs)
        if 'X_pca' not in adata_corrected.obsm:
            raise RuntimeError("PCA computation did not produce X_pca in obsm as expected.")

    # 2) Run BBKNN to align batches
    try:
        import bbknn
    except Exception as e:
        raise RuntimeError("bbknn package is required for batch correction but could not be imported.") from e

    bbknn_kwargs_copy = dict(bbknn_kwargs)
    bbknn.bbknn(
        adata_corrected,
        batch_key=batch_key,
        use_rep='X_pca',
        copy=False,
        neighbors_within_batch=neighbors_within_batch,
        **bbknn_kwargs_copy,
    )

    # 3) Compute a batch-integrated embedding via UMAP
    try:
        import scanpy as sc
    except Exception as e:
        raise RuntimeError("scanpy is required to compute UMAP embedding after BBKNN, but could not be imported.") from e

    sc.tl.umap(adata_corrected)

    # 4) Store the integrated embedding in obsm['X_emb'] (fallback to X_umap if needed)
    if 'X_umap' in adata_corrected.obsm:
        adata_corrected.obsm['X_emb'] = adata_corrected.obsm['X_umap'].copy()
    else:
        if 'X_pca' in adata_corrected.obsm:
            adata_corrected.obsm['X_emb'] = adata_corrected.obsm['X_pca'].copy()
        else:
            raise RuntimeError("UMAP embedding not created and X_pca not available for fallback.")

    return adata_corrected
