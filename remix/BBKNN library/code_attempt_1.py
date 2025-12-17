import anndata as ad
from typing import Dict, Any

config = {}


def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """Batch effect correction using BBKNN.

    This function:
    - ensures a PCA representation exists (computes one if missing)
    - runs BBKNN to correct for batch effects using adata.obs['batch']
    - computes a batch-integrated embedding via UMAP
    - stores the resulting embedding in adata.obsm['X_emb']

    Parameters
    - adata: AnnData object with n_obs x n_vars
    - config: optional dict of configuration for BBKNN and PCA steps
        Possible keys:
          - 'batch_key': column in adata.obs that contains batch labels (default 'batch')
          - 'neighbors_within_batch': int, number of neighbours to report per batch (default 3)
          - 'bbknn_kwargs': dict, extra kwargs passed to bbknn.bbknn
          - 'n_pcs': int, number of PCA components if PCA needs to be computed (default 50)
    """

    # 1) Ensure PCA representation exists to feed BBKNN
    batch_key = config.get('batch_key', 'batch')
    neighbors_within_batch = config.get('neighbors_within_batch', 3)
    n_pcs = config.get('n_pcs', 50)

    if 'X_pca' not in adata.obsm:
        # Compute minimal normalization and PCA if not present
        try:
            import scanpy as sc
        except Exception as e:
            raise RuntimeError("scanpy is required to compute PCA: import failed.") from e

        # Basic preprocessing to get a reasonable PCA basis
        if adata.X is None:
            raise ValueError("adata.X is empty; cannot compute PCA.")
        # Normalize and log1p for PCA stability
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.tl.pca(adata, n_comps=n_pcs)
        # After this, adata.obsm['X_pca'] should exist
        if 'X_pca' not in adata.obsm:
            raise RuntimeError("PCA computation did not produce X_pca in obsm as expected.")

    # 2) Run BBKNN to align batches
    try:
        import bbknn
    except Exception as e:
        raise RuntimeError("bbknn package is required for batch correction but could not be imported.") from e

    bbknn_kwargs = config.get('bbknn_kwargs', {})
    bbknn.bbknn(
        adata,
        batch_key=batch_key,
        use_rep='X_pca',
        neighbors_within_batch=neighbors_within_batch,
        copy=False,
        **bbknn_kwargs,
    )

    # 3) Compute a batch-integrated embedding via UMAP using the corrected graph
    try:
        import scanpy as sc
    except Exception as e:
        raise RuntimeError("scanpy is required to compute UMAP embedding after BBKNN, but could not be imported.") from e

    sc.tl.umap(adata)

    # 4) Store the integrated embedding in obsm['X_emb'] for downstream use
    if 'X_umap' in adata.obsm:
        adata.obsm['X_emb'] = adata.obsm['X_umap'].copy()
    else:
        # Fallback: if UMAP failed, try to use the PCA embedding as a placeholder
        if 'X_pca' in adata.obsm:
            adata.obsm['X_emb'] = adata.obsm['X_pca'].copy()
        else:
            raise RuntimeError("UMAP embedding not created and X_pca not available for fallback.")

    return adata
