import anndata as ad
from typing import Dict, Any

# Optional: import harmony_integrate from scanpy
try:
    from scanpy.external.pp import harmony_integrate  # preferred path in many Scanpy versions
except Exception:
    try:
        from scanpy.external import harmony_integrate  # fallback path
    except Exception as e:
        raise ImportError("Harmony integration function could not be imported. Ensure your Scanpy version supports harmony_integrate.") from e

config = {}

def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """Batch effect correction using Harmony integration.

    This function:
    - Ensures PCA embeddings exist (computes X_pca if necessary).
    - Runs harmony_integrate on the given batch label stored in adata.obs['batch'].
    - Stores the corrected, batch-integrated embeddings in adata.obsm['X_emb'].

    Parameters:
    - adata: AnnData object with n_obs x n_vars, and adata.obs['batch'] indicating batch
    - config: Optional dict for Harmony configuration. Recognized keys:
        - harmony_args: dict of arguments passed to harmony_integrate (e.g., max_iter, sigma)
        - n_pcs: number of PCA components to compute if PCA is missing (default 50)
        - random_state: random state for reproducibility
        - basis: embedding basis to use for Harmony (default 'X_pca')
    Returns:
    - The same AnnData object with integrated embeddings at adata.obsm['X_emb']
    """

    # Basic checks
    if 'batch' not in adata.obs:
        raise KeyError("adata.obs must contain a 'batch' column to run Harmony integration.")

    # Extract configuration
    harmony_args = config.get('harmony_args', {}) or {}
    n_pcs = int(config.get('n_pcs', 50))
    random_state = config.get('random_state', 0)
    basis = harmony_args.get('basis', 'X_pca')

    # Ensure PCA embeddings exist if Harmony expects X_pca
    import_scanpy = False
    try:
        import scanpy as sc
        import_scanpy = True
    except Exception:
        import_scanpy = False

    if import_scanpy:
        # If user requested X_pca, ensure it's computed
        if basis == 'X_pca':
            if 'X_pca' not in adata.obsm:
                # Compute PCA
                sc.pp.scale(adata, max_value=10)
                sc.tl.pca(adata, n_comps=n_pcs, random_state=random_state)
        else:
            # If another basis is requested but not present, try to compute PCA as fallback for compatibility
            if 'X_pca' not in adata.obsm:
                sc.pp.scale(adata, max_value=10)
                sc.tl.pca(adata, n_comps=n_pcs, random_state=random_state)
    else:
        raise RuntimeError("Scanpy is required to compute PCA embeddings before Harmony integration.")

    # Prepare harmony integration call
    harmony_kwargs = dict(harmony_args)  # shallow copy
    harmony_kwargs.setdefault('basis', basis)
    harmony_kwargs.setdefault('max_iter', 20)
    harmony_kwargs.setdefault('random_state', random_state)

    # Run Harmony integration: the integrated embedding is stored in adata.obsm['X_emb']
    harmony_integrate(adata, key='batch', **harmony_kwargs)

    if 'X_emb' not in adata.obsm:
        raise RuntimeError("Harmony integration did not produce 'X_emb' in adata.obsm.")

    return adata
