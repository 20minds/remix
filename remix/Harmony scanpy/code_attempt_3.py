import anndata as ad
from typing import Dict, Any

config = {}

# Import Harmony integration function with compatibility handling
try:
    from scanpy.external.pp import harmony_integrate
except Exception:
    try:
        from scanpy.external import harmony_integrate
    except Exception as e:
        raise ImportError(
            "Harmony integration function could not be imported. Ensure your Scanpy version supports harmony_integrate."
        ) from e


def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    # Reads adata.X and uses adata.obs['batch']
    # The implementation must return the corrected AnnData object with a batch-integrated data 
    # in the .obsm['X_emb'] field.
    """Batch effect correction using Harmony integration.

    This function:
    - Ensures PCA embeddings exist (computes X_pca if necessary).
    - Runs harmony_integrate on the given batch label stored in adata.obs['batch'].
    - Stores the corrected, batch-integrated embeddings in adata.obsm['X_emb'].
    """

    if 'batch' not in adata.obs:
        raise KeyError("adata.obs must contain a 'batch' column for Harmony integration.")

    harmony_args = config.get('harmony_args', {}) or {}
    n_pcs = int(config.get('n_pcs', 50))
    random_state = config.get('random_state', 0)
    basis = harmony_args.get('basis', 'X_pca')

    # Ensure PCA embeddings exist if needed
    import_scanpy = False
    try:
        import scanpy as sc
        import_scanpy = True
    except Exception:
        import_scanpy = False

    if not import_scanpy:
        raise RuntimeError("Scanpy is required to compute PCA embeddings before Harmony integration.")

    if basis == 'X_pca':
        if 'X_pca' not in adata.obsm:
            sc.pp.scale(adata, max_value=10)
            sc.tl.pca(adata, n_comps=n_pcs, random_state=random_state)
    else:
        if 'X_pca' not in adata.obsm:
            sc.pp.scale(adata, max_value=10)
            sc.tl.pca(adata, n_comps=n_pcs, random_state=random_state)

    harmony_kwargs = dict(harmony_args)
    harmony_kwargs.setdefault('basis', basis)
    harmony_kwargs.setdefault('random_state', random_state)

    # Run Harmony integration with a compatibility-safe call
    try:
        harmony_integrate(adata, key='batch', **harmony_kwargs)
    except TypeError as e:
        # Relax unsupported arguments (e.g., max_iter) if needed
        if 'max_iter' in harmony_kwargs:
            harmony_kwargs.pop('max_iter')
            harmony_integrate(adata, key='batch', **harmony_kwargs)
        else:
            raise

    # Harmony may write to different keys depending on version. Normalize to X_emb
    if 'X_emb' not in adata.obsm:
        # Try common alternative keys produced by harmony_integrate
        alt_keys = ['X_harmony', 'X_pca_harmony', 'X_pca_harmonized']
        found = None
        for k in alt_keys:
            if k in adata.obsm:
                found = adata.obsm[k]
                break
        if found is not None:
            adata.obsm['X_emb'] = found
        else:
            raise RuntimeError("Harmony integration did not produce 'X_emb' in adata.obsm.")

    return adata

# The integration result is stored in adata.obsm['X_emb'] and returned