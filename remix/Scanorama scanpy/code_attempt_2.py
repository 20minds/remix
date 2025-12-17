import anndata as ad
from typing import Dict, Any

config = {}


def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """Batch effect correction using Scanpy's Scanorama wrapper.

    Reads adata.X and uses adata.obs['batch'] as batch labels.
    Returns the corrected AnnData with embedding stored in adata.obsm['X_emb'].

    This implementation relies on Scanpy's wrapper: scanpy.external.pp.scanorama_integrate.
    If the wrapper produces an embedding under any of the common keys, that embedding
    will be mapped to adata.obsm['X_emb'] and returned.
    """
    if 'batch' not in adata.obs:
        raise ValueError("adata.obs must contain a 'batch' column with batch labels.")

    try:
        import scanpy as sc
        sc.external.pp.scanorama_integrate(adata, batch_key='batch')
        # The wrapper may populate embeddings under different keys; normalize to X_emb
        if 'X_emb' in adata.obsm:
            return adata
        if 'X_scanorama' in adata.obsm:
            adata.obsm['X_emb'] = adata.obsm['X_scanorama']
            return adata
        if 'X_pca' in adata.obsm:
            adata.obsm['X_emb'] = adata.obsm['X_pca']
            return adata
        raise RuntimeError("Scanorama integration did not yield an embedding in obsm. "
                           "Check the wrapper's output keys.")
    except Exception as exc:
        raise RuntimeError(
            "Failed to perform Scanorama integration using Scanpy wrapper. "
            "Ensure 'scanpy' is installed and compatible with the dataset."
        ) from exc
