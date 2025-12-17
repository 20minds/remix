import anndata as ad
from typing import Dict, Any

config = {}


def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """Batch effect correction using Scanorama via Scanpy wrapper.

    Reads adata.X and uses adata.obs['batch'] as batch labels.
    Returns the corrected AnnData with embedding stored in adata.obsm['X_emb'].
    """
    # Ensure batch labels exist
    if 'batch' not in adata.obs.columns:
        raise ValueError("adata.obs must contain a 'batch' column with batch labels.")

    try:
        import scanpy as sc
        # Run Scanorama integration using the batch key
        sc.external.pp.scanorama_integrate(adata, batch_key='batch')
        # Normalize to a single canonical embedding key X_emb
        if 'X_emb' in adata.obsm:
            adata_corrected = adata
        elif 'X_scanorama' in adata.obsm:
            adata.obsm['X_emb'] = adata.obsm['X_scanorama']
            adata_corrected = adata
        elif 'X_pca' in adata.obsm:
            # Fallback to PCA embedding if Scanorama did not produce X_emb/X_scanorama
            adata.obsm['X_emb'] = adata.obsm['X_pca']
            adata_corrected = adata
        else:
            raise RuntimeError("Scanorama integration did not yield an embedding in obsm. "
                               "Check the wrapper output keys (e.g., 'X_emb', 'X_scanorama').")
        return adata_corrected
    except Exception as exc:
        raise RuntimeError(
            "Failed to perform Batch effect correction using Scanorama via Scanpy wrapper. "
            "Ensure 'scanpy' is installed and compatible with the dataset."
        ) from exc
