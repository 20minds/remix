import anndata as ad
from typing import Dict, Any

config = {}


def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    # Ensure batch column exists
    if 'batch' not in adata.obs.columns:
        raise ValueError("adata.obs must contain a 'batch' column with batch labels.")

    try:
        import scanpy as sc

        # Work on a sorted copy to ensure non-contiguous batches are handled by Scanorama
        adata_sorted = adata.copy()
        batch_order = adata_sorted.obs['batch'].sort_values().index
        adata_sorted = adata_sorted[batch_order].copy()

        # Run Scanorama integration; it will populate obsm with an embedding
        sc.external.pp.scanorama_integrate(adata_sorted, key='batch')

        # Extract embedding from obsm, normalizing to X_emb key
        if 'X_emb' in adata_sorted.obsm:
            emb_sorted = adata_sorted.obsm['X_emb']
        elif 'X_scanorama' in adata_sorted.obsm:
            emb_sorted = adata_sorted.obsm['X_scanorama']
            adata_sorted.obsm['X_emb'] = emb_sorted
        elif 'X_pca' in adata_sorted.obsm:
            emb_sorted = adata_sorted.obsm['X_pca']
            adata_sorted.obsm['X_emb'] = emb_sorted
        else:
            raise RuntimeError("Scanorama integration did not yield an embedding in obsm. "
                               "Check the wrapper output keys (e.g., 'X_emb', 'X_scanorama').")

        # Map embeddings back to the original observation order
        orig_order = list(adata.obs_names)
        sorted_order = list(adata_sorted.obs_names)
        idx_in_sorted = {label: i for i, label in enumerate(sorted_order)}
        emb_original_order = emb_sorted[[idx_in_sorted[label] for label in orig_order], :]

        # Prepare corrected AnnData with embeddings in original order
        adata_corrected = adata.copy()
        adata_corrected.obsm['X_emb'] = emb_original_order
        return adata_corrected
    except Exception as exc:
        raise RuntimeError(
            "Failed to perform Batch effect correction using Scanorama via Scanpy wrapper. "
            "Ensure 'scanpy' is installed and compatible with the dataset."
        ) from exc
