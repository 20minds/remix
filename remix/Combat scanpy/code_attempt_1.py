import anndata as ad
from typing import Dict, Any

import scanpy as sc

config = {}

def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    # Ensure the batch column exists in observations
    if 'batch' not in adata.obs.columns:
        raise ValueError("adata.obs must contain a 'batch' column for batch correction.")

    # Perform ComBat batch correction using the 'batch' column
    sc.pp.combat(adata, key='batch', inplace=True)

    # Store the corrected data in an embedding for downstream analyses
    adata.obsm['X_emb'] = adata.X.copy()

    return adata
