import anndata as ad
from typing import Dict, Any
import scanpy as sc

config = {}

def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """
    Perform batch effect correction using Scanpy's ComBat implementation and store the
    batch-integrated data in adata.obsm['X_emb'].
    Reads adata.X and uses adata.obs['batch'] as the batch indicator.
    """
    if 'batch' not in adata.obs.columns:
        raise KeyError("adata.obs must contain a 'batch' column for batch correction.")

    # Work on a copy to avoid mutating the original object
    adata_corr = adata.copy()

    # Apply ComBat to correct for batch effects. Do not pass batch_key to maintain compatibility
    # with environments where combat does not accept batch_key
    sc.pp.combat(adata_corr)

    # Save the corrected embedding in obsm for downstream usage
    adata_corr.obsm['X_emb'] = adata_corr.X.copy()

    return adata_corr
