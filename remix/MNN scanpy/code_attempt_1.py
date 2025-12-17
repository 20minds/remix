import anndata as ad
from typing import Dict, Any
import numpy as np
import scipy.sparse as sp

config = {}

def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """Performs batch effect correction using Scanpy's MNN correction.

    Reads data from adata.X and adata.obs['batch'], returns a copy of the AnnData with
    the integrated embedding placed in adata.obsm['X_emb'].
    """
    if adata is None or adata.n_obs == 0:
        return adata

    # Ensure we have a consistent order of batches as they appear in the data
    if 'batch' not in adata.obs:
        raise KeyError("adata.obs must contain a 'batch' column for MNN correction.")

    batches_all = adata.obs['batch'].astype(str).tolist()
    unique_batches = []
    for b in batches_all:
        if b not in unique_batches:
            unique_batches.append(b)

    # Prepare data for MNN: a list of arrays for each batch
    datas = []
    for b in unique_batches:
        idx = adata.obs['batch'] == b
        Xb = adata.X[idx]
        if sp.issparse(Xb):
            Xb = Xb.toarray()
        datas.append(np.asarray(Xb))

    # Default MNN parameters; can be overridden via config
    params = {
        'batch_key': 'batch',
        'index_unique': '-',
        'k': 20,
        'sigma': 1.0,
        'cos_norm_in': True,
        'cos_norm_out': True,
        'svd_dim': None,
        'var_adj': True,
        'compute_angle': False,
        'mnn_order': None,
        'svd_mode': 'rsvd',
        'do_concatenate': True,
        'save_raw': False,
        'n_jobs': None
    }

    # Merge user config if provided
    if isinstance(config, dict):
        for key, val in config.items():
            # Allow overriding existing keys; also pass through unknown keys as kwargs to mnn_correct
            params[key] = val

    # Run MNN correction
    import scanpy as sc
    corrected_datas, mnn_list, angle_list = sc.external.pp.mnn_correct(*datas, **params)

    # Build integrated embedding from the corrected data
    X_emb = None
    if isinstance(corrected_datas, list):
        if len(corrected_datas) > 0:
            X_emb = np.concatenate([d for d in corrected_datas], axis=0)
    elif isinstance(corrected_datas, np.ndarray):
        X_emb = corrected_datas
    else:
        try:
            X_emb = np.concatenate(list(corrected_datas), axis=0)
        except Exception:
            X_emb = None

    if X_emb is None:
        raise RuntimeError("MNN correction did not return a valid embedding. Check inputs and parameters.")

    adata_corrected = adata.copy()
    adata_corrected.obsm['X_emb'] = X_emb
    return adata_corrected
