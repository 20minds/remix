import anndata as ad
from typing import Dict, Any
import numpy as np
import scipy.sparse as sp

config = {}

def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """Performs batch effect correction using MNN (Scanpy's implementation).

    Reads data from adata.X and adata.obs['batch'], returns a copy of the AnnData with
    the integrated embedding placed in adata.obsm['X_emb'].

    Parameters:
    - adata: AnnData object with expression data in X and a 'batch' column in obs.
    - config: Optional dict of MNN parameters to override defaults.
    """
    if adata is None or adata.n_obs == 0:
        return adata

    # Ensure batch information is present
    if 'batch' not in adata.obs:
        raise KeyError("adata.obs must contain a 'batch' column for MNN correction.")

    # Preserve the order of first appearance of batches
    batches_all = adata.obs['batch'].astype(str).tolist()
    unique_batches = []
    for b in batches_all:
        if b not in unique_batches:
            unique_batches.append(b)

    # Prepare data for MNN: one matrix per batch, oriented as (n_features, n_cells)
    datas = []
    for b in unique_batches:
        idx = adata.obs['batch'].astype(str) == b
        Xb = adata.X[idx]
        if sp.issparse(Xb):
            Xb = Xb.toarray()
        Xb = np.asarray(Xb)
        if Xb.ndim == 1:
            Xb = Xb.reshape(-1, 1)
        # If Xb has shape (n_cells, n_vars) convert to (n_vars, n_cells)
        if Xb.shape[0] != adata.n_vars and Xb.shape[1] == adata.n_vars:
            Xb = Xb.T
        elif Xb.shape[0] != adata.n_vars:
            # Fallback: attempt transpose
            Xb = Xb.T
        datas.append(Xb)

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

    # Merge user config overrides
    if isinstance(config, dict):
        for key, val in config.items():
            params[key] = val

    # Run MNN correction
    try:
        import scanpy as sc
        corrected_datas, mnn_list, angle_list = sc.external.pp.mnn_correct(
            *datas,
            var_index=None,
            var_subset=None,
            batch_key=params['batch_key'],
            index_unique=params['index_unique'],
            batch_categories=None,
            k=params['k'],
            sigma=params['sigma'],
            cos_norm_in=params['cos_norm_in'],
            cos_norm_out=params['cos_norm_out'],
            svd_dim=params['svd_dim'],
            var_adj=params['var_adj'],
            compute_angle=params['compute_angle'],
            mnn_order=params['mnn_order'],
            svd_mode=params['svd_mode'],
            do_concatenate=params['do_concatenate'],
            save_raw=params['save_raw'],
            n_jobs=params['n_jobs'],
        )
    except Exception as e:
        raise ImportError("Please install the package mnnpy to enable Scanpy's MNN correction: pip install mnnpy") from e

    # Build integrated embedding from corrected data
    X_all = None
    if isinstance(corrected_datas, list):
        if len(corrected_datas) > 0:
            X_all = np.concatenate(corrected_datas, axis=1)  # (n_vars, n_obs)
    elif isinstance(corrected_datas, np.ndarray):
        X_all = corrected_datas
    else:
        try:
            X_all = np.concatenate(list(corrected_datas), axis=1)
        except Exception:
            X_all = None

    if X_all is None:
        raise RuntimeError("MNN correction did not return a valid embedding. Check inputs and parameters.")

    # Orient to (n_obs, n_vars) for obsm X_emb
    if X_all.shape[0] == adata.n_obs and X_all.shape[1] != adata.n_obs:
        X = X_all
    elif X_all.shape[1] == adata.n_obs:
        X = X_all.T
    elif X_all.shape[0] == adata.n_vars:
        X = X_all.T
    elif X_all.shape[1] == adata.n_vars:
        X = X_all
    else:
        # Fallback: try transpose
        X = X_all.T

    adata_corrected = adata.copy()
    adata_corrected.obsm['X_emb'] = X
    return adata_corrected
