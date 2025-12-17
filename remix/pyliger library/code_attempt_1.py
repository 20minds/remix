import anndata as ad
from typing import Dict, Any
import numpy as np
import scipy.sparse as sp
import liger  # pyliger

config = {}


def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """Batch effect correction using pyliger (LIGER) integration.

    This function:
    - splits the data by adata.obs['batch']
    - runs a LIGER-based integration across batches
    - returns a new AnnData with the integrated embedding in .obsm['X_emb']
      aligned to the original cell order.

    Notes:
    - Assumes adata.X is n_obs x n_vars (cells x genes) and adata.obs['batch'] exists.
    - The embedding is computed for the concatenated datasets and then reordered
      back to the original adata cell order before assignment to .obsm['X_emb'].
    """
    if config is None:
        config = {}

    if 'batch' not in adata.obs.columns:
        raise ValueError("adata.obs must contain a 'batch' column for batch correction.")

    # Prepare per-batch data as genes x cells (transpose because adata.X is cells x genes)
    batch_series = adata.obs['batch'].astype(str)
    unique_batches = []
    for b in batch_series.unique():
        unique_batches.append(b)
    # Ensure deterministic order
    unique_batches = list(dict.fromkeys(unique_batches))

    datasets = []          # list of (genes x cells) matrices per batch
    batch_cell_indices = []  # to map back to original adata order

    for b in unique_batches:
        mask = (batch_series.values == b)
        # subset: shape (n_cells_in_batch, n_vars); transpose to (n_vars, n_cells_in_batch)
        X_batch = adata.X[mask, :].T
        if sp.issparse(X_batch):
            X_batch = X_batch.toarray()
        datasets.append(X_batch)
        batch_cell_indices.append(np.where(mask)[0])

    # Run LIGER integration across all batches
    # The API is version-dependent; we attempt a flexible approach.
    # LIGER datasets should be passed as list of (genes x cells) matrices
    # and batch_ids as the corresponding batch labels.
    try:
        # Instantiate Liger object
        L = None
        if hasattr(liger, 'Liger'):
            L_class = getattr(liger, 'Liger')
            # Try common constructor patterns
            try:
                L = L_class(datasets=datasets, batch_ids=unique_batches)
            except TypeError:
                try:
                    L = L_class(datasets, unique_batches)
                except TypeError:
                    L = L_class()
                    L.load_datasets(datasets=datasets, batch_ids=unique_batches)
        if L is None:
            L = liger.Liger(datasets, unique_batches)

        # Run a typical LIGER workflow if available
        if hasattr(L, 'normalize') and callable(L.normalize):
            L.normalize()
        if hasattr(L, 'select_features') and callable(L.select_features):
            n_features = config.get('n_features', 2000)
            L.select_features(n_features=n_features)
        if hasattr(L, 'integrate') and callable(L.integrate):
            n_factors = config.get('n_factors', 20)
            L.integrate(n_factors=n_factors)
        elif hasattr(L, 'run_inmf') and callable(L.run_inmf):
            n_factors = config.get('n_factors', 20)
            L.run_inmf(n_factors=n_factors)
        if hasattr(L, 'quantile_normalize') and callable(L.quantile_normalize):
            L.quantile_normalize()

        # Get embedding for all cells
        if hasattr(L, 'get_embedding') and callable(L.get_embedding):
            X_emb_all = L.get_embedding()
        elif hasattr(L, 'embedding'):
            X_emb_all = np.asarray(L.embedding)
        else:
            raise RuntimeError("pyliger LIGER object does not expose embeddings.")

        X_emb_all = np.asarray(X_emb_all)
        # The embedding is assumed to be (total_cells, n_factors)
        if X_emb_all.shape[0] != adata.n_obs:
            # Try to transpose if the shape is (n_factors, total_cells)
            if X_emb_all.shape[1] == adata.n_obs:
                X_emb_all = X_emb_all.T
            else:
                raise RuntimeError("Embedding size does not match number of cells in adata.")

        # Reorder embedding to match original adata order using the per-batch masks
        n_cells, n_components = X_emb_all.shape
        if n_cells != adata.n_obs:
            raise RuntimeError("Mismatch between embedding cells and adata observations.")

        X_emb_ordered = np.zeros((adata.n_obs, n_components), dtype=X_emb_all.dtype)
        for idx_batch, b in enumerate(unique_batches):
            mask = (batch_series.values == b)
            start = 0 if idx_batch == 0 else int(sum(len(batch_cell_indices[i]) for i in range(idx_batch)))
            end = start + len(batch_cell_indices[idx_batch])
            X_emb_ordered[mask, :] = X_emb_all[start:end, :]

        adata_corrected = adata.copy()
        adata_corrected.obsm['X_emb'] = X_emb_ordered
        return adata_corrected
    except Exception as exc:
        raise RuntimeError(f"Batch effect correction using pyliger failed: {exc}")
