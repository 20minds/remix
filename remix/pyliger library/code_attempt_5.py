import anndata as ad
import numpy as np
import scipy.sparse as sp
from typing import Dict, Any

# If you want to customize behavior via config, you can pass values here
config: Dict[str, Any] = {}


def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """Batch effect correction using LIGER (pyliger).

    Reads adata.X (cells x genes) and adata.obs['batch'].
    Returns a new AnnData with integrated embedding in adata.obsm['X_emb'].
    """
    if adata is None:
        raise ValueError("adata must be a valid AnnData object.")

    # Ensure batch column exists
    if 'batch' not in adata.obs.columns:
        raise ValueError("adata.obs must contain a 'batch' column for batch correction.")

    # Import pyliger (liger) inside the function to provide a clear error if not installed
    try:
        import liger  # pyliger
    except Exception as e:
        raise ImportError("pyliger (liger) is not installed. Please install the 'liger' package to use batch_effect_correction.") from e

    batch_series = adata.obs['batch'].astype(str)
    # Preserve deterministic order of batches as encountered
    unique_batches = []
    for b in batch_series.values:
        if b not in unique_batches:
            unique_batches.append(b)

    datasets = []  # list of (genes x cells) matrices per batch
    batch_cell_indices = []  # to map back to original adata order

    for b in unique_batches:
        mask = (batch_series.values == b)
        # Subset (n_cells_in_batch x n_vars); transpose to (n_vars x n_cells_in_batch)
        X_batch = adata.X[mask, :].T
        if sp.issparse(X_batch):
            X_batch = X_batch.toarray()
        datasets.append(X_batch)
        batch_cell_indices.append(np.where(mask)[0])

    # Run LIGER integration across all batches
    L = None
    try:
        # Preferred constructor with datasets and batch_ids
        L = liger.Liger(datasets=datasets, batch_ids=unique_batches)
    except TypeError:
        try:
            L = liger.Liger(datasets, unique_batches)
        except TypeError:
            L = liger.Liger()
            L.load_datasets(datasets=datasets, batch_ids=unique_batches)

    # Run a typical LIGER workflow if available
    if callable(getattr(L, 'normalize', None)):
        L.normalize()
    if callable(getattr(L, 'select_features', None)):
        n_features = config.get('n_features', 2000)
        L.select_features(n_features=n_features)
    if callable(getattr(L, 'integrate', None)):
        n_factors = config.get('n_factors', 20)
        L.integrate(n_factors=n_factors)
    elif callable(getattr(L, 'run_inmf', None)):
        n_factors = config.get('n_factors', 20)
        L.run_inmf(n_factors=n_factors)
    if callable(getattr(L, 'quantile_normalize', None)):
        L.quantile_normalize()

    # Get embedding for all cells
    get_embedding_method = getattr(L, 'get_embedding', None)
    if callable(get_embedding_method):
        X_emb_all = get_embedding_method()
    elif hasattr(L, 'embedding'):
        X_emb_all = np.asarray(L.embedding)
    else:
        raise RuntimeError("pyliger LIGER object does not expose embeddings.")

    X_emb_all = np.asarray(X_emb_all)
    # Embedding should be 2D
    if X_emb_all.ndim != 2:
        raise RuntimeError("Embedding must be a 2D array.")

    # Align embedding to adata observations
    total_cells = X_emb_all.shape[0]
    if total_cells != adata.n_obs:
        # Try transpose if needed
        if X_emb_all.shape[1] == adata.n_obs:
            X_emb_all = X_emb_all.T
            total_cells = X_emb_all.shape[0]
        else:
            raise RuntimeError(
                f"Embedding size ({total_cells} cells) does not match number of observations ({adata.n_obs})."
            )

    n_components = X_emb_all.shape[1]

    # Map embedding back to original order
    X_emb_ordered = np.zeros((adata.n_obs, n_components), dtype=X_emb_all.dtype)
    pointer = 0
    for indices in batch_cell_indices:
        n = len(indices)
        X_emb_ordered[indices, :] = X_emb_all[pointer:pointer+n, :]
        pointer += n

    adata_corrected = adata.copy()
    adata_corrected.obsm['X_emb'] = X_emb_ordered
    return adata_corrected
