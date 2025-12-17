import anndata as ad
from typing import Dict, Any
import numpy as np
import scipy.sparse as sp

try:
    import liger  # pyliger
    HAVE_LIGER = True
except Exception:
    liger = None
    HAVE_LIGER = False

config = {}


def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """Batch effect correction using pyliger (LIGER) integration.

    This function:
    - requires adata.obs['batch'] to exist
    - constructs per-batch datasets as genes x cells
    - runs a LIGER-based integration across batches
    - returns a new AnnData with the integrated embedding in .obsm['X_emb']
      aligned to the original cell order.

    Notes:
    - Assumes adata.X is n_obs x n_vars (cells x genes) and adata.obs['batch'] exists.
    - The embedding is computed for the concatenated datasets and then reordered
      back to the original adata cell order before assignment to .obsm['X_emb'].
    """
    if not HAVE_LIGER or liger is None:
        raise ImportError("pyliger (liger) is not installed. Please install the 'liger' package to use batch_effect_correction.")

    if config is None:
        config = {}

    if 'batch' not in adata.obs.columns:
        raise ValueError("adata.obs must contain a 'batch' column for batch correction.")

    batch_series = adata.obs['batch'].astype(str)

    # Deterministic order of batches
    unique_batches = []
    for b in batch_series.unique():
        unique_batches.append(b)
    unique_batches = list(dict.fromkeys(unique_batches))

    datasets = []          # list of (genes x cells) matrices per batch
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
        # Common constructor with datasets and batch_ids
        L = liger.Liger(datasets=datasets, batch_ids=unique_batches)
    except TypeError:
        try:
            L = liger.Liger(datasets, unique_batches)
        except TypeError:
            L = liger.Liger()
            L.load_datasets(datasets=datasets, batch_ids=unique_batches)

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
    # Embedding should be (total_cells, n_components) or (n_components, total_cells)
    if X_emb_all.shape[0] != adata.n_obs:
        # Try transposing if needed
        if X_emb_all.shape[1] == adata.n_obs:
            X_emb_all = X_emb_all.T
        else:
            raise RuntimeError("Embedding size does not match number of cells in adata.")

    total_cells, n_components = X_emb_all.shape
    if total_cells != adata.n_obs:
        raise RuntimeError("Mismatch between embedding cells and adata observations.")

    # Map embedding back to original order
    X_emb_ordered = np.zeros((adata.n_obs, n_components), dtype=X_emb_all.dtype)
    pointer = 0
    for idx_batch, indices in enumerate(batch_cell_indices):
        n = len(indices)
        X_emb_ordered[indices, :] = X_emb_all[pointer:pointer+n, :]
        pointer += n

    adata_corrected = adata.copy()
    adata_corrected.obsm['X_emb'] = X_emb_ordered
    return adata_corrected
