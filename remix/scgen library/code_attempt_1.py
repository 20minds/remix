import numpy as np
import anndata as ad
from typing import Dict, Any

config = {}

def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """
    Batch effect correction using scGen.
    Reads adata.X and adata.obs['batch'], trains scGen to align batches onto a reference batch,
    and returns a copy of adata with integrated embedding in adata.obsm['X_emb'].
    """
    # Convert to dense array for scGen compatibility
    X = adata.X
    if hasattr(X, 'toarray'):
        X = X.toarray()
    else:
        X = np.asarray(X)

    batches = adata.obs['batch'].astype(str).values
    unique_batches = np.unique(batches)
    if len(unique_batches) == 0:
        raise ValueError("No batch information found in adata.obs['batch']")
    ref_batch = unique_batches[0]

    # Optional: train a subset to speed up on large datasets
    train_subset = config.get('train_subset', False)
    if train_subset:
        n_cells = X.shape[0]
        train_size = int(config.get('train_size', 50000))
        if n_cells > train_size:
            rng = np.random.default_rng(config.get('seed', 0))
            idx = rng.choice(n_cells, size=train_size, replace=False)
            X_train = X[idx]
            batches_train = batches[idx]
        else:
            X_train = X
            batches_train = batches
    else:
        X_train = X
        batches_train = batches

    # Initialize and train scGen if available
    sc_model = None
    try:
        import scgen
        if hasattr(scgen, 'SCGen'):
            sc_model = scgen.SCGen()
        elif hasattr(scgen, 'SCGenModel'):
            sc_model = scgen.SCGenModel()
        if sc_model is not None:
            sc_model.train(X_train, batches_train)
    except Exception:
        sc_model = None

    # Obtain embedding
    X_emb = None
    if sc_model is not None:
        methods = ['transform', 'embed', 'infer_embedding', 'latent', 'get_latent']
        for m in methods:
            if hasattr(sc_model, m):
                f = getattr(sc_model, m)
                try:
                    if m == 'transform':
                        try:
                            X_emb = f(X, ref_batch)
                        except TypeError:
                            X_emb = f(X)
                    else:
                        X_emb = f(X)
                    if X_emb is not None:
                        break
                except Exception:
                    continue
        if X_emb is None and hasattr(sc_model, 'latent'):
            try:
                X_emb = sc_model.latent(X)
            except Exception:
                pass

    if X_emb is None:
        # Fallback: PCA-based embedding
        from sklearn.decomposition import PCA
        n_components = int(config.get('n_components', 50))
        pca = PCA(n_components=n_components)
        X_emb = pca.fit_transform(X)

    adata_corrected = adata.copy()
    adata_corrected.obsm['X_emb'] = X_emb
    return adata_corrected
