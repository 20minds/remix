import anndata as ad
from typing import Dict, Any

config = {}

def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """
    Batch effect correction using scvi-tools (SCVI model).
    Embedding stored in adata.obsm['X_emb'] with shape (n_obs, n_latent).
    """
    adata = adata.copy()

    if 'batch' not in adata.obs.columns:
        raise ValueError("adata.obs must contain a 'batch' column for batch correction.")

    # Read config with defaults
    n_latent = int(config.get('n_latent', 20))
    max_epochs = int(config.get('max_epochs', 400))
    random_seed = config.get('seed', config.get('random_seed', None))

    # Import scvi-tools and handle API variations
    try:
        import scvi
    except Exception as e:
        raise RuntimeError(f"scvi-tools is required for batch correction but is not installed: {e}")

    # Optional: initialize AnnData for scvi-tools, if API is available
    try:
        if hasattr(scvi, 'data') and hasattr(scvi.data, 'setup_anndata'):
            scvi.data.setup_anndata(adata, batch_key='batch')
        elif hasattr(scvi, 'SCVI') and hasattr(scvi.SCVI, 'setup_anndata'):
            scvi.SCVI.setup_anndata(adata, batch_key='batch')
        elif hasattr(scvi, 'model') and hasattr(scvi.model, 'SCVI') and hasattr(scvi.model.SCVI, 'setup_anndata'):
            scvi.model.SCVI.setup_anndata(adata, batch_key='batch')
    except Exception:
        # Some versions may not expose setup_anndata
        pass

    # Instantiate the model using available API variants
    model = None
    if hasattr(scvi, 'SCVI'):
        try:
            model = scvi.SCVI(adata, n_latent=n_latent)
        except Exception:
            model = None
    if model is None and hasattr(scvi, 'model') and hasattr(scvi.model, 'SCVI'):
        try:
            model = scvi.model.SCVI(adata, n_latent=n_latent)
        except Exception:
            model = None
    if model is None:
        raise RuntimeError("Unknown scvi-tools API: SCVI constructor not found")

    if random_seed is not None:
        import numpy as np
        try:
            np.random.seed(int(random_seed))
        except Exception:
            pass

    # Train the model
    try:
        model.train(max_epochs=max_epochs)
    except TypeError:
        model.train(n_epochs=max_epochs)

    # Obtain latent embeddings
    emb = None
    try:
        emb = model.get_latents(adata)
    except TypeError:
        try:
            emb = model.get_latents()
        except Exception as e:
            raise RuntimeError(f"Failed to obtain latents from scvi-tools: {e}")

    if emb is None:
        raise RuntimeError("scvi-tools did not return embeddings.")
    emb = __import__('numpy').numpy.asarray(emb)
    if emb.ndim != 2:
        raise RuntimeError(f"Embedding must be 2D, got shape {emb.shape}.")
    if emb.shape[0] != adata.n_obs:
        # Transpose if needed
        if emb.shape[1] == adata.n_obs:
            emb = emb.T
        else:
            raise RuntimeError("Unexpected embedding shape: {}".format(emb.shape))

    adata.obsm['X_emb'] = emb
    return adata
