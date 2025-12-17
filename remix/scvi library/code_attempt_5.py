import anndata as ad
from typing import Dict, Any
import numpy as np

config = {}

def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    # Read adata and perform batch correction using scvi-tools. Resulting embedding is stored in adata.obsm['X_emb']
    adata = adata.copy()

    if 'batch' not in adata.obs.columns:
        raise ValueError("adata.obs must contain a 'batch' column for batch correction.")

    # Configuration with defaults
    n_latent = int(config.get('n_latent', 20))
    max_epochs = int(config.get('max_epochs', 400))
    random_seed = config.get('seed', config.get('random_seed', None))

    # Import scvi-tools
    try:
        import scvi
    except Exception as e:
        raise RuntimeError(f"scvi-tools is required for batch correction but is not installed: {e}")

    # Optional: try to setup AnnData for scvi-tools, if API is available
    for setup_call in [
        lambda: scvi.data.setup_anndata(adata, batch_key='batch'),
        lambda: scvi.data.setup_anndata(adata, batch_key='batch'),  # redundancy to maximize compatibility
        lambda: getattr(scvi, 'SCVI', None) and scvi.SCVI.setup_anndata(adata, batch_key='batch'),
        lambda: getattr(scvi, 'model', None) and getattr(scvi.model, 'SCVI') and scvi.model.SCVI.setup_anndata(adata, batch_key='batch'),
    ]:
        if setup_call is None:
            continue
        try:
            setup_call()
        except Exception:
            pass

    # Instantiate the model using common API variants
    model = None
    for ctor in [
        lambda: scvi.SCVI(adata, n_latent=n_latent),
        lambda: scvi.model.SCVI(adata, n_latent=n_latent),
    ]:
        try:
            model = ctor()
            break
        except Exception:
            continue

    if model is None:
        raise RuntimeError("Unknown scvi-tools API: SCVI constructor not found")

    if random_seed is not None:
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
        emb = model.get_latents()
    except AttributeError:
        try:
            emb = model.get_latents()
        except Exception as e:
            raise RuntimeError(f"Failed to obtain latents from scvi-tools: {e}")

    if emb is None:
        raise RuntimeError("scvi-tools did not return embeddings.")
    emb = np.asarray(emb)
    if emb.ndim != 2:
        raise RuntimeError(f"Embedding must be 2D, got shape {emb.shape}.")
    if emb.shape[0] != adata.n_obs:
        if emb.shape[1] == adata.n_obs:
            emb = emb.T
        else:
            raise RuntimeError("Unexpected embedding shape: {}".format(emb.shape))

    adata.obsm['X_emb'] = emb
    return adata
