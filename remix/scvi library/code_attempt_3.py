import anndata as ad
from typing import Dict, Any

config = {}

def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    """
    Batch effect correction using scvi-tools (SCVI model).
    - Reads adata.X and uses adata.obs['batch'] for batch information.
    - Returns a copy of the AnnData with a batch-integrated embedding stored in
      adata.obsm['X_emb'] of shape (n_obs, n_latent).

    Parameters:
      adata: AnnData with .X (gene expression) and .obs['batch'] indicating batch
      config: dictionary with optional keys:
        - 'n_latent': int, number of latent dimensions to use (default 20)
        - 'max_epochs': int, training epochs (default 400)
        - 'seed' or 'random_seed': int, optional random seed (not strictly required)
    """
    # Work on a copy to avoid mutating the input inadvertently
    adata = adata.copy()

    if 'batch' not in adata.obs.columns:
        raise ValueError("adata.obs must contain a 'batch' column for batch correction.")

    # Read config with defaults
    n_latent = int(config.get('n_latent', 20))
    max_epochs = int(config.get('max_epochs', 400))
    random_seed = config.get('seed', config.get('random_seed', None))

    # Initialize scvi-tools and run SCVI
    try:
        import scvi
        emb = None

        # Setup anndata for scvi-tools, robust to API differences
        if hasattr(scvi, 'data') and hasattr(scvi.data, 'setup_anndata'):
            scvi.data.setup_anndata(adata, batch_key='batch')
        elif hasattr(scvi, 'SCVI') and hasattr(scvi.SCVI, 'setup_anndata'):
            scvi.SCVI.setup_anndata(adata, batch_key='batch')
        elif hasattr(scvi, 'model') and hasattr(scvi.model, 'SCVI') and hasattr(scvi.model.SCVI, 'setup_anndata'):
            scvi.model.SCVI.setup_anndata(adata, batch_key='batch')
        # Instantiate model using multiple possible APIs
        if hasattr(scvi, 'SCVI'):
            model = scvi.SCVI(adata, n_latent=n_latent)
        elif hasattr(scvi, 'model') and hasattr(scvi.model, 'SCVI'):
            model = scvi.model.SCVI(adata, n_latent=n_latent)
        else:
            raise RuntimeError("Unknown scvi-tools API: SCVI constructor not found")

        if random_seed is not None:
            import numpy as np
            np.random.seed(int(random_seed))

        try:
            model.train(max_epochs=max_epochs)
        except TypeError:
            # Some versions expect a differently named argument
            model.train(n_epochs=max_epochs)

        # Get latent embeddings (n_obs x n_latent)
        try:
            emb = model.get_latents(adata)
        except TypeError:
            emb = model.get_latents()
        
    except Exception as e:
        raise RuntimeError(f"Batch correction with scvi-tools failed: {e}") from e

    # Ensure embedding orientation is (n_obs, n_latent)
    if emb is None:
        raise RuntimeError("scvi-tools did not return embeddings.")
    if emb.ndim != 2 or emb.shape[0] != adata.n_obs:
        # Try transposing if necessary
        if emb.ndim == 2 and emb.shape[1] == adata.n_obs:
            emb = emb.T
        else:
            raise RuntimeError("Unexpected shape of embeddings from scvi-tools: {}".format(getattr(emb, 'shape', 'unknown')))

    # Store the integrated embedding in .obsm['X_emb'] as required
    adata.obsm['X_emb'] = emb

    return adata
