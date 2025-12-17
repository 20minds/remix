import anndata as ad
from typing import Dict, Any

config = {}

def batch_effect_correction(adata: ad.AnnData, config: Dict[str, Any] = config) -> ad.AnnData:
    # Perform batch effect correction using scadver's adversarial_batch_correction
    try:
        from scadver import adversarial_batch_correction
    except Exception as e:
        raise ImportError("scadver package is required for adversarial batch correction") from e

    bio_label = 'Metadata_JCP2022'
    batch_label = 'batch'

    adata_corrected, model, metrics = adversarial_batch_correction(
        adata=adata,
        bio_label=bio_label,
        batch_label=batch_label,
    )

    # Expose the corrected embedding via obsm['X_emb']
    if 'X_ScAdver' in adata_corrected.obsm:
        adata_corrected.obsm['X_emb'] = adata_corrected.obsm['X_ScAdver']
    else:
        emb = adata_corrected.obsm.get('X_ScAdver') or adata_corrected.obsm.get('X_emb')
        if emb is not None:
            adata_corrected.obsm['X_emb'] = emb
        else:
            raise RuntimeError("Batch correction did not produce an embedding in obsm. Expected 'X_ScAdver'.")

    return adata_corrected
