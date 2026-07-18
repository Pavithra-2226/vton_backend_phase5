"""
vton_backend/models/loader_registrations.py

Registers every loader-backed model (see `loader_backed_model.py`) into
your existing `ModelRegistry`, under the same model-name keys already
used in `config/settings.py`'s `models:` section: "birefnet", "densepose",
"dwpose", "schp", "sam2", "insightface", "instantid", "idm_vton".

Call `register_loader_backed_models(registry)` once during application
bootstrap -- wherever your existing `register_all_models()` (or
equivalent composition-root code) already registers other models.
`ModelManager`, `ModelRegistry`, and `PipelineOrchestrator` require NO
changes: from their point of view these are ordinary registered models,
constructed and cached exactly like every other one.
"""

from __future__ import annotations

from vton_backend.core.logger import get_logger
from vton_backend.models.registry import ModelRegistry
from vton_backend.models.loader_backed_model import (
    BiRefNetModel,
    DensePoseModel,
    DWPoseModel,
    SCHPModel,
    SAM2Model,
    InsightFaceModel,
    InstantIDModel,
    IDMVTONModel,
)

logger = get_logger(__name__)

# model_name (as used in `config/settings.py`'s `models:` section, and in
# every `model_manager.get(...)` call) -> loader-backed BaseModel class.
LOADER_BACKED_MODELS: dict = {
    "birefnet": BiRefNetModel,
    "densepose": DensePoseModel,
    "dwpose": DWPoseModel,
    "schp_human_parsing": SCHPModel,
    "sam2": SAM2Model,
    "insightface": InsightFaceModel,
    "instantid": InstantIDModel,
    "idm_vton": IDMVTONModel,
}


def register_loader_backed_models(
    registry: ModelRegistry, *, overwrite: bool = False
) -> None:
    """Register all loader-backed models into `registry`.

    `overwrite=True` lets this intentionally replace a previously
    registered factory for the same name -- useful if you migrate a model
    from a hand-written `BaseModel` implementation to its `core.loaders`
    equivalent one at a time, rather than all at once.
    """
    for name, model_cls in LOADER_BACKED_MODELS.items():
        registry.register(name, model_cls, overwrite=overwrite)
        logger.debug(
            "Registered loader-backed model: '{}' -> {}", name, model_cls.__name__
        )
