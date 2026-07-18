"""IDM-VTON model package: diffusion-based virtual try-on image synthesis.

Structured as a package (rather than a single `idm_vton_model.py` module,
as most Phase 2/3 models are) because the integration is composed of
several distinct, independently-documented sub-components (TryOn UNet,
Garment Encoder / IP-Adapter, configurable Scheduler) as specified for
Phase 4. `model.py` holds the concrete `BaseModel` implementation; this
`__init__.py` re-exports the public surface so callers use the same import
shape as every other model integration:

    from vton_backend.models.idm_vton import IDMVTONModel
"""

from __future__ import annotations

from vton_backend.models.idm_vton.model import (
    IDMVTONHandle,
    IDMVTONModel,
    IDMVTONRawInput,
    RawIDMVTONOutput,
)

__all__ = [
    "IDMVTONHandle",
    "IDMVTONModel",
    "IDMVTONRawInput",
    "RawIDMVTONOutput",
]
