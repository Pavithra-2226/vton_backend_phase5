"""SAM2 model package: promptable high-quality image segmentation.

Structured as a package (matching `models/idm_vton/`, and per the Phase 5
spec's `models/sam2/` layout) even though it currently holds a single
`model.py` module, so future SAM2-related helpers (e.g. automatic-mask
generation for other use-cases) have an obvious home without changing this
public import shape:

    from vton_backend.models.sam2 import SAM2Model
"""

from __future__ import annotations

from vton_backend.models.sam2.model import (
    RawSAM2Output,
    SAM2Handle,
    SAM2Model,
    SAM2RawInput,
)

__all__ = [
    "RawSAM2Output",
    "SAM2Handle",
    "SAM2Model",
    "SAM2RawInput",
]
