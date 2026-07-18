"""Model layer: BaseModel contract + ModelRegistry.

Concrete model implementations (InsightFace, DWPose, InstantID, SCHP,
DensePose, BiRefNet, IDM-VTON, SAM2) are added as sibling modules in this
package later, each registering itself with the shared `ModelRegistry`
instance created at application bootstrap. No existing file in this
package needs to change when a new model is added.
"""

from vton_backend.models.base_model import BaseModel, ModelMetadata, ModelState
from vton_backend.models.registry import ModelFactory, ModelRegistry

__all__ = [
    "BaseModel",
    "ModelMetadata",
    "ModelState",
    "ModelFactory",
    "ModelRegistry",
]
