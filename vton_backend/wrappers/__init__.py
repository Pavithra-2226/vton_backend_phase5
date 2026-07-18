"""Wrapper layer: BaseWrapper contract + WrapperRegistry.

Concrete wrappers (InsightFaceWrapper, DWPoseWrapper, InstantIDWrapper,
SCHPWrapper, DensePoseWrapper, BiRefNetWrapper, IDMVTONWrapper, SAM2Wrapper)
are added as sibling modules later, each registering itself with the shared
`WrapperRegistry` instance. No existing file changes when a new wrapper is
added.
"""

from vton_backend.wrappers.base_wrapper import BaseWrapper
from vton_backend.wrappers.registry import WrapperFactory, WrapperRegistry

__all__ = ["BaseWrapper", "WrapperFactory", "WrapperRegistry"]
