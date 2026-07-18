"""
core/loaders

Every AI model in the HAIRA Virtual Try-On pipeline has its own loader
class here, each following the same contract defined in BaseLoader:

    __init__() -> registers the loader (no I/O, no model loading)
    load()     -> lazily loads the model onto the detected device
    unload()   -> releases the model and frees device memory
    predict()  -> runs inference (raises if not loaded yet)
    is_loaded()-> reports current load state

Loaders are Singletons: instantiating a given loader class more than
once always returns the same underlying object, so repeated calls to
ModelManager.get_xxx() never trigger duplicate loads.
"""

from .base_loader import BaseLoader, ModelLoadError, ModelNotLoadedError
from .device_manager import DeviceManager
from .birefnet_loader import BiRefNetLoader
from .densepose_loader import DensePoseLoader
from .dwpose_loader import DWPoseLoader
from .schp_loader import SCHPLoader
from .sam2_loader import SAM2Loader
from .insightface_loader import InsightFaceLoader
from .instantid_loader import InstantIDLoader
from .idmvton_loader import IDMVTONLoader

__all__ = [
    "BaseLoader",
    "ModelLoadError",
    "ModelNotLoadedError",
    "DeviceManager",
    "BiRefNetLoader",
    "DensePoseLoader",
    "DWPoseLoader",
    "SCHPLoader",
    "SAM2Loader",
    "InsightFaceLoader",
    "InstantIDLoader",
    "IDMVTONLoader",
]
