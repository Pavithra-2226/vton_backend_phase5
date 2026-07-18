"""
vton_backend/models/loader_backed_model.py

Bridges the existing `BaseModel` lifecycle contract (the one `ModelManager`,
`ModelRegistry`, and `PipelineOrchestrator` already depend on) to the
`core.loaders.BaseLoader` implementations (BiRefNetLoader, SCHPLoader,
DWPoseLoader, InsightFaceLoader, SAM2Loader, InstantIDLoader, IDMVTONLoader,
DensePoseLoader).

Why an adapter instead of rewriting the loaders as BaseModel subclasses:
    - The loaders already implement lazy loading, thread safety, singleton
      behaviour, and runtime-specific loading (ONNX Runtime sessions for
      DWPose/SCHP/InsightFace; PyTorch/HF for BiRefNet/SAM2/InstantID/
      IDM-VTON; Detectron2 for DensePose). Re-deriving that inside
      `_load_impl`/`_predict_impl` would duplicate already-working logic.
    - `BaseModel` is the only interface `ModelManager` / `ModelRegistry` /
      `PipelineOrchestrator` know about. This class IS a `BaseModel` from
      their side, and a `BaseLoader` consumer from the loader's side.
      Nothing upstream changes.

Registration (see `loader_registrations.py`) plugs the concrete classes at
the bottom of this file into `ModelRegistry` under the same model-name
keys your `config/settings.py` `models:` section already uses, so
`model_manager.get("birefnet")` keeps working completely unchanged.
"""

from __future__ import annotations

from typing import Any

from vton_backend.models.base_model import BaseModel, ModelMetadata
from vton_backend.utils.checkpoint_manager import CheckpointInfo
from vton_backend.utils.dependency_checker import DependencySpec
from vton_backend.utils.device_manager import ResolvedDevice
from vton_backend.core.logger import get_logger

from vton_backend.core.loaders.base_loader import BaseLoader as CoreBaseLoader
from vton_backend.core.loaders.base_loader import ModelLoadError as CoreModelLoadError

logger = get_logger(__name__)


class LoaderBackedModel(BaseModel[Any, Any]):
    """
    Generic `BaseModel` adapter around a `core.loaders.BaseLoader` singleton.

    Concrete subclasses set the `loader_class` attribute to the
    `core.loaders` class they wrap (see the bottom of this file) and need
    nothing else -- lifecycle wiring, metadata, and dependency reporting
    are all handled here.

    IMPORTANT -- double checkpoint/device resolution is intentional:
    `BaseModel.load()` still calls `checkpoint_manager.resolve()` and
    `device_manager.resolve()` before `_load_impl()` runs (that's baked
    into `base_model.py`, which this adapter does not touch). This
    adapter deliberately ignores the `checkpoint_info`/`device` values it
    receives: the wrapped loader resolves its own checkpoint paths from
    `config/settings.py::CHECKPOINT_PATHS` and its own device via
    `core.loaders.device_manager.DeviceManager`, which is the already-
    validated path. See the integration notes below about
    `ModelConfig.checkpoint_filename` for the one thing this requires
    from your YAML config.
    """

    loader_class: type[CoreBaseLoader]

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name=self._config.name,
            version="1.0.0",
            task="loader-backed",
            description=f"Loader-backed model wrapping {self.loader_class.__name__}",
            tags=("core.loaders", self.loader_class.__name__),
        )

    @property
    def required_dependencies(self) -> list[DependencySpec]:
        # The wrapped loader performs its own lazy imports (torch,
        # onnxruntime, transformers, detectron2, sam2, ...) inside its
        # `_load_model()` and raises a clear `ModelLoadError` if a
        # dependency or checkpoint is missing. Nothing additional for
        # `DependencyChecker` to pre-verify.
        return []

    def _load_impl(self, checkpoint_info: CheckpointInfo, device: ResolvedDevice) -> Any:
        loader = self.loader_class()  # singleton: same instance on every call
        try:
            loader.load()
        except CoreModelLoadError as exc:
            # Re-raised as a plain RuntimeError so BaseModel.load()'s own
            # try/except (which sets ModelState.FAILED and logs) handles
            # it exactly like any other model's load failure, without
            # double-wrapping the loader's already-clear error message.
            raise RuntimeError(str(exc)) from exc
        return loader

    def _predict_impl(self, model_handle: CoreBaseLoader, inputs: Any) -> Any:
        """
        `inputs` may be:
            - a dict       -> forwarded as model_handle.predict(**inputs)
            - a tuple/list -> forwarded as model_handle.predict(*inputs)
            - anything else -> forwarded as model_handle.predict(inputs)

        This keeps `model_manager.get(name).predict(inputs)` uniform
        across every model while each loader keeps its own natural
        keyword signature (e.g. `BiRefNetLoader.predict(image,
        input_size=...)`, `SAM2Loader.predict(image, point_coords=...)`).
        """
        if isinstance(inputs, dict):
            return model_handle.predict(**inputs)
        if isinstance(inputs, (tuple, list)):
            return model_handle.predict(*inputs)
        return model_handle.predict(inputs)

    def _unload_impl(self, model_handle: CoreBaseLoader) -> None:
        model_handle.unload()


# ---------------------------------------------------------------------------
# One concrete class per loader. These are what get registered in
# ModelRegistry, e.g. registry.register("birefnet", BiRefNetModel).
# ---------------------------------------------------------------------------

from vton_backend.core.loaders.birefnet_loader import BiRefNetLoader
from vton_backend.core.loaders.densepose_loader import DensePoseLoader
from vton_backend.core.loaders.dwpose_loader import DWPoseLoader
from vton_backend.core.loaders.schp_loader import SCHPLoader
from vton_backend.core.loaders.sam2_loader import SAM2Loader
from vton_backend.core.loaders.insightface_loader import InsightFaceLoader
from vton_backend.core.loaders.instantid_loader import InstantIDLoader
from vton_backend.core.loaders.idmvton_loader import IDMVTONLoader


class BiRefNetModel(LoaderBackedModel):
    loader_class = BiRefNetLoader


class DensePoseModel(LoaderBackedModel):
    loader_class = DensePoseLoader


class DWPoseModel(LoaderBackedModel):
    loader_class = DWPoseLoader


class SCHPModel(LoaderBackedModel):
    loader_class = SCHPLoader


class SAM2Model(LoaderBackedModel):
    loader_class = SAM2Loader


class InsightFaceModel(LoaderBackedModel):
    loader_class = InsightFaceLoader


class InstantIDModel(LoaderBackedModel):
    loader_class = InstantIDLoader


class IDMVTONModel(LoaderBackedModel):
    loader_class = IDMVTONLoader