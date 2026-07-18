"""SAM2 model integration: prompt-based (point/box) high-quality image
segmentation, used as the final pipeline stage to derive precise face/hair/
background masks for `identity_refinement_service.IdentityRefinementService`.

Architecture notes
-------------------
SAM2 ("Segment Anything Model 2", Meta AI) is a promptable segmentation
foundation model. This integration wraps the official `sam2` package's
`build_sam2()` + `SAM2ImagePredictor` API:

    * `build_sam2(model_cfg, checkpoint_path, device=...)` assembles the
      model from a Hydra-style architecture config name
      (`models.sam2.extra_params.model_cfg`, e.g. `"sam2_hiera_l.yaml"`,
      shipped inside the `sam2` package) and the checkpoint file resolved
      through the shared `CheckpointManager`/`BaseModel.load()` lifecycle
      exactly like every other model in this codebase.
    * `SAM2ImagePredictor` wraps the assembled model with `.set_image()` +
      `.predict(point_coords=, point_labels=, box=, multimask_output=)`,
      returning one or more candidate masks with confidence scores; this
      integration selects the highest-scoring mask.

This model does not perform "face preservation", "hair preservation", or
"background preservation" by itself — those are per-region *prompts*
(bounding boxes derived from `InsightFaceWrapper`'s detection, in this
codebase) supplied by `services/identity_refinement_service.py`, which
calls this same model/wrapper multiple times with different prompts (face
box, hair box, background box), mirroring the established precedent of
`GarmentProcessor` and `VirtualTryOnService` both calling the shared
`BiRefNetWrapper` more than once with different inputs.

FP16/CPU-offload notes: SAM2's official demos run inference under
`torch.autocast(device_type="cuda", dtype=torch.bfloat16)` rather than
casting the whole model to `.half()` (the mask decoder is numerically
sensitive in fp16), so `enable_fp16` here enables that autocast context
around `predict()` on CUDA only — it is a no-op on CPU/MPS. `diffusers`-
style `enable_model_cpu_offload()` does not apply to a non-`diffusers`
model; `enable_cpu_offload` here is a small, self-contained equivalent:
the underlying SAM2 module is kept on CPU between calls and moved to the
target device only for the duration of `predict()`, then moved back —
trading latency for peak VRAM on constrained GPU servers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vton_backend.core.exceptions import ModelLoadError
from vton_backend.core.logger import get_logger
from vton_backend.models.base_model import BaseModel, ModelMetadata
from vton_backend.utils.checkpoint_manager import CheckpointInfo
from vton_backend.utils.dependency_checker import DependencySpec
from vton_backend.utils.device_manager import ResolvedDevice

logger = get_logger(__name__)

_DEFAULT_MODEL_CFG = "sam2_hiera_l.yaml"
_DEFAULT_MULTIMASK_OUTPUT = False
_DEFAULT_ENABLE_FP16 = True
_DEFAULT_ENABLE_CPU_OFFLOAD = False


@dataclass(slots=True)
class SAM2Handle:
    """Loaded model handle: the `SAM2ImagePredictor` plus the raw SAM2
    module (needed directly for the optional manual CPU-offload dance) and
    resolved device/precision settings.
    """

    predictor: object
    base_model: object
    device_string: str
    enable_fp16_autocast: bool
    enable_cpu_offload: bool


@dataclass(slots=True)
class SAM2RawInput:
    """Raw (post-wrapper-preprocess) input to `SAM2Model.predict()`."""

    image: np.ndarray  # (H, W, 3) uint8 RGB
    prompt_box: tuple[float, float, float, float] | None = None
    prompt_points: list[tuple[float, float]] | None = None
    prompt_point_labels: list[int] | None = None
    multimask_output: bool | None = None


@dataclass(slots=True)
class RawSAM2Output:
    """Raw model output: the single highest-scoring predicted mask."""

    mask: np.ndarray  # (H, W) uint8, 0/255
    score: float


class SAM2Model(BaseModel[SAM2RawInput, RawSAM2Output]):
    """Promptable high-quality image segmentation via SAM2.

    `predict()` input: `SAM2RawInput`.
    `predict()` output: `RawSAM2Output`.
    """

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="sam2",
            version="hiera-large",
            task="segmentation",
            description=(
                "SAM2 promptable (point/box) segmentation, used for "
                "high-quality face/hair/background mask refinement of the "
                "raw try-on image."
            ),
            tags=("segmentation", "sam2", "mask-refinement"),
        )

    @property
    def required_dependencies(self) -> list[DependencySpec]:
        return [
            DependencySpec(import_name="torch", min_version="2.0.0"),
            DependencySpec(import_name="sam2", package_name="sam2"),
            DependencySpec(import_name="cv2", package_name="opencv-python-headless"),
            DependencySpec(import_name="numpy"),
        ]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def _load_impl(
        self, checkpoint_info: CheckpointInfo, device: ResolvedDevice
    ) -> SAM2Handle:
        params = self._config.extra_params
        model_cfg = params.get("model_cfg", _DEFAULT_MODEL_CFG)
        enable_cpu_offload = bool(
            params.get("enable_cpu_offload", _DEFAULT_ENABLE_CPU_OFFLOAD)
        )
        enable_fp16 = bool(params.get("enable_fp16", _DEFAULT_ENABLE_FP16))
        is_cuda = device.device_type.value == "cuda"

        if not model_cfg:
            raise ModelLoadError(
                "SAM2 requires models.sam2.extra_params.model_cfg (the "
                "Hydra architecture config name matching the checkpoint, "
                "e.g. 'sam2_hiera_l.yaml') to be configured",
                details={"model_name": self._config.name},
            )

        load_device = "cpu" if enable_cpu_offload else device.device_string
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            sam2_module = build_sam2(
                model_cfg, str(checkpoint_info.path), device=load_device
            )
            predictor = SAM2ImagePredictor(sam2_module)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to build SAM2 predictor: {exc}",
                details={
                    "model_name": self._config.name,
                    "model_cfg": model_cfg,
                },
            ) from exc

        logger.info(
            "SAM2 predictor loaded (model_cfg='{}', device='{}', "
            "fp16_autocast={}, cpu_offload={}).",
            model_cfg,
            device.device_string,
            enable_fp16 and is_cuda,
            enable_cpu_offload,
        )
        return SAM2Handle(
            predictor=predictor,
            base_model=sam2_module,
            device_string=device.device_string,
            enable_fp16_autocast=enable_fp16 and is_cuda,
            enable_cpu_offload=enable_cpu_offload,
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _predict_impl(
        self, model_handle: SAM2Handle, inputs: SAM2RawInput
    ) -> RawSAM2Output:
        import contextlib

        import torch

        params = self._config.extra_params
        multimask_output = (
            inputs.multimask_output
            if inputs.multimask_output is not None
            else bool(params.get("multimask_output", _DEFAULT_MULTIMASK_OUTPUT))
        )

        point_coords = (
            np.array(inputs.prompt_points, dtype=np.float32)
            if inputs.prompt_points
            else None
        )
        point_labels = (
            np.array(inputs.prompt_point_labels, dtype=np.int32)
            if inputs.prompt_point_labels
            else None
        )
        box = (
            np.array(inputs.prompt_box, dtype=np.float32)
            if inputs.prompt_box is not None
            else None
        )

        if model_handle.enable_cpu_offload:
            model_handle.base_model.to(model_handle.device_string)
        try:
            autocast_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if model_handle.enable_fp16_autocast
                else contextlib.nullcontext()
            )
            with autocast_ctx, torch.inference_mode():
                model_handle.predictor.set_image(inputs.image)
                masks, scores, _ = model_handle.predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=box,
                    multimask_output=multimask_output,
                )
        finally:
            if model_handle.enable_cpu_offload:
                model_handle.base_model.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        best_index = int(np.argmax(scores))
        mask = (np.asarray(masks[best_index]) > 0).astype(np.uint8) * 255
        score = float(scores[best_index])
        return RawSAM2Output(mask=mask, score=score)

    def _unload_impl(self, model_handle: SAM2Handle) -> None:
        try:
            import torch

            del model_handle.predictor
            del model_handle.base_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover - best-effort cleanup
            logger.warning("Non-fatal error while unloading SAM2 predictor.")
