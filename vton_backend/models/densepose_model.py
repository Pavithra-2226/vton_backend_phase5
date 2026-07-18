"""DensePose model integration: dense human-surface correspondence (IUV maps)
via Detectron2's DensePose extension.

Architecture notes
-------------------
DensePose maps every foreground human pixel to a (I, U, V) coordinate on a
canonical 3D body surface:

    * I: body-part/segment index (24 SMPL surface charts), uint8.
    * U, V: continuous surface coordinates within that chart, in [0, 1].

This integration uses Detectron2's `DefaultPredictor` with a DensePose
config (`MODEL.ROI_DENSEPOSE_HEAD`) merged on top of a standard Mask R-CNN
FPN backbone config. `ModelConfig.checkpoint_filename` (from
`config/default.yaml` -> `models.densepose.checkpoint_filename`) points at
the DensePose model weights (`.pkl`), resolved and auto-downloaded through
the shared `CheckpointManager`/`BaseModel.load()` lifecycle. The base
Detectron2/DensePose YAML config file is a small, versioned text asset
(not a multi-GB weight file), so it is resolved via a local repository path
declared in `extra_params.config_yaml_path` rather than the checkpoint
pipeline — consistent with how `PathManager` centralizes all filesystem
access without hardcoding paths in this module.

Device handling defers to `DeviceManager`/`ResolvedDevice.device_string`
(e.g. "cuda:0", "cpu"), which Detectron2's `cfg.MODEL.DEVICE` accepts
directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vton_backend.core.exceptions import ModelLoadError
from vton_backend.core.logger import get_logger
from vton_backend.models.base_model import BaseModel, ModelMetadata
from vton_backend.utils.checkpoint_manager import CheckpointInfo
from vton_backend.utils.dependency_checker import DependencySpec
from vton_backend.utils.device_manager import ResolvedDevice

logger = get_logger(__name__)

_DEFAULT_SCORE_THRESHOLD = 0.7
_NUM_BODY_PARTS = 24  # SMPL DensePose chart count (I in [0=background, 1..24])


@dataclass(slots=True)
class DensePoseHandle:
    """Loaded model handle: the Detectron2 `DefaultPredictor` instance."""

    predictor: object
    device_string: str


@dataclass(slots=True)
class RawDensePoseInstance:
    """A single detected person's IUV chart result, in original image space."""

    bbox_xyxy: np.ndarray  # (4,) float32
    score: float
    labels: np.ndarray  # (H_box, W_box) uint8, per-pixel body-part index [0..24]
    uv: np.ndarray  # (2, H_box, W_box) float32, per-pixel (U, V) in [0, 1]


@dataclass(slots=True)
class RawDensePoseOutput:
    """All detected-person IUV results for a single input image."""

    image_height: int
    image_width: int
    instances: list[RawDensePoseInstance]


class DensePoseModel(BaseModel[np.ndarray, RawDensePoseOutput]):
    """Dense human-surface correspondence (IUV) estimation via Detectron2."""

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="densepose",
            version="r50_fpn",
            task="dense_pose_estimation",
            description=(
                "Detectron2 DensePose: per-pixel body-surface (I, U, V) "
                "chart estimation for detected humans."
            ),
            tags=("pose", "densepose", "iuv", "detectron2", "torch"),
        )

    @property
    def required_dependencies(self) -> list[DependencySpec]:
        return [
            DependencySpec(import_name="torch", min_version="2.0.0"),
            DependencySpec(import_name="detectron2"),
            DependencySpec(import_name="densepose"),
            DependencySpec(import_name="cv2", package_name="opencv-python-headless"),
            DependencySpec(import_name="numpy"),
        ]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def _load_impl(
        self, checkpoint_info: CheckpointInfo, device: ResolvedDevice
    ) -> DensePoseHandle:
        params = self._config.extra_params
        config_yaml_path = params.get("config_yaml_path")
        if not config_yaml_path:
            raise ModelLoadError(
                "DensePose requires "
                "models.densepose.extra_params.config_yaml_path (path to "
                "a DensePose Detectron2 YAML config, e.g. "
                "'densepose_rcnn_R_50_FPN_s1x.yaml') to be configured",
                details={"model_name": self._config.name},
            )
        config_path = Path(config_yaml_path)
        if not config_path.is_file():
            raise ModelLoadError(
                f"DensePose config YAML not found at {config_path}",
                details={
                    "model_name": self._config.name,
                    "config_yaml_path": str(config_path),
                },
            )

        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor

        try:
            from densepose import add_densepose_config
        except ImportError as exc:
            raise ModelLoadError(
                "The 'densepose' package (Detectron2's DensePose project) "
                "is not importable. Install it from "
                "detectron2/projects/DensePose per the project README.",
                details={"model_name": self._config.name},
            ) from exc

        try:
            cfg = get_cfg()
            add_densepose_config(cfg)
            cfg.merge_from_file(str(config_path))
            cfg.MODEL.WEIGHTS = str(checkpoint_info.path)
            cfg.MODEL.DEVICE = device.device_string
            cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = float(
                params.get("score_threshold", _DEFAULT_SCORE_THRESHOLD)
            )
            cfg.freeze()
            predictor = DefaultPredictor(cfg)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to build DensePose predictor: {exc}",
                details={
                    "model_name": self._config.name,
                    "checkpoint_path": str(checkpoint_info.path),
                    "config_yaml_path": str(config_path),
                },
            ) from exc

        logger.info(
            "DensePose predictor loaded (weights={}, config={}, device={}).",
            checkpoint_info.path.name,
            config_path.name,
            device.device_string,
        )
        return DensePoseHandle(predictor=predictor, device_string=device.device_string)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _predict_impl(
        self, model_handle: DensePoseHandle, inputs: np.ndarray
    ) -> RawDensePoseOutput:
        image_bgr = inputs
        img_h, img_w = image_bgr.shape[:2]

        outputs = model_handle.predictor(image_bgr)
        instances = outputs["instances"].to("cpu")

        results: list[RawDensePoseInstance] = []
        if instances.has("pred_densepose") and len(instances) > 0:
            pred_boxes = instances.pred_boxes.tensor.numpy()
            scores = instances.scores.numpy()
            densepose_outputs = instances.pred_densepose

            for i in range(len(instances)):
                labels, uv = self._extract_iuv(densepose_outputs, i)
                results.append(
                    RawDensePoseInstance(
                        bbox_xyxy=pred_boxes[i].astype(np.float32),
                        score=float(scores[i]),
                        labels=labels,
                        uv=uv,
                    )
                )
        results.sort(key=lambda r: r.score, reverse=True)
        return RawDensePoseOutput(
            image_height=img_h, image_width=img_w, instances=results
        )

    @staticmethod
    def _extract_iuv(densepose_outputs, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Extract per-pixel (labels, uv) arrays for detected instance
        `index` from Detectron2 DensePose's chart-based predictor output,
        which stores coarse body-part segmentation logits plus per-part
        (U, V) regression maps within each instance's bounding box.
        """
        chart_result = densepose_outputs[index]

        # `DensePoseChartPredictorOutput`-style objects expose `.labels`
        # (1, H, W) part-index map and `.uv` (2, H, W) coordinate map,
        # already argmax'd/cropped to the instance's box by Detectron2's
        # DensePose postprocessing (`densepose_outputs` is produced via
        # `DensePoseResultExtractor`).
        labels_tensor = chart_result.labels
        uv_tensor = chart_result.uv

        labels = labels_tensor.squeeze(0).to("cpu").numpy().astype(np.uint8)
        uv = uv_tensor.to("cpu").numpy().astype(np.float32)
        return labels, uv

    def _unload_impl(self, model_handle: DensePoseHandle) -> None:
        try:
            import torch

            del model_handle.predictor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover - best-effort cleanup
            logger.warning("Non-fatal error while unloading DensePose predictor.")
