"""InstantID model integration: identity-preserving SDXL generation.

Architecture notes
-------------------
InstantID (Wang et al.) achieves zero-shot identity preservation by
combining three components on top of a frozen SDXL UNet:

    * A face embedding (512-d ArcFace vector, produced upstream by the
      existing `InsightFaceModel`) injected via an IP-Adapter ("FaceID")
      cross-attention branch — this carries *who* the person is.
    * A ControlNet conditioned on a rendered 5-point facial keypoint image
      ("face-kps" control image) — this carries *where/how* the face is
      positioned (pose/orientation), independent of identity.
    * The frozen SDXL UNet/VAE/text-encoders themselves, loaded from a
      standard `diffusers` SDXL checkpoint.

`ModelConfig.checkpoint_filename` (from `config/default.yaml` ->
`models.instantid.checkpoint_filename`) points at the primary IP-Adapter
weight file (e.g. `ip-adapter.bin`), resolved and auto-downloaded through
the shared `CheckpointManager`/`BaseModel.load()` lifecycle exactly like
every other model in this codebase. The SDXL base UNet and the InstantID
ControlNet are large, standard `diffusers`-format repositories; rather than
re-implementing HTTP download/caching for them, they are resolved via
`diffusers`' own `from_pretrained(...)`, which transparently accepts either
a local directory path or a HuggingFace Hub repo id and handles caching —
this keeps the integration configuration-driven (`extra_params`) without
duplicating `DownloadManager`'s responsibilities for a different asset
shape (multi-file model repos vs. single checkpoint files).

This integration is CPU/GPU aware via the shared `DeviceManager`: on CUDA
devices, the pipeline runs in fp16 for throughput/memory; on CPU/MPS it
falls back to fp32.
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

_DEFAULT_SDXL_BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
_DEFAULT_CONTROLNET_REPO = "InstantX/InstantID"
_DEFAULT_CONTROLNET_SUBFOLDER = "ControlNetModel"
_DEFAULT_IP_ADAPTER_SUBFOLDER = ""
_DEFAULT_NUM_INFERENCE_STEPS = 30
_DEFAULT_GUIDANCE_SCALE = 5.0
_DEFAULT_CONTROLNET_CONDITIONING_SCALE = 0.8
_DEFAULT_IP_ADAPTER_SCALE = 0.8
_DEFAULT_SEED = 42
_DEFAULT_OUTPUT_SIZE = 1024

# Canonical 5-point face keypoint draw order + per-point colors, matching
# the InsightFace 5-point landmark layout (left eye, right eye, nose,
# left mouth corner, right mouth corner). Used to render the ControlNet
# conditioning image ("face-kps") from a set of landmarks.
_FACE_KPS_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
)
_FACE_KPS_LIMB_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 4),
)


@dataclass(slots=True)
class InstantIDHandle:
    """Loaded model handle: the fully assembled diffusers pipeline plus the
    resolved device/dtype it was placed on.
    """

    pipeline: object
    device_string: str
    torch_dtype: object


@dataclass(slots=True)
class InstantIDRawInput:
    """Raw (post-wrapper-preprocess) input to `InstantIDModel.predict()`."""

    face_embedding: np.ndarray  # (512,) float32, L2-normalized ArcFace embedding
    face_landmarks_5: np.ndarray  # (5, 2) float32, source image pixel coords
    source_image_size: tuple[int, int]  # (width, height) landmarks were computed in
    prompt: str
    negative_prompt: str = ""
    target_landmarks_5: np.ndarray | None = None  # target-pose face kps override
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    ip_adapter_scale: float | None = None
    controlnet_conditioning_scale: float | None = None
    seed: int | None = None
    output_width: int = _DEFAULT_OUTPUT_SIZE
    output_height: int = _DEFAULT_OUTPUT_SIZE


@dataclass(slots=True)
class RawInstantIDOutput:
    """Raw model output: the generated RGB image plus generation metadata."""

    image: np.ndarray  # (H, W, 3) uint8, RGB
    seed_used: int


class InstantIDModel(BaseModel[InstantIDRawInput, RawInstantIDOutput]):
    """Identity-preserving SDXL image generation via InstantID.

    `predict()` input: `InstantIDRawInput`.
    `predict()` output: `RawInstantIDOutput`.
    """

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="instantid",
            version="sdxl-1.0",
            task="face_identity",
            description=(
                "SDXL + ControlNet(face-keypoints) + IP-Adapter(FaceID) "
                "pipeline for identity-preserving, pose-conditioned "
                "human image generation."
            ),
            tags=("identity", "sdxl", "ip-adapter", "controlnet", "diffusers"),
        )

    @property
    def required_dependencies(self) -> list[DependencySpec]:
        return [
            DependencySpec(import_name="torch", min_version="2.0.0"),
            DependencySpec(import_name="diffusers", min_version="0.27.0"),
            DependencySpec(import_name="transformers", min_version="4.36.0"),
            DependencySpec(import_name="cv2", package_name="opencv-python-headless"),
            DependencySpec(import_name="PIL", package_name="Pillow"),
            DependencySpec(import_name="numpy"),
        ]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def _load_impl(
        self, checkpoint_info: CheckpointInfo, device: ResolvedDevice
    ) -> InstantIDHandle:
        params = self._config.extra_params
        sdxl_base_model = params.get("sdxl_base_model", _DEFAULT_SDXL_BASE_MODEL)
        controlnet_repo = params.get("controlnet_repo", _DEFAULT_CONTROLNET_REPO)
        controlnet_subfolder = params.get(
            "controlnet_subfolder", _DEFAULT_CONTROLNET_SUBFOLDER
        )
        ip_adapter_subfolder = params.get(
            "ip_adapter_subfolder", _DEFAULT_IP_ADAPTER_SUBFOLDER
        )
        image_encoder_subfolder = params.get("image_encoder_subfolder") or None

        if not sdxl_base_model:
            raise ModelLoadError(
                "InstantID requires "
                "models.instantid.extra_params.sdxl_base_model (a local "
                "path or HuggingFace Hub repo id) to be configured",
                details={"model_name": self._config.name},
            )
        if not controlnet_repo:
            raise ModelLoadError(
                "InstantID requires "
                "models.instantid.extra_params.controlnet_repo (a local "
                "path or HuggingFace Hub repo id) to be configured",
                details={"model_name": self._config.name},
            )

        import torch
        from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline

        is_cuda = device.device_type.value == "cuda"
        torch_dtype = torch.float16 if is_cuda else torch.float32

        try:
            controlnet = ControlNetModel.from_pretrained(
                controlnet_repo,
                subfolder=controlnet_subfolder or None,
                torch_dtype=torch_dtype,
            )
            pipeline = StableDiffusionXLControlNetPipeline.from_pretrained(
                sdxl_base_model,
                controlnet=controlnet,
                torch_dtype=torch_dtype,
                add_watermarker=False,
            )
            pipeline.load_ip_adapter(
                str(checkpoint_info.path.parent),
                subfolder=ip_adapter_subfolder,
                weight_name=checkpoint_info.path.name,
                image_encoder_folder=image_encoder_subfolder,
            )
            pipeline.set_ip_adapter_scale(
                float(params.get("ip_adapter_scale", _DEFAULT_IP_ADAPTER_SCALE))
            )
            pipeline.to(device.device_string)

            if bool(params.get("enable_xformers", False)):
                pipeline.enable_xformers_memory_efficient_attention()
            if bool(params.get("enable_cpu_offload", False)):
                pipeline.enable_model_cpu_offload()
            if bool(params.get("enable_vae_slicing", True)):
                pipeline.enable_vae_slicing()
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to build InstantID SDXL pipeline: {exc}",
                details={
                    "model_name": self._config.name,
                    "sdxl_base_model": sdxl_base_model,
                    "controlnet_repo": controlnet_repo,
                },
            ) from exc

        logger.info(
            "InstantID pipeline loaded (base_model='{}', controlnet='{}', "
            "ip_adapter='{}', device='{}', dtype='{}').",
            sdxl_base_model,
            controlnet_repo,
            checkpoint_info.path.name,
            device.device_string,
            torch_dtype,
        )
        return InstantIDHandle(
            pipeline=pipeline,
            device_string=device.device_string,
            torch_dtype=torch_dtype,
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _predict_impl(
        self, model_handle: InstantIDHandle, inputs: InstantIDRawInput
    ) -> RawInstantIDOutput:
        import torch

        params = self._config.extra_params
        landmarks = (
            inputs.target_landmarks_5
            if inputs.target_landmarks_5 is not None
            else inputs.face_landmarks_5
        )
        control_image = self._draw_face_keypoints_image(
            landmarks,
            inputs.source_image_size,
            (inputs.output_width, inputs.output_height),
        )

        seed = (
            inputs.seed
            if inputs.seed is not None
            else int(params.get("default_seed", _DEFAULT_SEED))
        )
        generator = torch.Generator(device=model_handle.device_string).manual_seed(
            seed
        )

        face_embedding = torch.from_numpy(
            np.ascontiguousarray(inputs.face_embedding, dtype=np.float32)
        ).unsqueeze(0)
        face_embedding = face_embedding.to(
            model_handle.device_string, dtype=model_handle.torch_dtype
        )

        controlnet_scale = float(
            inputs.controlnet_conditioning_scale
            if inputs.controlnet_conditioning_scale is not None
            else params.get(
                "controlnet_conditioning_scale",
                _DEFAULT_CONTROLNET_CONDITIONING_SCALE,
            )
        )
        num_steps = int(
            inputs.num_inference_steps
            if inputs.num_inference_steps is not None
            else params.get("num_inference_steps", _DEFAULT_NUM_INFERENCE_STEPS)
        )
        guidance_scale = float(
            inputs.guidance_scale
            if inputs.guidance_scale is not None
            else params.get("guidance_scale", _DEFAULT_GUIDANCE_SCALE)
        )
        if inputs.ip_adapter_scale is not None:
            model_handle.pipeline.set_ip_adapter_scale(
                float(inputs.ip_adapter_scale)
            )

        result = model_handle.pipeline(
            prompt=inputs.prompt,
            negative_prompt=inputs.negative_prompt,
            image=control_image,
            ip_adapter_image_embeds=[face_embedding],
            controlnet_conditioning_scale=controlnet_scale,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            width=inputs.output_width,
            height=inputs.output_height,
            generator=generator,
        )
        image = np.array(result.images[0].convert("RGB"), dtype=np.uint8)
        return RawInstantIDOutput(image=image, seed_used=seed)

    # ------------------------------------------------------------------
    # Face-keypoint ControlNet conditioning image
    # ------------------------------------------------------------------
    @staticmethod
    def _draw_face_keypoints_image(
        landmarks_5: np.ndarray,
        source_size: tuple[int, int],
        output_size: tuple[int, int],
    ):
        """Render the 5-point face keypoint "skeleton" image InstantID's
        ControlNet was trained to condition on, rescaling landmarks from
        the source image's coordinate space into the output canvas.
        """
        import cv2
        from PIL import Image

        src_w, src_h = source_size
        out_w, out_h = output_size
        scale_x = out_w / max(src_w, 1)
        scale_y = out_h / max(src_h, 1)

        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        points = landmarks_5.astype(np.float32).copy()
        points[:, 0] *= scale_x
        points[:, 1] *= scale_y

        line_thickness = max(2, out_w // 200)
        point_radius = max(3, out_w // 150)

        for (a, b), color in zip(_FACE_KPS_LIMB_PAIRS, _FACE_KPS_COLORS):
            point_a = (int(points[a][0]), int(points[a][1]))
            point_b = (int(points[b][0]), int(points[b][1]))
            cv2.line(canvas, point_a, point_b, color, thickness=line_thickness)

        for (x, y), color in zip(points, _FACE_KPS_COLORS):
            cv2.circle(canvas, (int(x), int(y)), point_radius, color, thickness=-1)

        return Image.fromarray(canvas)

    def _unload_impl(self, model_handle: InstantIDHandle) -> None:
        try:
            import torch

            del model_handle.pipeline
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover - best-effort cleanup
            logger.warning("Non-fatal error while unloading InstantID pipeline.")
