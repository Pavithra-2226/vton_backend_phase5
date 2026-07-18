"""IDM-VTON model integration: diffusion-based virtual try-on image synthesis.

Architecture notes
-------------------
IDM-VTON (Choi et al., "Improving Diffusion Models for Authentic Virtual
Try-on in the Wild") synthesizes a photorealistic image of a person wearing
a target garment by combining, on top of a frozen SDXL inpainting UNet:

    * A "TryOn UNet" — the SDXL inpainting UNet itself — which regenerates
      only the masked garment region of the person image (the mask is
      supplied upstream by the existing `SCHPModel`/`SCHPWrapper` human
      parsing stage, isolating the upper-body/lower-body/dress region to
      be replaced), conditioned on a text description of the garment.
    * A "Garment Encoder" — a CLIP image encoder + IP-Adapter projection,
      loaded via `diffusers`' IP-Adapter mechanism exactly like the
      existing `InstantIDModel` integration — which extracts visual
      features from the garment cutout (produced upstream by
      `garment_processor.GarmentProcessor`, itself built on the existing
      `BiRefNetWrapper`) and injects them into the TryOn UNet's
      cross-attention layers, carrying the garment's texture/print/shape
      independent of the text prompt.
    * A configurable diffusion `Scheduler` (DDIM / DPM-Solver++ / Euler /
      PNDM), swappable via configuration without touching this file.

`ModelConfig.checkpoint_filename` (from `config/default.yaml` ->
`models.idm_vton.checkpoint_filename`) points at the IDM-VTON-tuned
IP-Adapter garment-encoder weight file, resolved and auto-downloaded
through the shared `CheckpointManager`/`BaseModel.load()` lifecycle exactly
like every other model in this codebase. The base SDXL inpainting UNet/
VAE/text-encoders/scheduler are large, standard `diffusers`-format
repositories; rather than re-implementing HTTP download/caching for them,
they are resolved via `diffusers`' own `from_pretrained(...)`, which
transparently accepts either a local directory path or a HuggingFace Hub
repo id and handles caching — this keeps the integration configuration-
driven (`extra_params`) without duplicating `DownloadManager`'s
responsibilities for a different asset shape (multi-file model repos vs.
single checkpoint files), mirroring the precedent already established by
`InstantIDModel`.

This integration is CPU/GPU aware via the shared `DeviceManager`: on CUDA
devices, the pipeline runs in fp16 for throughput/memory; on CPU/MPS it
falls back to fp32. Optional `enable_cpu_offload` / `enable_vae_slicing` /
`enable_xformers` flags (config-driven) manage peak VRAM on constrained
GPU servers.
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

_DEFAULT_BASE_MODEL_REPO = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
_DEFAULT_IMAGE_ENCODER_SUBFOLDER = "image_encoder"
_DEFAULT_IP_ADAPTER_SUBFOLDER = ""
_DEFAULT_NUM_INFERENCE_STEPS = 40
_DEFAULT_GUIDANCE_SCALE = 2.0
_DEFAULT_STRENGTH = 0.99
_DEFAULT_IP_ADAPTER_SCALE = 1.0
_DEFAULT_SEED = 42
_DEFAULT_OUTPUT_WIDTH = 768
_DEFAULT_OUTPUT_HEIGHT = 1024
_DEFAULT_SCHEDULER_TYPE = "dpm_solver_multistep"

_SUPPORTED_SCHEDULERS = (
    "ddim",
    "dpm_solver_multistep",
    "euler",
    "pndm",
)


@dataclass(slots=True)
class IDMVTONHandle:
    """Loaded model handle: the fully assembled diffusers inpainting
    pipeline (TryOn UNet + VAE + text encoders + garment-encoder IP-Adapter
    + scheduler) plus the resolved device/dtype it was placed on.
    """

    pipeline: object
    device_string: str
    torch_dtype: object


@dataclass(slots=True)
class IDMVTONRawInput:
    """Raw (post-wrapper-preprocess) input to `IDMVTONModel.predict()`."""

    person_image: np.ndarray  # (H, W, 3) uint8 RGB, image to be inpainted
    person_mask: np.ndarray  # (H, W) uint8, 255 = garment region to regenerate
    garment_image: np.ndarray  # (H, W, 3) uint8 RGB, garment reference (IP-Adapter)
    garment_description: str
    negative_prompt: str = ""
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    strength: float | None = None
    ip_adapter_scale: float | None = None
    seed: int | None = None
    output_width: int = _DEFAULT_OUTPUT_WIDTH
    output_height: int = _DEFAULT_OUTPUT_HEIGHT


@dataclass(slots=True)
class RawIDMVTONOutput:
    """Raw model output: the generated RGB try-on image plus generation
    metadata.
    """

    image: np.ndarray  # (H, W, 3) uint8, RGB
    seed_used: int


class IDMVTONModel(BaseModel[IDMVTONRawInput, RawIDMVTONOutput]):
    """Diffusion-based virtual try-on image synthesis via IDM-VTON.

    `predict()` input: `IDMVTONRawInput`.
    `predict()` output: `RawIDMVTONOutput`.
    """

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="idm_vton",
            version="sdxl-inpaint-1.0",
            task="virtual_try_on",
            description=(
                "SDXL inpainting TryOn UNet + IP-Adapter garment encoder "
                "pipeline for diffusion-based virtual try-on image "
                "synthesis."
            ),
            tags=("try-on", "sdxl", "inpainting", "ip-adapter", "diffusers"),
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
    ) -> IDMVTONHandle:
        params = self._config.extra_params
        base_model_repo = params.get("base_model_repo", _DEFAULT_BASE_MODEL_REPO)
        image_encoder_subfolder = (
            params.get("image_encoder_subfolder", _DEFAULT_IMAGE_ENCODER_SUBFOLDER)
            or None
        )
        ip_adapter_subfolder = params.get(
            "ip_adapter_subfolder", _DEFAULT_IP_ADAPTER_SUBFOLDER
        )
        scheduler_type = str(
            params.get("scheduler_type", _DEFAULT_SCHEDULER_TYPE)
        ).lower()

        if not base_model_repo:
            raise ModelLoadError(
                "IDM-VTON requires models.idm_vton.extra_params.base_model_repo "
                "(a local path or HuggingFace Hub repo id) to be configured",
                details={"model_name": self._config.name},
            )
        if scheduler_type not in _SUPPORTED_SCHEDULERS:
            raise ModelLoadError(
                f"Unsupported models.idm_vton.extra_params.scheduler_type "
                f"'{scheduler_type}'; supported: {_SUPPORTED_SCHEDULERS}",
                details={"model_name": self._config.name},
            )

        import torch
        from diffusers import StableDiffusionXLInpaintPipeline

        is_cuda = device.device_type.value == "cuda"
        torch_dtype = torch.float16 if is_cuda else torch.float32

        try:
            pipeline = StableDiffusionXLInpaintPipeline.from_pretrained(
                base_model_repo,
                torch_dtype=torch_dtype,
                add_watermarker=False,
            )
            pipeline.scheduler = self._build_scheduler(
                scheduler_type, pipeline.scheduler.config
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
                f"Failed to build IDM-VTON SDXL inpainting pipeline: {exc}",
                details={
                    "model_name": self._config.name,
                    "base_model_repo": base_model_repo,
                },
            ) from exc

        logger.info(
            "IDM-VTON pipeline loaded (base_model='{}', ip_adapter='{}', "
            "scheduler='{}', device='{}', dtype='{}').",
            base_model_repo,
            checkpoint_info.path.name,
            scheduler_type,
            device.device_string,
            torch_dtype,
        )
        return IDMVTONHandle(
            pipeline=pipeline,
            device_string=device.device_string,
            torch_dtype=torch_dtype,
        )

    @staticmethod
    def _build_scheduler(scheduler_type: str, scheduler_config: object) -> object:
        """Construct the requested scheduler class from the base pipeline's
        existing scheduler configuration, so VAE/UNet-specific config (e.g.
        `prediction_type`) is preserved regardless of which sampler is used.
        """
        from diffusers import (
            DDIMScheduler,
            DPMSolverMultistepScheduler,
            EulerDiscreteScheduler,
            PNDMScheduler,
        )

        scheduler_classes = {
            "ddim": DDIMScheduler,
            "dpm_solver_multistep": DPMSolverMultistepScheduler,
            "euler": EulerDiscreteScheduler,
            "pndm": PNDMScheduler,
        }
        scheduler_cls = scheduler_classes[scheduler_type]
        return scheduler_cls.from_config(scheduler_config)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _predict_impl(
        self, model_handle: IDMVTONHandle, inputs: IDMVTONRawInput
    ) -> RawIDMVTONOutput:
        import torch
        from PIL import Image

        params = self._config.extra_params

        seed = (
            inputs.seed
            if inputs.seed is not None
            else int(params.get("default_seed", _DEFAULT_SEED))
        )
        generator = torch.Generator(device=model_handle.device_string).manual_seed(
            seed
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
        strength = float(
            inputs.strength
            if inputs.strength is not None
            else params.get("strength", _DEFAULT_STRENGTH)
        )
        if inputs.ip_adapter_scale is not None:
            model_handle.pipeline.set_ip_adapter_scale(
                float(inputs.ip_adapter_scale)
            )

        person_pil = Image.fromarray(inputs.person_image, mode="RGB").resize(
            (inputs.output_width, inputs.output_height), Image.LANCZOS
        )
        mask_pil = Image.fromarray(inputs.person_mask, mode="L").resize(
            (inputs.output_width, inputs.output_height), Image.NEAREST
        )
        garment_pil = Image.fromarray(inputs.garment_image, mode="RGB")

        result = model_handle.pipeline(
            prompt=inputs.garment_description,
            negative_prompt=inputs.negative_prompt,
            image=person_pil,
            mask_image=mask_pil,
            ip_adapter_image=garment_pil,
            strength=strength,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            width=inputs.output_width,
            height=inputs.output_height,
            generator=generator,
        )
        image = np.array(result.images[0].convert("RGB"), dtype=np.uint8)
        return RawIDMVTONOutput(image=image, seed_used=seed)

    def _unload_impl(self, model_handle: IDMVTONHandle) -> None:
        try:
            import torch

            del model_handle.pipeline
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover - best-effort cleanup
            logger.warning("Non-fatal error while unloading IDM-VTON pipeline.")
