"""
core/loaders/idmvton_loader.py

IDM-VTON loader. Runtime: PyTorch.

Like InstantID, the IDM-VTON checkpoint here is an IP-Adapter weight
file (garment-conditioning adapter) applied on top of an SDXL
diffusers pipeline, not a standalone network. `load()` loads the
IP-Adapter state dict; `predict()` attaches it to a caller-supplied
pipeline and runs garment-conditioned try-on generation.
"""

import logging
from typing import Any

from .base_loader import BaseLoader
from vton_backend.config.settings import Settings

settings = Settings()

logger = logging.getLogger(__name__)


class IDMVTONLoader(BaseLoader):
    """Loader for the IDM-VTON garment IP-Adapter weights."""

    def __init__(self):
        super().__init__(model_name="IDM-VTON")

    # ------------------------------------------------------------------

    def _load_model(self, device: Any) -> Any:
        weight_path = settings.CHECKPOINT_PATHS["idm_vton"]["ip_adapter"]
        if not weight_path.exists():
            raise FileNotFoundError(f"IDM-VTON IP-Adapter weights missing at {weight_path}")

        import torch

        state_dict = torch.load(str(weight_path), map_location=device, weights_only=True)
        return state_dict

    def _predict(
        self,
        model: Any,
        pipeline: Any,
        garment_image,
        pose_image,
        prompt: str = "",
        **kwargs,
    ) -> Any:
        """
        Args:
            model: the loaded garment IP-Adapter state dict (from load()).
            pipeline: a pre-constructed IDM-VTON-compatible SDXL pipeline.
            garment_image: preprocessed garment crop (PIL.Image or tensor).
            pose_image: DensePose/pose-conditioning image for the target body.
            prompt: optional auxiliary text prompt.

        Returns:
            A single generated PIL.Image showing the garment fitted onto
            the target pose.
        """
        if not hasattr(pipeline, "load_ip_adapter"):
            raise RuntimeError(
                "Supplied pipeline does not expose load_ip_adapter(); "
                "use an IDM-VTON-compatible SDXL pipeline."
            )

        pipeline.load_ip_adapter(model)
        result = pipeline(
            prompt=prompt,
            image=pose_image,
            ip_adapter_image=garment_image,
            num_inference_steps=kwargs.get("num_inference_steps", 30),
            guidance_scale=kwargs.get("guidance_scale", 2.0),
        )
        return result.images[0]
