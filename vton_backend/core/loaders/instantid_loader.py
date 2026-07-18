"""
core/loaders/instantid_loader.py

InstantID loader. Runtime: PyTorch.

InstantID ships as an IP-Adapter weight file applied on top of an SDXL
diffusers pipeline -- it is not a standalone network. `load()` loads
the IP-Adapter state dict; `predict()` attaches it to a caller-supplied
SDXL pipeline and runs identity-conditioned generation.
"""

import logging
from typing import Any

from .base_loader import BaseLoader
from vton_backend.config.settings import Settings

settings = Settings()

logger = logging.getLogger(__name__)


class InstantIDLoader(BaseLoader):
    """Loader for the InstantID IP-Adapter weights."""

    def __init__(self):
        super().__init__(model_name="InstantID")

    # ------------------------------------------------------------------

    def _load_model(self, device: Any) -> Any:
        import torch

        weight_path = settings.CHECKPOINT_PATHS["instantid"]["ip_adapter"]
        if not weight_path.exists():
            raise FileNotFoundError(f"InstantID IP-Adapter weights missing at {weight_path}")

        return torch.load(str(weight_path), map_location=device)

    def _predict(self, model: Any, pipeline: Any, face_embedding, prompt: str, **kwargs) -> Any:
        """
        Args:
            model: the loaded IP-Adapter state dict (from load()).
            pipeline: a pre-constructed InstantID-compatible SDXL
                      diffusers pipeline.
            face_embedding: identity embedding produced by InsightFace.
            prompt: text prompt guiding generation.

        Returns:
            A single generated PIL.Image.
        """
        if not hasattr(pipeline, "load_ip_adapter_instantid"):
            raise RuntimeError(
                "Supplied pipeline does not expose load_ip_adapter_instantid(); "
                "use an InstantID-compatible SDXL pipeline."
            )

        pipeline.load_ip_adapter_instantid(model)
        result = pipeline(
            prompt=prompt,
            image_embeds=face_embedding,
            num_inference_steps=kwargs.get("num_inference_steps", 30),
            guidance_scale=kwargs.get("guidance_scale", 5.0),
        )
        return result.images[0]
