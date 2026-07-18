"""Device resolution: picks the best available compute device per-model,
with automatic CPU fallback, honoring both global and per-model preferences.
"""

from __future__ import annotations

from dataclasses import dataclass

from vton_backend.config.settings import DeviceSettings
from vton_backend.core.constants import DeviceType
from vton_backend.core.exceptions import InsufficientVRAMError, NoGPUAvailableError
from vton_backend.core.logger import get_logger
from vton_backend.utils.gpu_detector import GPUDetectionResult, GPUDetector

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ResolvedDevice:
    """The final device decision handed to a model wrapper."""

    device_type: DeviceType
    device_index: int
    device_string: str  # e.g. "cuda:0", "cpu", "mps"
    fallback_applied: bool


class DeviceManager:
    """Resolves logical device preferences ("auto", "cuda", "cpu", "mps")
    into a concrete, usable device string, applying CPU fallback rules from
    `DeviceSettings` when GPU is requested but unavailable/insufficient.
    """

    def __init__(
        self,
        settings: DeviceSettings,
        gpu_detector: GPUDetector | None = None,
    ) -> None:
        self._settings = settings
        self._gpu_detector = gpu_detector or GPUDetector()
        self._detection_cache: GPUDetectionResult | None = None

    def detection(self) -> GPUDetectionResult:
        if self._detection_cache is None:
            self._detection_cache = self._gpu_detector.detect()
        return self._detection_cache

    def resolve(
        self,
        preferred: str | None = None,
        *,
        required_vram_mb: int | None = None,
    ) -> ResolvedDevice:
        """Resolve a preference string into a concrete device.

        Args:
            preferred: "auto" | "cuda" | "cpu" | "mps". Defaults to the
                global `DeviceSettings.preferred` when None.
            required_vram_mb: Minimum free VRAM required for this specific
                model. Defaults to `DeviceSettings.min_required_vram_mb`.
        """
        preference = (preferred or self._settings.preferred).lower()
        min_vram = (
            required_vram_mb
            if required_vram_mb is not None
            else self._settings.min_required_vram_mb
        )
        detection = self.detection()

        if preference == DeviceType.CPU.value:
            return ResolvedDevice(DeviceType.CPU, -1, "cpu", fallback_applied=False)

        if preference == DeviceType.MPS.value:
            if detection.mps_available:
                return ResolvedDevice(DeviceType.MPS, 0, "mps", fallback_applied=False)
            return self._fallback_or_raise("MPS requested but not available")

        if preference in (DeviceType.CUDA.value, DeviceType.AUTO.value):
            gpu = self._select_gpu_with_sufficient_vram(detection, min_vram)
            if gpu is not None:
                return ResolvedDevice(
                    DeviceType.CUDA,
                    gpu.index,
                    f"cuda:{gpu.index}",
                    fallback_applied=False,
                )
            if detection.mps_available and preference == DeviceType.AUTO.value:
                return ResolvedDevice(DeviceType.MPS, 0, "mps", fallback_applied=False)
            return self._fallback_or_raise(
                f"No CUDA device with >= {min_vram}MB free VRAM found"
            )

        raise NoGPUAvailableError(
            f"Unknown device preference: {preference!r}",
            details={"preferred": preference},
        )

    # ------------------------------------------------------------------
    def _select_gpu_with_sufficient_vram(
        self, detection: GPUDetectionResult, min_vram_mb: int
    ):
        candidates = [g for g in detection.gpus if g.free_memory_mb >= min_vram_mb]
        if not candidates:
            return None
        return max(candidates, key=lambda g: g.free_memory_mb)

    def _fallback_or_raise(self, reason: str) -> ResolvedDevice:
        if self._settings.allow_cpu_fallback:
            logger.warning("{}. Falling back to CPU.", reason)
            return ResolvedDevice(DeviceType.CPU, -1, "cpu", fallback_applied=True)
        raise NoGPUAvailableError(reason, details={"cpu_fallback_allowed": False})
