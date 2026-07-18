"""GPU detection utilities.

Deliberately avoids importing heavy ML frameworks (torch, etc.) at module
import time — detection is done via lightweight, optional probing so this
module works even before any model dependency is installed. If `torch` is
available it is used for the most accurate detection; otherwise this falls
back to `nvidia-smi` subprocess probing, then reports no GPU.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from importlib import import_module
from typing import Optional

from vton_backend.core.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class GPUInfo:
    index: int
    name: str
    total_memory_mb: int
    free_memory_mb: int


@dataclass(frozen=True, slots=True)
class GPUDetectionResult:
    cuda_available: bool
    mps_available: bool
    gpu_count: int
    gpus: tuple[GPUInfo, ...]
    detection_method: str


class GPUDetector:
    """Probes the host machine for available GPU acceleration."""

    def detect(self) -> GPUDetectionResult:
        torch_result = self._detect_via_torch()
        if torch_result is not None:
            return torch_result

        nvidia_smi_result = self._detect_via_nvidia_smi()
        if nvidia_smi_result is not None:
            return nvidia_smi_result

        logger.warning("No GPU detection method succeeded; assuming CPU-only host.")
        return GPUDetectionResult(
            cuda_available=False,
            mps_available=False,
            gpu_count=0,
            gpus=(),
            detection_method="none",
        )

    # ------------------------------------------------------------------
    def _detect_via_torch(self) -> Optional[GPUDetectionResult]:
        try:
            torch = import_module("torch")
        except ImportError:
            return None

        cuda_available = bool(torch.cuda.is_available())
        mps_available = bool(
            getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        )

        gpus: list[GPUInfo] = []
        if cuda_available:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
                gpus.append(
                    GPUInfo(
                        index=idx,
                        name=props.name,
                        total_memory_mb=total_bytes // (1024 * 1024),
                        free_memory_mb=free_bytes // (1024 * 1024),
                    )
                )

        logger.debug(
            "GPU detection via torch: cuda={}, mps={}, count={}",
            cuda_available,
            mps_available,
            len(gpus),
        )
        return GPUDetectionResult(
            cuda_available=cuda_available,
            mps_available=mps_available,
            gpu_count=len(gpus),
            gpus=tuple(gpus),
            detection_method="torch",
        )

    def _detect_via_nvidia_smi(self) -> Optional[GPUDetectionResult]:
        if shutil.which("nvidia-smi") is None:
            return None

        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            logger.debug("nvidia-smi probing failed: {}", exc)
            return None

        gpus: list[GPUInfo] = []
        for line in output.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 4:
                continue
            index, name, total_mb, free_mb = parts
            gpus.append(
                GPUInfo(
                    index=int(index),
                    name=name,
                    total_memory_mb=int(total_mb),
                    free_memory_mb=int(free_mb),
                )
            )

        logger.debug("GPU detection via nvidia-smi: count={}", len(gpus))
        return GPUDetectionResult(
            cuda_available=len(gpus) > 0,
            mps_available=False,
            gpu_count=len(gpus),
            gpus=tuple(gpus),
            detection_method="nvidia-smi",
        )
