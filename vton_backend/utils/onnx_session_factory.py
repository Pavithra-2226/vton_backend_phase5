"""Shared ONNX Runtime session construction.

InsightFace, DWPose, SCHP, and BiRefNet are all integrated as ONNX Runtime
models (see each `models/<name>_model.py` docstring for rationale). Rather
than duplicating execution-provider selection / session-option tuning in
every model module, that logic lives here once and is reused — consistent
with the "utilities" layer already hosting `DeviceManager`, `GPUDetector`,
etc.

This module deliberately imports `onnxruntime` lazily inside functions
(not at module import time) so that importing the `vton_backend.utils`
package never requires `onnxruntime` to be installed — only model modules
that actually need it pay that import cost, and `DependencyChecker` is what
surfaces a clear error if it's missing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vton_backend.core.constants import DeviceType
from vton_backend.core.exceptions import ModelLoadError
from vton_backend.core.logger import get_logger
from vton_backend.utils.device_manager import ResolvedDevice

logger = get_logger(__name__)


def build_providers(resolved_device: ResolvedDevice) -> list[Any]:
    """Translate a `ResolvedDevice` into an ordered list of ONNX Runtime
    execution providers, always ending in `CPUExecutionProvider` as a safe
    final fallback (mirrors `DeviceManager`'s own CPU-fallback philosophy).
    """
    if resolved_device.device_type == DeviceType.CUDA:
        return [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": resolved_device.device_index,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "cudnn_conv_algo_search": "EXHAUSTIVE",
                },
            ),
            "CPUExecutionProvider",
        ]
    # ONNX Runtime has no first-class MPS execution provider; CoreML is the
    # closest accelerated option on Apple Silicon, with CPU as the fallback.
    if resolved_device.device_type == DeviceType.MPS:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def create_onnx_session(
    checkpoint_path: Path,
    resolved_device: ResolvedDevice,
    *,
    intra_op_num_threads: int | None = None,
    inter_op_num_threads: int | None = None,
):
    """Construct an `onnxruntime.InferenceSession` for `checkpoint_path`,
    configured for the given resolved device.

    Raises:
        ModelLoadError: if session creation fails for any reason (corrupt
            checkpoint, missing provider libraries, incompatible ONNX opset).
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - guarded by DependencyChecker
        raise ModelLoadError(
            "onnxruntime is not installed; cannot create an inference session",
            details={"checkpoint_path": str(checkpoint_path)},
        ) from exc

    providers = build_providers(resolved_device)

    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    if intra_op_num_threads is not None:
        session_options.intra_op_num_threads = intra_op_num_threads
    if inter_op_num_threads is not None:
        session_options.inter_op_num_threads = inter_op_num_threads

    try:
        session = ort.InferenceSession(
            str(checkpoint_path),
            sess_options=session_options,
            providers=providers,
        )
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to create ONNX Runtime session from {checkpoint_path}: {exc}",
            details={
                "checkpoint_path": str(checkpoint_path),
                "providers": [p if isinstance(p, str) else p[0] for p in providers],
            },
        ) from exc

    active_providers = session.get_providers()
    logger.info(
        "Created ONNX Runtime session for {} (requested providers={}, active={})",
        checkpoint_path.name,
        [p if isinstance(p, str) else p[0] for p in providers],
        active_providers,
    )
    return session


def resolve_extra_checkpoint(
    model_config,
    checkpoint_manager,
    *,
    filename_key: str,
    url_key: str,
    sha256_key: str,
    auto_download: bool = True,
):
    """Resolve a *secondary* checkpoint file described via a model's
    `extra_params` (e.g. DWPose's detector network, InsightFace's
    recognition network) using the same `CheckpointManager` machinery the
    primary checkpoint goes through.

    `model_config.extra_params` is expected to optionally contain:
        {filename_key}: checkpoint filename relative to checkpoints_dir
        {url_key}: download URL (optional)
        {sha256_key}: expected sha256 (optional)

    Returns `None` if `filename_key` is absent from `extra_params` (i.e. the
    model has no secondary checkpoint configured).
    """
    from dataclasses import replace

    filename = model_config.extra_params.get(filename_key)
    if not filename:
        return None

    extra_config = replace(
        model_config,
        checkpoint_filename=filename,
        checkpoint_url=model_config.extra_params.get(url_key, ""),
        checkpoint_sha256=model_config.extra_params.get(sha256_key, ""),
    )
    return checkpoint_manager.resolve(extra_config, auto_download=auto_download)
