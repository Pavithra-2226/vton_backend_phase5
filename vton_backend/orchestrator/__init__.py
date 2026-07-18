"""Orchestrator layer: drives ordered execution of pipeline stages.

Composed of:
    - PipelineContext: per-request shared state.
    - ModelManager: lazy-loading cache of BaseModel instances.
    - PipelineOrchestrator: executes configured stages against a context.

This layer is completely model-agnostic; it depends only on the
`models` and `wrappers` abstractions/registries, never on concrete model
implementations.
"""

from vton_backend.orchestrator.model_manager import ModelManager
from vton_backend.orchestrator.pipeline_context import PipelineContext, StageResult
from vton_backend.orchestrator.pipeline_orchestrator import (
    PipelineOrchestrator,
    StageInputAdapter,
)

__all__ = [
    "ModelManager",
    "PipelineContext",
    "StageResult",
    "PipelineOrchestrator",
    "StageInputAdapter",
]
