"""Shared mutable state threaded through a single pipeline execution.

A fresh `PipelineContext` is created per try-on request. Each stage reads
whatever it needs from `artifacts` (populated by earlier stages) and writes
its own output back under its own key — stages never reach into each
other's internals directly, only through this well-defined contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class StageResult:
    stage_name: str
    success: bool
    duration_seconds: float
    error: str | None = None


@dataclass(slots=True)
class PipelineContext:
    """Per-request execution context passed through every pipeline stage.

    Attributes:
        request_id: Unique identifier for tracing/logging this run.
        inputs: The original, immutable request inputs (e.g. person_image
            path, garment_image path, options). Stages must not mutate this.
        artifacts: Mutable bag of intermediate results keyed by stage name
            (e.g. artifacts["insightface"] = FaceAnalysisResult(...)).
        stage_results: Execution metadata (timing, success/failure) for
            every stage that has run so far, in order.
    """

    request_id: str
    inputs: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    stage_results: list[StageResult] = field(default_factory=list)

    def get_artifact(self, stage_name: str, default: Any = None) -> Any:
        return self.artifacts.get(stage_name, default)

    def set_artifact(self, stage_name: str, value: Any) -> None:
        self.artifacts[stage_name] = value

    def record_stage_result(self, result: StageResult) -> None:
        self.stage_results.append(result)

    @property
    def has_failures(self) -> bool:
        return any(not r.success for r in self.stage_results)

    @property
    def total_duration_seconds(self) -> float:
        return sum(r.duration_seconds for r in self.stage_results)
