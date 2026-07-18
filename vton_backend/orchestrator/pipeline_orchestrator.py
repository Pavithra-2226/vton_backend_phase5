"""Executes a configured, ordered sequence of pipeline stages (models via
their wrappers) against a `PipelineContext`.

The orchestrator has ZERO knowledge of any specific model. It only knows:
    - a list of stage names (from `PipelineSettings.stage_order` or an
      explicit override),
    - how to fetch a loaded `BaseModel` for a stage name (`ModelManager`),
    - how to fetch/construct a `BaseWrapper` for a stage name
      (`WrapperRegistry`),
    - how to run a wrapper against the context and record the result.

Adding a new model to the pipeline is purely a configuration + registration
change (YAML `pipeline.stage_order` + `register()` calls) — this file never
needs to change.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from vton_backend.config.settings import PipelineSettings
from vton_backend.core.exceptions import PipelineStageError
from vton_backend.core.logger import get_logger
from vton_backend.orchestrator.model_manager import ModelManager
from vton_backend.orchestrator.pipeline_context import PipelineContext, StageResult
from vton_backend.utils.common import Timer
from vton_backend.wrappers.registry import WrapperRegistry

logger = get_logger(__name__)

# A stage input adapter extracts whatever a wrapper's `run()` needs from the
# context (e.g. loading the person image, or pulling a previous stage's
# artifact). Concrete adapters are supplied by the services layer / stage
# registration code, keeping the orchestrator itself domain-agnostic.
StageInputAdapter = Callable[[PipelineContext], Any]


class PipelineOrchestrator:
    """Runs an ordered pipeline of model stages against a shared context."""

    def __init__(
        self,
        pipeline_settings: PipelineSettings,
        model_manager: ModelManager,
        wrapper_registry: WrapperRegistry,
        stage_input_adapters: dict[str, StageInputAdapter] | None = None,
    ) -> None:
        self._settings = pipeline_settings
        self._model_manager = model_manager
        self._wrapper_registry = wrapper_registry
        self._stage_input_adapters = stage_input_adapters or {}

    def register_stage_input_adapter(
        self, stage_name: str, adapter: StageInputAdapter
    ) -> None:
        """Register how to derive a given stage's wrapper input from the
        shared `PipelineContext`. Called during application bootstrap once
        per concrete model integration.
        """
        self._stage_input_adapters[stage_name] = adapter

    def run(
        self,
        context: PipelineContext,
        *,
        stage_names: Optional[list[str]] = None,
    ) -> PipelineContext:
        """Execute the pipeline stages (in order) against `context`,
        mutating and returning it.

        Args:
            context: The per-request execution context.
            stage_names: Optional override of which stages to run, in what
                order. Defaults to `PipelineSettings.stage_order`.
        """
        stages = stage_names if stage_names is not None else list(self._settings.stage_order)
        logger.info(
            "Starting pipeline run '{}' with stages: {}", context.request_id, stages
        )

        for stage_name in stages:
            self._run_stage(stage_name, context)
            if context.has_failures and self._settings.fail_fast:
                logger.error(
                    "Pipeline run '{}' aborted after stage '{}' due to "
                    "fail_fast=True.",
                    context.request_id,
                    stage_name,
                )
                break

        logger.info(
            "Pipeline run '{}' finished in {:.3f}s (failures={}).",
            context.request_id,
            context.total_duration_seconds,
            context.has_failures,
        )
        return context

    # ------------------------------------------------------------------
    def _run_stage(self, stage_name: str, context: PipelineContext) -> None:
        timer = Timer().start()
        try:
            model = self._model_manager.get(stage_name)
            wrapper = self._wrapper_registry.create(stage_name, model)

            adapter = self._stage_input_adapters.get(stage_name)
            if adapter is None:
                raise PipelineStageError(
                    f"No stage input adapter registered for '{stage_name}'",
                    details={"stage_name": stage_name},
                )
            stage_input = adapter(context)

            output = wrapper.run(stage_input)
            context.set_artifact(stage_name, output)

            elapsed = timer.stop()
            context.record_stage_result(
                StageResult(
                    stage_name=stage_name,
                    success=True,
                    duration_seconds=elapsed,
                )
            )
            logger.info("Stage '{}' completed in {:.3f}s.", stage_name, elapsed)
        except Exception as exc:
            elapsed = timer.stop()
            context.record_stage_result(
                StageResult(
                    stage_name=stage_name,
                    success=False,
                    duration_seconds=elapsed,
                    error=str(exc),
                )
            )
            logger.exception("Stage '{}' failed after {:.3f}s.", stage_name, elapsed)
            if not isinstance(exc, PipelineStageError):
                raise PipelineStageError(
                    f"Stage '{stage_name}' failed: {exc}",
                    details={"stage_name": stage_name},
                ) from exc
            raise
