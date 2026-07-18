"""Base class for application services.

Services sit ABOVE the orchestrator: they implement business use-cases
(e.g. `VirtualTryOnService.generate_try_on(...)`) by coordinating the
orchestrator, validators, and persistence concerns. Controllers in the API
layer call services; services never talk to the API layer, and the
orchestrator never talks to services — this keeps dependencies strictly
one-directional: api -> services -> orchestrator -> wrappers -> models -> utils/core.
"""

from __future__ import annotations

from abc import ABC
from typing import Callable, TypeVar

from vton_backend.core.exceptions import PipelineStageError, ValidationError
from vton_backend.core.logger import get_logger
from vton_backend.utils.common import Timer

T = TypeVar("T")


class BaseService(ABC):
    """Marker + convenience base class for services.

    Concrete services (e.g. `VirtualTryOnService`, `AssetService`) are added
    later as sibling modules in this package. This base class exists now so
    that shared cross-cutting service behaviour (structured logging,
    request-scoped context, metrics hooks) has one place to live without
    requiring changes to service subclasses when it's introduced.
    """

    def __init__(self) -> None:
        self._logger = get_logger(self.__class__.__module__)

    @property
    def logger(self):
        return self._logger

    def run_stage(
        self, stage_name: str, durations: dict[str, float], fn: Callable[[], T]
    ) -> T:
        """Run `fn()`, recording its wall-clock duration under `stage_name`
        in `durations` and wrapping unexpected exceptions in
        `PipelineStageError` for consistent error handling upstream.

        `ValidationError`/`PipelineStageError` raised by `fn()` propagate
        unchanged (they're already the caller's problem to handle, not an
        unexpected stage failure). Added in Phase 5 as a shared version of
        the timing/error-wrapping pattern `VirtualTryOnService` introduced
        in Phase 4, so newer services (`IdentityRefinementService`,
        `ProductionPipelineService`) don't duplicate it.
        """
        timer = Timer().start()
        try:
            result = fn()
        except (ValidationError, PipelineStageError):
            raise
        except Exception as exc:
            elapsed = timer.stop()
            durations[stage_name] = elapsed
            self.logger.exception(
                "Stage '{}' failed after {:.3f}s.", stage_name, elapsed
            )
            raise PipelineStageError(
                f"Stage '{stage_name}' failed: {exc}",
                details={"stage_name": stage_name},
            ) from exc
        else:
            elapsed = timer.stop()
            durations[stage_name] = elapsed
            self.logger.info(
                "Stage '{}' completed in {:.3f}s.", stage_name, elapsed
            )
            return result
