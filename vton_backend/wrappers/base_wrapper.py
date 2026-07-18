"""Abstract base class for model WRAPPERS.

Distinction between `models` and `wrappers`:
    - `models.BaseModel` owns the low-level lifecycle of a single AI model
      (load weights, run raw inference, unload).
    - `wrappers.BaseWrapper` owns the PRE/POST-PROCESSING and adapts a
      `BaseModel`'s raw tensors/arrays into domain objects the orchestrator
      and services layer work with (e.g. converting InsightFace's raw ONNX
      output into a `FaceAnalysisResult` with landmarks, embeddings, bbox).

This separation means a model's inference internals can change (e.g.
swapping ONNX for TensorRT) without touching any pre/post-processing code,
and pre/post-processing can be unit tested independently of heavy model
weights via mocking `BaseModel`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from vton_backend.core.exceptions import ModelNotLoadedError, WrapperError
from vton_backend.core.logger import get_logger
from vton_backend.models.base_model import BaseModel

logger = get_logger(__name__)

TRawInput = TypeVar("TRawInput")
TRawOutput = TypeVar("TRawOutput")
TWrappedInput = TypeVar("TWrappedInput")
TWrappedOutput = TypeVar("TWrappedOutput")


class BaseWrapper(ABC, Generic[TWrappedInput, TWrappedOutput]):
    """Adapts a `BaseModel` with domain-friendly pre/post-processing.

    Subclasses MUST implement:
        - `preprocess`: domain input -> raw model input
        - `postprocess`: raw model output -> domain output

    The wrapper owns a reference to a `BaseModel` instance but does NOT
    manage its lifecycle directly — that remains the orchestrator's
    responsibility (via the model registry), keeping a single source of
    truth for load/unload state.
    """

    def __init__(self, model: BaseModel) -> None:
        self._model = model

    @property
    def model(self) -> BaseModel:
        return self._model

    @property
    def wrapper_name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def preprocess(self, domain_input: TWrappedInput):
        """Convert a domain-level input object into whatever raw structure
        the underlying `BaseModel.predict()` expects.
        """
        raise NotImplementedError

    @abstractmethod
    def postprocess(self, raw_output) -> TWrappedOutput:
        """Convert the underlying model's raw output into a domain-level
        result object.
        """
        raise NotImplementedError

    def run(self, domain_input: TWrappedInput) -> TWrappedOutput:
        """End-to-end convenience method: preprocess -> model.predict ->
        postprocess. Most callers should use this rather than calling the
        three steps manually.
        """
        if not self._model.is_loaded:
            raise ModelNotLoadedError(
                f"Underlying model for wrapper '{self.wrapper_name}' is not "
                f"loaded",
                details={"wrapper": self.wrapper_name},
            )

        try:
            raw_input = self.preprocess(domain_input)
            raw_output = self._model.predict(raw_input)
            return self.postprocess(raw_output)
        except (ModelNotLoadedError, WrapperError):
            raise
        except Exception as exc:
            logger.exception(
                "Wrapper '{}' failed while processing input.", self.wrapper_name
            )
            raise WrapperError(
                f"Wrapper '{self.wrapper_name}' failed: {exc}",
                details={"wrapper": self.wrapper_name},
            ) from exc
