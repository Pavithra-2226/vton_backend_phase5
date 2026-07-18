"""Validation of inbound API request payloads at the business-logic level
(beyond what Pydantic schema validation already guarantees at the wire
level). This layer enforces cross-field and domain-specific rules — e.g.
"garment_image and person_image must reference different assets", or
"requested pipeline stages must be a valid, known subset".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from vton_backend.core.exceptions import RequestValidationError
from vton_backend.core.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class TryOnRequestFields:
    """Minimal field set required to validate a virtual try-on request.

    This intentionally does NOT depend on the API layer's pydantic schema
    (core/utils must never import from api/) — the API layer maps its
    pydantic model into this dataclass before calling the validator.
    """

    person_image_filename: str
    garment_image_filename: str
    requested_stages: tuple[str, ...]


class RequestValidator:
    """Stateless validators for structured request payloads."""

    def validate_try_on_request(
        self,
        fields: TryOnRequestFields,
        *,
        known_stage_names: Iterable[str],
    ) -> None:
        errors: list[str] = []

        if not fields.person_image_filename:
            errors.append("person_image_filename is required")
        if not fields.garment_image_filename:
            errors.append("garment_image_filename is required")

        if (
            fields.person_image_filename
            and fields.garment_image_filename
            and fields.person_image_filename == fields.garment_image_filename
        ):
            errors.append(
                "person_image_filename and garment_image_filename must differ"
            )

        known_set = set(known_stage_names)
        unknown_stages = [s for s in fields.requested_stages if s not in known_set]
        if unknown_stages:
            errors.append(f"Unknown pipeline stages requested: {unknown_stages}")

        if errors:
            raise RequestValidationError(
                "Try-on request failed validation",
                details={"errors": errors},
            )

    def require_fields(
        self, payload: dict[str, Any], required_fields: Iterable[str]
    ) -> None:
        missing = [f for f in required_fields if f not in payload or payload[f] in (None, "")]
        if missing:
            raise RequestValidationError(
                f"Missing required fields: {missing}",
                details={"missing_fields": missing},
            )

    def require_non_empty_string(self, value: Any, *, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise RequestValidationError(
                f"Field '{field_name}' must be a non-empty string",
                details={"field_name": field_name, "value": value},
            )
        return value
