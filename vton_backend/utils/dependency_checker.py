"""Runtime dependency verification.

Before a model wrapper attempts to load, it can declare the third-party
packages (and optionally minimum versions) it needs. `DependencyChecker`
verifies they are importable and version-compatible, raising a clear,
actionable exception instead of letting an obscure `ImportError` surface
deep inside model code.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version as pkg_version

from vton_backend.core.exceptions import (
    DependencyVersionMismatchError,
    MissingDependencyError,
)
from vton_backend.core.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class DependencySpec:
    """A single dependency requirement.

    Attributes:
        import_name: The name used in `import <import_name>` (e.g. "cv2").
        package_name: The PyPI distribution name (e.g. "opencv-python"),
            used for version lookups. Defaults to `import_name` if omitted.
        min_version: Optional minimum version string, compared component-wise.
    """

    import_name: str
    package_name: str | None = None
    min_version: str | None = None

    @property
    def resolved_package_name(self) -> str:
        return self.package_name or self.import_name


class DependencyChecker:
    """Verifies that required third-party packages are installed and, when
    specified, meet a minimum version requirement.
    """

    def check(self, specs: list[DependencySpec]) -> None:
        for spec in specs:
            self._check_single(spec)

    def check_optional(self, specs: list[DependencySpec]) -> dict[str, bool]:
        """Like `check`, but never raises — returns a per-spec availability
        map. Useful for feature-flagging optional acceleration libraries.
        """
        result: dict[str, bool] = {}
        for spec in specs:
            try:
                self._check_single(spec)
                result[spec.import_name] = True
            except (MissingDependencyError, DependencyVersionMismatchError):
                result[spec.import_name] = False
        return result

    # ------------------------------------------------------------------
    def _check_single(self, spec: DependencySpec) -> None:
        try:
            import_module(spec.import_name)
        except ImportError as exc:
            raise MissingDependencyError(
                f"Required dependency '{spec.import_name}' is not installed",
                details={
                    "import_name": spec.import_name,
                    "package_name": spec.resolved_package_name,
                },
            ) from exc

        if spec.min_version:
            self._check_version(spec)

    def _check_version(self, spec: DependencySpec) -> None:
        try:
            installed_version = pkg_version(spec.resolved_package_name)
        except PackageNotFoundError:
            logger.warning(
                "Could not resolve installed version for package '{}'; "
                "skipping version check.",
                spec.resolved_package_name,
            )
            return

        if self._version_tuple(installed_version) < self._version_tuple(
            spec.min_version
        ):
            raise DependencyVersionMismatchError(
                f"Package '{spec.resolved_package_name}' version "
                f"{installed_version} is older than required "
                f"{spec.min_version}",
                details={
                    "package_name": spec.resolved_package_name,
                    "installed_version": installed_version,
                    "required_min_version": spec.min_version,
                },
            )

    @staticmethod
    def _version_tuple(version_str: str) -> tuple[int, ...]:
        parts: list[int] = []
        for chunk in version_str.split(".")[:3]:
            digits = "".join(ch for ch in chunk if ch.isdigit())
            parts.append(int(digits) if digits else 0)
        while len(parts) < 3:
            parts.append(0)
        return tuple(parts)
