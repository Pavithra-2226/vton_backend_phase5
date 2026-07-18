"""Services layer: business use-cases built on top of the orchestrator.

Concrete services (e.g. VirtualTryOnService) are added here as the
corresponding models/wrappers/orchestrator stages come online. This
package intentionally ships with no concrete try-on logic yet — only the
`BaseService` scaffold — per the project scope (foundation only).
"""

from vton_backend.services.base_service import BaseService

__all__ = ["BaseService"]
