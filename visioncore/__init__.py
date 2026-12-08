"""VisionCore - Production-grade VRU Detection, Hybrid RAG,
and Automated Dual-Layer Evaluation Platform."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from visioncore.config import settings as settings

__version__ = "0.1.0"
__author__ = "VisionCore Team"
__description__ = (
    "Real-time Vulnerable Road User Detection with Hybrid RAG and Automated Evaluation"
)


def __getattr__(name: str) -> Any:
    """Lazily expose settings so standalone runtime imports do not require pydantic-settings."""
    if name == "settings":
        from visioncore.config import settings as _settings

        return _settings
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["settings", "__version__"]
