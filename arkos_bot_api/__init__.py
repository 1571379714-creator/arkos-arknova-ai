"""Arkos Bot API: Cross-platform SDK, HTTP/stdio UCI server, and cross-engine Arena for Arkos 2.2 (1.80B / Universal 600M)."""

from .models import MODEL_REGISTRY, ModelSpec, ensure_model, resolve_model_path


def __getattr__(name: str):
    if name in ("ArkosEngine", "sanitize_observation", "normalize_action_key"):
        from . import engine

        return getattr(engine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MODEL_REGISTRY",
    "ModelSpec",
    "ensure_model",
    "resolve_model_path",
    "ArkosEngine",
    "sanitize_observation",
    "normalize_action_key",
]
