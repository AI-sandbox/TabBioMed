"""Consolidate raw benchmark evaluations into portable result collections."""

__all__ = ["consolidate", "prepare_manifest"]


def __getattr__(name):
    if name in __all__:
        from . import consolidation

        return getattr(consolidation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
