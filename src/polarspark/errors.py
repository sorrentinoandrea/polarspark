"""Correct-or-loud: every unimplemented or unimplementable surface raises here."""

from __future__ import annotations


class PolarsparkNotImplementedError(NotImplementedError):
    """A pyspark feature polarspark does not (yet) support.

    Raised eagerly at plan-build time, never after returning wrong data.
    """

    def __init__(self, feature: str, hint: str = ""):
        self.feature = feature
        msg = f"polarspark does not support: {feature}. See UNSUPPORTED.md."
        if hint:
            msg += f" Hint: {hint}"
        super().__init__(msg)


class PolarsparkCannotWorkError(PolarsparkNotImplementedError):
    """A construct that fundamentally cannot be mapped to polars (tracked in UNSUPPORTED.md)."""


def unsupported(feature: str, hint: str = ""):
    raise PolarsparkNotImplementedError(feature, hint)


def cannot_work(feature: str, hint: str = ""):
    raise PolarsparkCannotWorkError(feature, hint)


class AnalysisException(Exception):
    """Mirror of pyspark.errors.AnalysisException for except-clauses in user code."""
