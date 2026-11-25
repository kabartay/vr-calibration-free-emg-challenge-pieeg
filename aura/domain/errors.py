"""Exception hierarchy of the ``aura`` package.

Every error the package raises on purpose derives from :class:`AuraError`, so the command line can
report it as one readable line and exit non-zero, while genuine bugs still surface as tracebacks.

Classes:
    AuraError: Base class.
    ConfigError: An invalid setting (crop positions, weights, preset name, ...).
    DataError: Input files or arrays that break an expected invariant.
    NotFittedError: A model was asked to predict before it was fitted.
    RunError: A run folder is missing or inconsistent with another run.
"""

from __future__ import annotations


class AuraError(Exception):
    """Base class of every deliberate error in the package."""


class ConfigError(AuraError, ValueError):
    """An invalid configuration value."""


class DataError(AuraError, ValueError):
    """Input data that breaks an invariant the pipeline relies on."""


class NotFittedError(AuraError, RuntimeError):
    """``predict_proba`` was called before ``fit``."""


class RunError(AuraError, RuntimeError):
    """A run folder is missing files or does not match another run."""
