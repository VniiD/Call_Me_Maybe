"""Handled application errors."""


class CallMeMaybeError(Exception):
    """Base handled project error."""


class InputError(CallMeMaybeError):
    """Raised for missing or invalid input."""


class ModelError(CallMeMaybeError):
    """Raised for model or SDK failures."""


class DecodeError(CallMeMaybeError):
    """Raised when constrained decoding cannot continue."""
