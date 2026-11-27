"""Domain-specific exceptions for CARE-RAG."""


class CareRagDomainError(Exception):
    """Base exception for all domain invariant violations."""


class DomainValidationError(CareRagDomainError):
    """Raised when a domain entity or value object receives invalid values."""


class CalibrationError(CareRagDomainError):
    """Raised when conformal calibration fails due to insufficient or invalid data."""
