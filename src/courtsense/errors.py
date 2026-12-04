"""Errors raised by the CourtSense prototype."""


class CourtSenseError(Exception):
    """Base class for expected prototype errors."""


class ValidationError(CourtSenseError):
    """Raised when required input metadata or array constraints are invalid."""


class PrivacyViolationError(CourtSenseError):
    """Raised when unblurred frames attempt to cross a downstream boundary."""


class CalibrationError(CourtSenseError):
    """Raised when multi-camera calibration data or geometry is invalid."""


class SynchronizationError(CourtSenseError):
    """Raised when multi-view temporal synchronization fails."""


class ReconstructionError(CourtSenseError):
    """Raised when 3D mesh or pose reconstruction fails."""
