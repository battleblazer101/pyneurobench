"""Custom exceptions for the SVHN investigation project."""


class SVHNError(Exception):
    """Base exception for all SVHN application errors."""


class DatasetError(SVHNError):
    """Base exception for dataset-related errors."""


class DatasetNotFoundError(DatasetError):
    """Raised when the requested dataset file cannot be found."""


class DatasetStructureError(DatasetError):
    """Raised when the dataset has an unexpected structure."""


class DatasetValidationError(DatasetError):
    """Raised when dataset contents fail validation."""
