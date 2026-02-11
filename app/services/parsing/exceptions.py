class ParsingError(Exception):
    """Base exception for all parsing errors."""


class UnsupportedFileTypeError(ParsingError):
    """Raised when the file type is not supported."""


class CorruptedFileError(ParsingError):
    """Raised when the file is corrupted or cannot be read."""


class PasswordProtectedError(ParsingError):
    """Raised when a PDF is password-protected."""


class EmptyFileError(ParsingError):
    """Raised when the file contains no extractable text."""
