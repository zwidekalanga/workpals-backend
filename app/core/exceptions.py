class LLMError(Exception):
    """Base exception for LLM-related errors."""

    def __init__(self, message: str, status_code: int | None = None):
        self.status_code = status_code
        super().__init__(message)


class LLMRateLimitError(LLMError):
    """Raised when the LLM provider returns a 429 rate limit response."""

    def __init__(self, message: str = "Rate limit exceeded"):
        super().__init__(message, status_code=429)


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""
