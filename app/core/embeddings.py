import logging

from openai import APIError, AsyncOpenAI, RateLimitError

from app.core.exceptions import EmbeddingError
from app.core.llm import Models

logger = logging.getLogger(__name__)


class EmbeddingClient:
    """Generate embeddings via OpenRouter for cache similarity search."""

    def __init__(self, api_key: str):
        self.client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            default_headers={
                "HTTP-Referer": "https://workpals.app",
                "X-Title": "Workpals",
            },
        )
        self.model = Models.EMBEDDING

    async def embed(self, text: str) -> list[float]:
        """Generate a 1536-dim embedding for the given text.

        Raises:
            EmbeddingError: On API errors.
        """
        try:
            response = await self.client.embeddings.create(
                model=self.model,
                input=text,
            )
        except (RateLimitError, APIError) as e:
            raise EmbeddingError(str(e)) from e

        return response.data[0].embedding

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Batch embedding generation.

        Raises:
            EmbeddingError: On API errors.
        """
        if not texts:
            return []

        try:
            response = await self.client.embeddings.create(
                model=self.model,
                input=texts,
            )
        except (RateLimitError, APIError) as e:
            raise EmbeddingError(str(e)) from e

        # Sort by index to maintain input order
        sorted_data = sorted(response.data, key=lambda x: x.index)
        return [item.embedding for item in sorted_data]
