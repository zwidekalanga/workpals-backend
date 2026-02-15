from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.embeddings import EmbeddingClient
from app.core.exceptions import EmbeddingError
from app.core.llm import Models


@pytest.fixture
def embedding_client():
    with patch("app.core.embeddings.AsyncOpenAI") as mock_cls:
        client = EmbeddingClient(api_key="test-key")
        client._mock_openai = mock_cls.return_value
        yield client


def _make_embedding_response(embeddings: list[list[float]]):
    """Build a mock embeddings response."""
    data = []
    for i, emb in enumerate(embeddings):
        item = MagicMock()
        item.embedding = emb
        item.index = i
        data.append(item)

    response = MagicMock()
    response.data = data
    return response


class TestEmbeddingClientInit:
    def test_creates_openai_client_with_openrouter_base_url(self):
        with patch("app.core.embeddings.AsyncOpenAI") as mock_cls:
            client = EmbeddingClient(api_key="sk-test-123")
            mock_cls.assert_called_once_with(
                base_url="https://openrouter.ai/api/v1",
                api_key="sk-test-123",
                default_headers={
                    "HTTP-Referer": "https://workpals.app",
                    "X-Title": "Workpals",
                },
            )
            assert client.model == Models.EMBEDDING


class TestEmbed:
    async def test_sends_correct_model_and_input(self, embedding_client):
        fake_embedding = [0.1] * 1536
        mock_create = AsyncMock(return_value=_make_embedding_response([fake_embedding]))
        embedding_client._mock_openai.embeddings.create = mock_create

        await embedding_client.embed("Hello world")

        mock_create.assert_called_once_with(
            model=Models.EMBEDDING,
            input="Hello world",
        )

    async def test_returns_list_of_floats(self, embedding_client):
        fake_embedding = [float(i) / 1536 for i in range(1536)]
        mock_create = AsyncMock(return_value=_make_embedding_response([fake_embedding]))
        embedding_client._mock_openai.embeddings.create = mock_create

        result = await embedding_client.embed("test text")

        assert len(result) == 1536
        assert all(isinstance(x, float) for x in result)
        assert result == fake_embedding

    async def test_raises_embedding_error_on_rate_limit(self, embedding_client):
        from openai import RateLimitError

        error = RateLimitError(
            message="Rate limit exceeded",
            response=MagicMock(status_code=429, headers={}),
            body=None,
        )
        mock_create = AsyncMock(side_effect=error)
        embedding_client._mock_openai.embeddings.create = mock_create

        with pytest.raises(EmbeddingError):
            await embedding_client.embed("test")

    async def test_raises_embedding_error_on_api_error(self, embedding_client):
        from openai import APIError

        error = APIError(
            message="Server error",
            request=MagicMock(),
            body=None,
        )
        mock_create = AsyncMock(side_effect=error)
        embedding_client._mock_openai.embeddings.create = mock_create

        with pytest.raises(EmbeddingError):
            await embedding_client.embed("test")


class TestEmbedBatch:
    async def test_handles_multiple_texts(self, embedding_client):
        embeddings = [[0.1] * 1536, [0.2] * 1536, [0.3] * 1536]
        mock_create = AsyncMock(return_value=_make_embedding_response(embeddings))
        embedding_client._mock_openai.embeddings.create = mock_create

        result = await embedding_client.embed_batch(["text1", "text2", "text3"])

        assert len(result) == 3
        assert result[0] == [0.1] * 1536
        assert result[1] == [0.2] * 1536
        assert result[2] == [0.3] * 1536

        mock_create.assert_called_once_with(
            model=Models.EMBEDDING,
            input=["text1", "text2", "text3"],
        )

    async def test_returns_empty_for_empty_input(self, embedding_client):
        result = await embedding_client.embed_batch([])
        assert result == []

    async def test_maintains_order_even_if_response_unordered(self, embedding_client):
        # Simulate out-of-order response
        item0 = MagicMock()
        item0.embedding = [0.1] * 1536
        item0.index = 0
        item1 = MagicMock()
        item1.embedding = [0.2] * 1536
        item1.index = 1

        response = MagicMock()
        response.data = [item1, item0]  # reversed order

        mock_create = AsyncMock(return_value=response)
        embedding_client._mock_openai.embeddings.create = mock_create

        result = await embedding_client.embed_batch(["first", "second"])

        assert result[0] == [0.1] * 1536  # index 0 first
        assert result[1] == [0.2] * 1536  # index 1 second

    async def test_raises_embedding_error_on_api_error(self, embedding_client):
        from openai import APIError

        error = APIError(
            message="Server error",
            request=MagicMock(),
            body=None,
        )
        mock_create = AsyncMock(side_effect=error)
        embedding_client._mock_openai.embeddings.create = mock_create

        with pytest.raises(EmbeddingError):
            await embedding_client.embed_batch(["test"])
