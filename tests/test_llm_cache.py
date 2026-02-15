from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.cache import LLMCache


@pytest.fixture
def mock_embedding_client():
    client = MagicMock()
    client.embed = AsyncMock(return_value=[0.1] * 1536)
    return client


@pytest.fixture
def mock_supabase():
    """Mock Supabase client with chained query builder."""
    client = MagicMock()

    chain = MagicMock()
    chain.execute = AsyncMock(return_value=MagicMock(data=[]))
    chain.eq = MagicMock(return_value=chain)
    chain.select = MagicMock(return_value=chain)
    chain.insert = MagicMock(return_value=chain)
    chain.upsert = MagicMock(return_value=chain)
    client.table = MagicMock(return_value=chain)

    rpc_chain = MagicMock()
    rpc_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
    client.rpc = MagicMock(return_value=rpc_chain)

    return client


@pytest.fixture
def cache(mock_supabase, mock_embedding_client):
    return LLMCache(supabase=mock_supabase, embedding_client=mock_embedding_client)


class TestCacheGet:
    async def test_returns_none_on_cache_miss(self, cache):
        result = await cache.get("some text", "jd_normalization")
        assert result is None

    async def test_returns_response_on_exact_hash_match(self, cache, mock_supabase):
        # Configure exact match response
        chain = mock_supabase.table.return_value
        chain.execute = AsyncMock(
            return_value=MagicMock(
                data=[{"id": "cache-123", "response": {"summary": "Test summary"}}]
            )
        )

        result = await cache.get("some text", "jd_normalization")

        assert result == {"summary": "Test summary"}

    async def test_checks_exact_hash_before_vector_search(
        self, cache, mock_supabase, mock_embedding_client
    ):
        # Exact match found
        chain = mock_supabase.table.return_value
        chain.execute = AsyncMock(
            return_value=MagicMock(data=[{"id": "cache-123", "response": {"data": "cached"}}])
        )

        await cache.get("text", "jd_normalization")

        # Embedding should NOT be generated (exact match found first)
        mock_embedding_client.embed.assert_not_called()

    async def test_falls_back_to_similarity_search(
        self, cache, mock_supabase, mock_embedding_client
    ):
        # No exact match
        exact_chain = MagicMock()
        exact_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
        exact_chain.eq = MagicMock(return_value=exact_chain)
        exact_chain.select = MagicMock(return_value=exact_chain)

        mock_supabase.table = MagicMock(return_value=exact_chain)

        # Similarity search returns a hit
        rpc_chain = MagicMock()
        rpc_chain.execute = AsyncMock(
            return_value=MagicMock(
                data=[{"id": "cache-456", "response": {"data": "similar"}, "similarity": 0.97}]
            )
        )
        mock_supabase.rpc = MagicMock(return_value=rpc_chain)

        result = await cache.get("similar text", "jd_normalization")

        assert result == {"data": "similar"}
        mock_embedding_client.embed.assert_called_once()

    async def test_records_hit_on_match(self, cache, mock_supabase):
        chain = mock_supabase.table.return_value
        chain.execute = AsyncMock(
            return_value=MagicMock(data=[{"id": "cache-789", "response": {"data": "hit"}}])
        )

        rpc_chain = MagicMock()
        rpc_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
        mock_supabase.rpc = MagicMock(return_value=rpc_chain)

        await cache.get("text", "jd_normalization")

        # record_cache_hit should have been called
        mock_supabase.rpc.assert_called_with("record_cache_hit", {"cache_id": "cache-789"})

    async def test_does_not_raise_on_error(self, cache, mock_supabase):
        mock_supabase.table = MagicMock(side_effect=Exception("DB down"))

        # Should return None, not raise
        result = await cache.get("text", "jd_normalization")
        assert result is None


class TestCachePut:
    async def test_stores_with_upsert(self, cache, mock_supabase, mock_embedding_client):
        await cache.put(
            text="job description text",
            operation="jd_normalization",
            response={"summary": "Test"},
            model="google/gemini-2.5-pro",
        )

        mock_embedding_client.embed.assert_called_once()
        chain = mock_supabase.table.return_value
        chain.upsert.assert_called_once()

        upsert_data = chain.upsert.call_args[0][0]
        assert upsert_data["operation"] == "jd_normalization"
        assert upsert_data["response"] == {"summary": "Test"}
        assert upsert_data["model_id"] == "google/gemini-2.5-pro"
        assert len(upsert_data["embedding"]) == 1536
        assert upsert_data["request_hash"]  # non-empty hash

    async def test_does_not_raise_on_error(self, cache, mock_supabase):
        mock_supabase.table = MagicMock(side_effect=Exception("DB down"))

        # Should not raise
        await cache.put("text", "jd_normalization", {"data": "test"}, "model")


class TestCacheNormalization:
    async def test_same_text_produces_same_hash(self, cache):
        hash1 = cache._compute_hash(cache._normalize_text("Hello World"))
        hash2 = cache._compute_hash(cache._normalize_text("Hello World"))
        assert hash1 == hash2

    async def test_normalized_text_ignores_case_and_whitespace(self, cache):
        hash1 = cache._compute_hash(cache._normalize_text("  Hello   World  "))
        hash2 = cache._compute_hash(cache._normalize_text("hello world"))
        assert hash1 == hash2

    async def test_different_text_produces_different_hash(self, cache):
        hash1 = cache._compute_hash(cache._normalize_text("Python developer"))
        hash2 = cache._compute_hash(cache._normalize_text("Java developer"))
        assert hash1 != hash2
