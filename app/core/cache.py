"""Semantic LLM response cache backed by pgvector.

Cache operations are non-critical — they should never fail the pipeline.
All public methods catch exceptions and return graceful defaults.
"""

import hashlib
import logging
from typing import Any

from app.core.embeddings import EmbeddingClient

logger = logging.getLogger(__name__)


class LLMCache:
    """Semantic LLM response cache using pgvector similarity search."""

    def __init__(self, supabase: Any, embedding_client: EmbeddingClient):
        self._supabase = supabase
        self._embedding_client = embedding_client

    async def get(self, text: str, operation: str, threshold: float = 0.95) -> dict | None:
        """Search for a cached response by semantic similarity.

        1. Check exact hash match first (free, fast)
        2. If no exact match, generate embedding and search by cosine similarity
        3. If hit, increment hit_count

        Returns cached response dict or None on miss.
        """
        try:
            normalized = self._normalize_text(text)
            request_hash = self._compute_hash(normalized)

            # Step 1: Exact hash match
            exact = await self._exact_match(request_hash, operation)
            if exact:
                await self._record_hit(exact["id"])
                logger.info("Cache exact hit: operation=%s hash=%s", operation, request_hash[:16])
                return exact["response"]

            # Step 2: Semantic similarity search via RPC
            embedding = await self._embedding_client.embed(normalized)
            similar = await self._similarity_search(embedding, operation, threshold)
            if similar:
                await self._record_hit(similar["id"])
                logger.info(
                    "Cache semantic hit: operation=%s similarity=%.4f",
                    operation,
                    similar["similarity"],
                )
                return similar["response"]

            return None

        except Exception:
            logger.warning("Cache get failed, proceeding without cache", exc_info=True)
            return None

    async def put(self, text: str, operation: str, response: dict, model: str) -> None:
        """Store a response with its embedding in the cache.

        Uses upsert on request_hash to handle duplicate texts.
        """
        try:
            normalized = self._normalize_text(text)
            request_hash = self._compute_hash(normalized)
            embedding = await self._embedding_client.embed(normalized)

            await (
                self._supabase.table("llm_cache")
                .upsert(
                    {
                        "request_hash": request_hash,
                        "embedding": embedding,
                        "operation": operation,
                        "response": response,
                        "model_id": model,
                    },
                    on_conflict="request_hash",
                )
                .execute()
            )

            logger.info("Cache put: operation=%s hash=%s", operation, request_hash[:16])

        except Exception:
            logger.warning("Cache put failed, continuing without caching", exc_info=True)

    async def _exact_match(self, request_hash: str, operation: str) -> dict | None:
        """Check for an exact hash match."""
        result = await (
            self._supabase.table("llm_cache")
            .select("id, response")
            .eq("request_hash", request_hash)
            .eq("operation", operation)
            .execute()
        )
        if result.data:
            return result.data[0]
        return None

    async def _similarity_search(
        self, embedding: list[float], operation: str, threshold: float
    ) -> dict | None:
        """Search for similar cached entries using the match_llm_cache RPC."""
        result = await self._supabase.rpc(
            "match_llm_cache",
            {
                "query_embedding": embedding,
                "query_operation": operation,
                "similarity_threshold": threshold,
                "match_limit": 1,
            },
        ).execute()

        if result.data:
            return result.data[0]
        return None

    async def _record_hit(self, cache_id: str) -> None:
        """Increment the hit counter for a cache entry."""
        try:
            await self._supabase.rpc("record_cache_hit", {"cache_id": cache_id}).execute()
        except Exception:
            logger.warning("Failed to record cache hit for %s", cache_id)

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Normalize text for consistent hashing and embedding."""
        return " ".join(text.lower().split())

    @staticmethod
    def _compute_hash(text: str) -> str:
        """Compute SHA-256 hash of the normalized text."""
        return hashlib.sha256(text.encode()).hexdigest()
