"""Document chunking and embedding storage for semantic matching."""

import logging
from typing import Any

from app.core.embeddings import EmbeddingClient

logger = logging.getLogger(__name__)


def chunk_text(text: str, max_tokens: int = 300, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks by word count.

    Uses word count as a proxy for tokens (roughly 1 word ≈ 1.3 tokens).
    """
    if not text.strip():
        return []

    words = text.split()
    if len(words) <= max_tokens:
        return [text.strip()]

    chunks: list[str] = []
    start = 0

    while start < len(words):
        end = start + max_tokens
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


async def store_embeddings(
    supabase: Any,
    embedding_client: EmbeddingClient,
    parsed_document_id: str,
    pipeline_run_id: str,
    text: str,
) -> int:
    """Chunk text, generate embeddings, and store in document_embeddings.

    Returns the number of chunks stored.
    """
    chunks = chunk_text(text)
    if not chunks:
        return 0

    embeddings = await embedding_client.embed_batch(chunks)

    rows = [
        {
            "parsed_document_id": parsed_document_id,
            "pipeline_run_id": pipeline_run_id,
            "chunk_text": chunk,
            "chunk_index": i,
            "embedding": embedding,
        }
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True))
    ]

    await supabase.table("document_embeddings").insert(rows).execute()

    logger.info(
        "Stored %d embeddings: doc=%s run=%s",
        len(rows),
        parsed_document_id,
        pipeline_run_id,
    )

    return len(rows)
