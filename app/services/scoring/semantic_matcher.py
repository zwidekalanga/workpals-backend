"""Semantic similarity matching using pgvector embeddings."""

import logging
from typing import Any

from app.core.embeddings import EmbeddingClient
from app.services.scoring.schemas import EvidenceItem

logger = logging.getLogger(__name__)


class SemanticMatchResult:
    def __init__(self, similarity_score: float, evidence: list[EvidenceItem]):
        self.similarity_score = similarity_score
        self.evidence = evidence


class SemanticMatcher:
    """Match JD requirement sections against CV chunks using embeddings."""

    def __init__(self, supabase: Any, embedding_client: EmbeddingClient):
        self._supabase = supabase
        self._embedding_client = embedding_client

    async def match(
        self,
        jd_sections: list[dict],
        pipeline_run_id: str,
        top_k: int = 3,
    ) -> SemanticMatchResult:
        """Find the most relevant CV chunks for each JD section.

        Queries the document_embeddings table for CV chunks that are
        semantically similar to each JD requirement section.
        """
        if not jd_sections:
            return SemanticMatchResult(similarity_score=0.0, evidence=[])

        # Filter to requirement/responsibility-type sections
        relevant_sections = [
            s
            for s in jd_sections
            if s.get("name", "").lower()
            in (
                "requirements",
                "responsibilities",
                "qualifications",
                "preferred qualifications",
                "what you'll do",
                "what we're looking for",
            )
        ]

        if not relevant_sections:
            relevant_sections = jd_sections[:3]

        all_similarities: list[float] = []
        evidence: list[EvidenceItem] = []

        for section in relevant_sections:
            section_text = section.get("content", "")
            if not section_text.strip():
                continue

            # Embed the JD section
            section_embedding = await self._embedding_client.embed(section_text[:2000])

            # Query for similar CV chunks via pgvector
            result = await self._supabase.rpc(
                "match_document_embeddings",
                {
                    "query_embedding": section_embedding,
                    "query_pipeline_run_id": pipeline_run_id,
                    "match_limit": top_k,
                    "similarity_threshold": 0.3,
                },
            ).execute()

            if not result.data:
                continue

            for match in result.data:
                similarity = match.get("similarity", 0.0)
                all_similarities.append(similarity)

                if similarity >= 0.5:
                    strength = "strong"
                elif similarity >= 0.35:
                    strength = "moderate"
                else:
                    strength = "weak"

                evidence.append(
                    EvidenceItem(
                        category="experience",
                        claim=f"CV content relevant to {section.get('name', 'requirement')} "
                        f"(similarity: {similarity:.2f})",
                        cv_excerpt=match.get("chunk_text", "")[:200],
                        jd_excerpt=section_text[:200],
                        strength=strength,
                        score_contribution=0.0,
                    )
                )

        avg_similarity = sum(all_similarities) / len(all_similarities) if all_similarities else 0.0
        # Scale 0-1 similarity to 0-100 score
        score = min(avg_similarity * 100 * 1.5, 100.0)

        logger.info(
            "Semantic match: avg_similarity=%.3f score=%.1f sections=%d",
            avg_similarity,
            score,
            len(relevant_sections),
        )

        return SemanticMatchResult(similarity_score=score, evidence=evidence)
