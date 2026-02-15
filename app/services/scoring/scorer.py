"""Weighted score aggregation from sub-matchers."""

import logging

from app.services.scoring.schemas import EvidenceItem, MatchScores

logger = logging.getLogger(__name__)

# Default weights for each scoring dimension
DEFAULT_WEIGHTS = {
    "skills": 0.40,
    "experience": 0.25,
    "seniority": 0.20,
    "industry": 0.15,
}


class WeightedScorer:
    """Aggregate sub-scores into a final weighted score."""

    def __init__(self, weights: dict[str, float] | None = None):
        self._weights = weights or DEFAULT_WEIGHTS

    def aggregate(
        self,
        skills_score: float,
        experience_score: float,
        seniority_score: float,
        industry_score: float,
        evidence: list[EvidenceItem],
    ) -> MatchScores:
        """Compute weighted overall score and assign score contributions to evidence."""
        overall = (
            skills_score * self._weights["skills"]
            + experience_score * self._weights["experience"]
            + seniority_score * self._weights["seniority"]
            + industry_score * self._weights["industry"]
        )
        overall = round(min(max(overall, 0.0), 100.0), 2)

        # Assign score_contribution to each evidence item based on its category weight
        for item in evidence:
            weight = self._weights.get(item.category, 0.0)
            if item.strength == "strong":
                item.score_contribution = round(weight * 100 * 0.3, 2)
            elif item.strength == "moderate":
                item.score_contribution = round(weight * 100 * 0.15, 2)
            else:
                item.score_contribution = round(weight * 100 * -0.1, 2)

        logger.info(
            "Weighted score: overall=%.1f skills=%.1f experience=%.1f seniority=%.1f industry=%.1f",
            overall,
            skills_score,
            experience_score,
            seniority_score,
            industry_score,
        )

        return MatchScores(
            overall=overall,
            skills=round(min(max(skills_score, 0.0), 100.0), 2),
            experience=round(min(max(experience_score, 0.0), 100.0), 2),
            seniority=round(min(max(seniority_score, 0.0), 100.0), 2),
            industry=round(min(max(industry_score, 0.0), 100.0), 2),
        )
