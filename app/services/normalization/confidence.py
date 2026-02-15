from typing import ClassVar

from app.services.normalization.schemas import ConfidenceScores, DetectedSection, SkillEntry


class ConfidenceScorer:
    """Compute composite confidence scores for JD normalization output."""

    # Component weights for overall score
    WEIGHTS: ClassVar[dict[str, float]] = {
        "sections": 0.40,
        "skills": 0.25,
        "seniority": 0.20,
        "tone": 0.15,
    }

    def score(
        self,
        sections: list[DetectedSection],
        skills: list[SkillEntry],
        seniority_confidence: float,
        tone_confidence: float,
    ) -> ConfidenceScores:
        """Compute per-component and overall confidence scores."""
        section_score = self._score_sections(sections)
        skill_score = self._score_skills(skills)

        overall = (
            section_score * self.WEIGHTS["sections"]
            + skill_score * self.WEIGHTS["skills"]
            + seniority_confidence * self.WEIGHTS["seniority"]
            + tone_confidence * self.WEIGHTS["tone"]
        )

        return ConfidenceScores(
            overall=round(overall, 3),
            sections=round(section_score, 3),
            skills=round(skill_score, 3),
            seniority=round(seniority_confidence, 3),
            tone=round(tone_confidence, 3),
        )

    def needs_llm_fallback(self, scores: ConfidenceScores) -> dict[str, bool]:
        """Determine which components need LLM enhancement.

        Returns a dict of component → needs_llm.
        """
        return {
            "all": scores.overall < 0.55 or self._coverage_too_low(scores),
            "sections": scores.sections < 0.45,
            "skills": scores.skills < 0.30,
            "seniority": scores.seniority < 0.40,
            "full_reanalysis": scores.overall < 0.30,
        }

    def _score_sections(self, sections: list[DetectedSection]) -> float:
        """Score section detection quality."""
        if not sections:
            return 0.0

        # Key sections: responsibilities and requirements should both be present
        section_names = {s.name for s in sections}
        has_responsibilities = "responsibilities" in section_names
        has_requirements = "requirements" in section_names

        # Base score from average section confidence
        avg_confidence = sum(s.confidence for s in sections) / len(sections)

        # Bonus for having key sections
        completeness = 0.0
        if has_responsibilities:
            completeness += 0.25
        if has_requirements:
            completeness += 0.25
        if len(sections) >= 3:
            completeness += 0.15
        if len(sections) >= 5:
            completeness += 0.10

        return min(avg_confidence * 0.5 + completeness, 1.0)

    def _score_skills(self, skills: list[SkillEntry]) -> float:
        """Score skill extraction quality."""
        if not skills:
            return 0.0

        count = len(skills)
        # More skills = higher confidence (diminishing returns)
        if count >= 10:
            return 0.95
        if count >= 7:
            return 0.85
        if count >= 5:
            return 0.75
        if count >= 3:
            return 0.60
        if count >= 2:
            return 0.45
        return 0.25  # Only 1 skill

    def _coverage_too_low(self, scores: ConfidenceScores) -> bool:
        """Check if too many components have very low confidence."""
        low_count = sum(
            1
            for score in [scores.sections, scores.skills, scores.seniority, scores.tone]
            if score < 0.30
        )
        return low_count >= 3
