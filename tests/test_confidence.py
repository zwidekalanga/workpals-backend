import pytest

from app.services.normalization.confidence import ConfidenceScorer
from app.services.normalization.schemas import DetectedSection, SkillEntry


@pytest.fixture
def scorer():
    return ConfidenceScorer()


def _make_sections(*names: str, confidence: float = 0.90) -> list[DetectedSection]:
    return [
        DetectedSection(
            name=name,
            content=f"Content for {name}",
            confidence=confidence,
            detection_method="rule_based",
        )
        for name in names
    ]


def _make_skills(count: int) -> list[SkillEntry]:
    skill_names = [
        "Python",
        "JavaScript",
        "React",
        "PostgreSQL",
        "Docker",
        "AWS",
        "TypeScript",
        "Redis",
        "Kubernetes",
        "FastAPI",
    ]
    return [
        SkillEntry(
            name=skill_names[i % len(skill_names)],
            category="programming_language",
            required=True,
            source_section="requirements",
        )
        for i in range(count)
    ]


class TestScoring:
    def test_high_confidence_all_components(self, scorer):
        sections = _make_sections(
            "responsibilities", "requirements", "preferred", "benefits", "about_company"
        )
        skills = _make_skills(10)

        scores = scorer.score(sections, skills, seniority_confidence=0.85, tone_confidence=0.80)

        assert scores.overall > 0.75
        assert scores.sections > 0.70
        assert scores.skills >= 0.90
        assert scores.seniority == 0.85
        assert scores.tone == 0.80

    def test_low_confidence_when_no_sections(self, scorer):
        scores = scorer.score([], _make_skills(5), seniority_confidence=0.5, tone_confidence=0.5)
        assert scores.sections == 0.0
        assert scores.overall < 0.6

    def test_low_confidence_when_no_skills(self, scorer):
        sections = _make_sections("responsibilities", "requirements")
        scores = scorer.score(sections, [], seniority_confidence=0.5, tone_confidence=0.5)
        assert scores.skills == 0.0

    def test_scores_in_valid_range(self, scorer):
        sections = _make_sections("responsibilities")
        skills = _make_skills(3)
        scores = scorer.score(sections, skills, seniority_confidence=0.5, tone_confidence=0.5)

        assert 0.0 <= scores.overall <= 1.0
        assert 0.0 <= scores.sections <= 1.0
        assert 0.0 <= scores.skills <= 1.0
        assert 0.0 <= scores.seniority <= 1.0
        assert 0.0 <= scores.tone <= 1.0

    def test_more_skills_means_higher_score(self, scorer):
        sections = _make_sections("responsibilities", "requirements")
        few_skills = _make_skills(2)
        many_skills = _make_skills(10)

        scores_few = scorer.score(
            sections, few_skills, seniority_confidence=0.5, tone_confidence=0.5
        )
        scores_many = scorer.score(
            sections, many_skills, seniority_confidence=0.5, tone_confidence=0.5
        )

        assert scores_many.skills > scores_few.skills


class TestNeedsLLMFallback:
    def test_high_confidence_no_llm_needed(self, scorer):
        sections = _make_sections(
            "responsibilities", "requirements", "preferred", "benefits", "about_company"
        )
        skills = _make_skills(10)
        scores = scorer.score(sections, skills, seniority_confidence=0.85, tone_confidence=0.80)

        needs = scorer.needs_llm_fallback(scores)
        assert needs["all"] is False
        assert needs["sections"] is False
        assert needs["skills"] is False
        assert needs["seniority"] is False

    def test_low_overall_triggers_all(self, scorer):
        scores = scorer.score([], [], seniority_confidence=0.2, tone_confidence=0.2)

        needs = scorer.needs_llm_fallback(scores)
        assert needs["all"] is True

    def test_low_section_confidence_triggers_sections(self, scorer):
        sections = _make_sections("responsibilities", confidence=0.35)
        skills = _make_skills(5)
        scores = scorer.score(sections, skills, seniority_confidence=0.8, tone_confidence=0.8)

        needs = scorer.needs_llm_fallback(scores)
        assert needs["sections"] is True

    def test_low_seniority_triggers_seniority(self, scorer):
        sections = _make_sections("responsibilities", "requirements")
        skills = _make_skills(5)
        scores = scorer.score(sections, skills, seniority_confidence=0.30, tone_confidence=0.8)

        needs = scorer.needs_llm_fallback(scores)
        assert needs["seniority"] is True

    def test_zero_skills_triggers_skills(self, scorer):
        sections = _make_sections("responsibilities", "requirements")
        scores = scorer.score(sections, [], seniority_confidence=0.8, tone_confidence=0.8)

        needs = scorer.needs_llm_fallback(scores)
        assert needs["skills"] is True

    def test_full_reanalysis_on_very_low_overall(self, scorer):
        scores = scorer.score([], [], seniority_confidence=0.1, tone_confidence=0.1)

        needs = scorer.needs_llm_fallback(scores)
        assert needs["full_reanalysis"] is True
