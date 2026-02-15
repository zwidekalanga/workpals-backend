"""Tests for Phase 5: Clarification Engine — question generation + fit assessment."""

import pytest

from app.services.insights.clarification_engine import ClarificationEngine
from app.services.scoring.schemas import MatchScores


@pytest.fixture
def engine():
    return ClarificationEngine()


# ── Question Generation ──────────────────────────────────


class TestQuestionGeneration:
    def test_generates_inference_question_from_experience_tech(self, engine):
        context = {
            "missing_skills": ["CI/CD"],
            "cv_experience": [
                {"company": "Docfox", "technologies": ["CircleCI", "Python"]},
            ],
            "skill_tiers": {"CI/CD": "core"},
            "inferred_skills": [
                {"skill": "CI/CD", "inferred_from": "CircleCI"},
            ],
        }
        result = engine.generate(context)
        assert len(result.questions) == 1
        q = result.questions[0]
        assert q.question_type == "inference"
        assert q.skill == "CI/CD"
        assert "CircleCI" in q.question_text
        assert "Docfox" in q.question_text

    def test_generates_direct_question_for_primary_skill(self, engine):
        context = {
            "missing_skills": ["Java"],
            "cv_experience": [],
            "skill_tiers": {"Java": "primary"},
            "inferred_skills": [],
        }
        result = engine.generate(context)
        assert len(result.questions) == 1
        q = result.questions[0]
        assert q.question_type == "direct"
        assert q.tier == "primary"
        assert "Java" in q.question_text

    def test_generates_learning_question_for_tooling(self, engine):
        context = {
            "missing_skills": ["Grafana"],
            "cv_experience": [],
            "skill_tiers": {"Grafana": "tooling"},
            "inferred_skills": [],
        }
        result = engine.generate(context)
        assert len(result.questions) == 1
        q = result.questions[0]
        assert q.question_type == "learning"
        assert q.tier == "tooling"

    def test_question_sort_order(self, engine):
        context = {
            "missing_skills": ["Grafana", "Java", "CI/CD"],
            "cv_experience": [
                {"company": "Acme", "technologies": ["Jenkins"]},
            ],
            "skill_tiers": {
                "Java": "primary",
                "CI/CD": "core",
                "Grafana": "tooling",
            },
            "inferred_skills": [
                {"skill": "CI/CD", "inferred_from": "Jenkins"},
            ],
        }
        result = engine.generate(context)
        assert len(result.questions) == 3
        # Inference first, then direct (primary), then learning
        assert result.questions[0].question_type == "inference"
        assert result.questions[1].question_type == "direct"
        assert result.questions[2].question_type == "learning"

    def test_limits_to_10_questions(self, engine):
        skills = [f"Skill_{i}" for i in range(20)]
        context = {
            "missing_skills": skills,
            "cv_experience": [],
            "skill_tiers": {},
            "inferred_skills": [],
        }
        result = engine.generate(context)
        assert len(result.questions) <= 10

    def test_proficiency_options_have_correct_weights(self, engine):
        context = {
            "missing_skills": ["Docker"],
            "cv_experience": [],
            "skill_tiers": {"Docker": "core"},
            "inferred_skills": [],
        }
        result = engine.generate(context)
        options = result.questions[0].options
        # First option should be highest weight, last should be 0.0
        assert options[0].score_weight == 1.0
        assert options[-1].score_weight == 0.0

    def test_no_questions_when_no_gaps(self, engine):
        context = {
            "missing_skills": [],
            "inferred_skill_names": set(),
            "cv_experience": [],
            "skill_tiers": {},
            "inferred_skills": [],
        }
        result = engine.generate(context)
        assert len(result.questions) == 0

    def test_direct_question_for_core_skill(self, engine):
        context = {
            "missing_skills": ["Kubernetes"],
            "cv_experience": [],
            "skill_tiers": {"Kubernetes": "core"},
            "inferred_skills": [],
        }
        result = engine.generate(context)
        assert len(result.questions) == 1
        assert result.questions[0].question_type == "direct"

    def test_supporting_skill_gets_learning_question(self, engine):
        context = {
            "missing_skills": ["Redis"],
            "cv_experience": [],
            "skill_tiers": {"Redis": "supporting"},
            "inferred_skills": [],
        }
        result = engine.generate(context)
        assert result.questions[0].question_type == "learning"


# ── Inferred Skill Questions ────────────────────────────


class TestInferredSkillQuestions:
    """Tests for generating questions about inferred (unverified) skills."""

    def test_generates_questions_for_inferred_skills(self, engine):
        """Inferred skills should produce inference-type questions even when
        they are not in missing_skills (because the scorer already credited them)."""
        context = {
            "missing_skills": [],
            "inferred_skill_names": {"FastAPI", "Kubernetes"},
            "cv_experience": [
                {"company": "Acme", "technologies": ["Python", "Docker"]},
            ],
            "skill_tiers": {"FastAPI": "core", "Kubernetes": "core"},
            "inferred_skills": [
                {"skill": "FastAPI", "inferred_from": "Python"},
                {"skill": "Kubernetes", "inferred_from": "Docker"},
            ],
        }
        result = engine.generate(context)
        assert len(result.questions) == 2
        skills_asked = {q.skill for q in result.questions}
        assert "FastAPI" in skills_asked
        assert "Kubernetes" in skills_asked
        for q in result.questions:
            assert q.question_type == "inference"

    def test_inferred_skills_not_duplicated_with_missing(self, engine):
        """If a skill is both missing and inferred, only one question is generated."""
        context = {
            "missing_skills": ["CI/CD"],
            "inferred_skill_names": {"CI/CD"},
            "cv_experience": [
                {"company": "Docfox", "technologies": ["Jenkins"]},
            ],
            "skill_tiers": {"CI/CD": "core"},
            "inferred_skills": [
                {"skill": "CI/CD", "inferred_from": "Jenkins"},
            ],
        }
        result = engine.generate(context)
        assert len(result.questions) == 1
        assert result.questions[0].skill == "CI/CD"

    def test_mixed_missing_and_inferred_skills(self, engine):
        """Both missing and inferred skills generate questions, sorted correctly."""
        context = {
            "missing_skills": ["GitLab"],
            "inferred_skill_names": {"FastAPI", "Kubernetes"},
            "cv_experience": [
                {"company": "Acme", "technologies": ["Python", "Docker"]},
            ],
            "skill_tiers": {
                "GitLab": "supporting",
                "FastAPI": "primary",
                "Kubernetes": "core",
            },
            "inferred_skills": [
                {"skill": "FastAPI", "inferred_from": "Python"},
                {"skill": "Kubernetes", "inferred_from": "Docker"},
            ],
        }
        result = engine.generate(context)
        assert len(result.questions) == 3
        # Inference questions first (FastAPI, Kubernetes), then learning (GitLab)
        types = [q.question_type for q in result.questions]
        assert types[0] == "inference"
        assert types[1] == "inference"
        assert types[2] == "learning"

    def test_inferred_only_no_missing(self, engine):
        """When all skills are inferred (none truly missing), still generates questions."""
        context = {
            "missing_skills": [],
            "inferred_skill_names": {"Docker", "REST"},
            "cv_experience": [],
            "skill_tiers": {"Docker": "core", "REST": "supporting"},
            "inferred_skills": [
                {"skill": "Docker", "inferred_from": "Docker Swarm"},
                {"skill": "REST", "inferred_from": "FastAPI"},
            ],
        }
        result = engine.generate(context)
        assert len(result.questions) == 2
        for q in result.questions:
            assert q.question_type == "inference"

    def test_inferred_without_inference_data_is_skipped(self, engine):
        """If a skill is in inferred_skill_names but has no inference_map entry, skip it."""
        context = {
            "missing_skills": [],
            "inferred_skill_names": {"OrphanSkill"},
            "cv_experience": [],
            "skill_tiers": {},
            "inferred_skills": [],  # No inference data for OrphanSkill
        }
        result = engine.generate(context)
        assert len(result.questions) == 0

    def test_inferred_skill_includes_company_context(self, engine):
        """Inference question mentions company where related tech was used."""
        context = {
            "missing_skills": [],
            "inferred_skill_names": {"Kubernetes"},
            "cv_experience": [
                {"company": "JUMO", "technologies": ["Docker", "Docker Swarm"]},
            ],
            "skill_tiers": {"Kubernetes": "primary"},
            "inferred_skills": [
                {"skill": "Kubernetes", "inferred_from": "Docker"},
            ],
        }
        result = engine.generate(context)
        assert len(result.questions) == 1
        q = result.questions[0]
        assert "JUMO" in q.question_text
        assert "Docker" in q.question_text
        assert q.tier == "primary"

    def test_respects_max_limit_with_inferred(self, engine):
        """Combined missing + inferred should still respect the 10-question limit."""
        missing = [f"Missing_{i}" for i in range(6)]
        inferred_names = {f"Inferred_{i}" for i in range(6)}
        inferred_data = [{"skill": f"Inferred_{i}", "inferred_from": f"Tech_{i}"} for i in range(6)]
        context = {
            "missing_skills": missing,
            "inferred_skill_names": inferred_names,
            "cv_experience": [],
            "skill_tiers": {},
            "inferred_skills": inferred_data,
        }
        result = engine.generate(context)
        assert len(result.questions) <= 10


# ── Fit Assessment ───────────────────────────────────────


class TestFitAssessment:
    def test_strong_fit(self, engine):
        scores = MatchScores(overall=80, skills=85, experience=75, seniority=80, industry=70)
        result = engine.generate_fit_assessment(
            scores=scores,
            confirmed_skills=["Python", "Docker", "SQL"],
            confirmed_gaps=[],
            partial_skills=["Kubernetes"],
            primary_matched=True,
        )
        assert result.tier == "strong_fit"
        assert "strong match" in result.summary.lower()

    def test_good_fit_with_gaps(self, engine):
        scores = MatchScores(overall=65, skills=60, experience=70, seniority=70, industry=55)
        result = engine.generate_fit_assessment(
            scores=scores,
            confirmed_skills=["Python", "SQL"],
            confirmed_gaps=["Docker", "Kubernetes", "Terraform"],
            partial_skills=[],
            primary_matched=True,
        )
        assert result.tier == "good_fit_with_gaps"
        assert len(result.recommendations) > 0

    def test_adjacent_fit(self, engine):
        scores = MatchScores(overall=45, skills=40, experience=50, seniority=50, industry=40)
        result = engine.generate_fit_assessment(
            scores=scores,
            confirmed_skills=["Python"],
            confirmed_gaps=["Java", "Spring", "Kafka"],
            partial_skills=["Docker"],
            primary_matched=False,
        )
        assert result.tier == "adjacent_fit"

    def test_weak_fit(self, engine):
        scores = MatchScores(overall=30, skills=20, experience=40, seniority=30, industry=25)
        result = engine.generate_fit_assessment(
            scores=scores,
            confirmed_skills=[],
            confirmed_gaps=["Java", "Spring", "Kafka", "Docker"],
            partial_skills=[],
            primary_matched=False,
        )
        assert result.tier == "weak_fit"
        assert "may not be the best match" in result.summary.lower()

    def test_fit_assessment_has_recommendations(self, engine):
        scores = MatchScores(overall=55, skills=50, experience=60, seniority=55, industry=50)
        result = engine.generate_fit_assessment(
            scores=scores,
            confirmed_skills=["Python"],
            confirmed_gaps=["Docker"],
            partial_skills=["Kubernetes"],
            primary_matched=True,
        )
        assert len(result.recommendations) >= 1

    def test_primary_matched_with_low_score_gives_adjacent(self, engine):
        """Primary matched but overall < 55 → adjacent_fit (not good_fit)."""
        scores = MatchScores(overall=42, skills=35, experience=50, seniority=40, industry=40)
        result = engine.generate_fit_assessment(
            scores=scores,
            confirmed_skills=["Java"],
            confirmed_gaps=["Spring", "Kafka", "Docker"],
            partial_skills=[],
            primary_matched=True,
        )
        assert result.tier == "adjacent_fit"

    def test_confirmed_skills_in_assessment(self, engine):
        scores = MatchScores(overall=75, skills=80, experience=70, seniority=75, industry=70)
        result = engine.generate_fit_assessment(
            scores=scores,
            confirmed_skills=["Python", "Docker"],
            confirmed_gaps=["Terraform"],
            partial_skills=["Kubernetes"],
            primary_matched=True,
        )
        assert "Python" in result.confirmed_skills
        assert "Docker" in result.confirmed_skills
        assert "Terraform" in result.confirmed_gaps
        assert "Kubernetes" in result.partial_skills
