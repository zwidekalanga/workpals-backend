import pytest

from app.services.scoring.schemas import EvidenceItem
from app.services.scoring.scorer import DEFAULT_WEIGHTS, WeightedScorer


@pytest.fixture
def scorer():
    return WeightedScorer()


def _make_evidence(category: str, strength: str = "strong") -> EvidenceItem:
    return EvidenceItem(
        category=category,
        claim="Test claim",
        cv_excerpt="CV excerpt",
        jd_excerpt="JD excerpt",
        strength=strength,
        score_contribution=0.0,
    )


class TestWeightedScorer:
    def test_perfect_scores(self, scorer):
        result = scorer.aggregate(
            skills_score=100.0,
            experience_score=100.0,
            seniority_score=100.0,
            industry_score=100.0,
            evidence=[],
        )

        assert result.overall == 100.0
        assert result.skills == 100.0
        assert result.experience == 100.0
        assert result.seniority == 100.0
        assert result.industry == 100.0

    def test_zero_scores(self, scorer):
        result = scorer.aggregate(
            skills_score=0.0,
            experience_score=0.0,
            seniority_score=0.0,
            industry_score=0.0,
            evidence=[],
        )

        assert result.overall == 0.0

    def test_weighted_average(self, scorer):
        # Skills=80 * 0.40 = 32
        # Experience=60 * 0.25 = 15
        # Seniority=100 * 0.20 = 20
        # Industry=40 * 0.15 = 6
        # Total = 73
        result = scorer.aggregate(
            skills_score=80.0,
            experience_score=60.0,
            seniority_score=100.0,
            industry_score=40.0,
            evidence=[],
        )

        assert result.overall == 73.0

    def test_default_weights_sum_to_one(self):
        total = sum(DEFAULT_WEIGHTS.values())
        assert total == pytest.approx(1.0)

    def test_custom_weights(self):
        scorer = WeightedScorer(
            weights={
                "skills": 0.50,
                "experience": 0.20,
                "seniority": 0.20,
                "industry": 0.10,
            }
        )

        result = scorer.aggregate(
            skills_score=100.0,
            experience_score=0.0,
            seniority_score=0.0,
            industry_score=0.0,
            evidence=[],
        )

        assert result.overall == 50.0

    def test_score_clamped_to_100(self, scorer):
        result = scorer.aggregate(
            skills_score=150.0,  # Over 100
            experience_score=150.0,
            seniority_score=150.0,
            industry_score=150.0,
            evidence=[],
        )

        assert result.overall == 100.0

    def test_score_clamped_to_0(self, scorer):
        result = scorer.aggregate(
            skills_score=-10.0,
            experience_score=-10.0,
            seniority_score=-10.0,
            industry_score=-10.0,
            evidence=[],
        )

        assert result.overall == 0.0

    def test_evidence_score_contribution(self, scorer):
        evidence = [
            _make_evidence("skills", "strong"),
            _make_evidence("skills", "moderate"),
            _make_evidence("experience", "weak"),
        ]

        scorer.aggregate(
            skills_score=80.0,
            experience_score=60.0,
            seniority_score=70.0,
            industry_score=50.0,
            evidence=evidence,
        )

        # Strong skill evidence: 0.40 * 100 * 0.3 = 12.0
        assert evidence[0].score_contribution == 12.0
        # Moderate skill evidence: 0.40 * 100 * 0.15 = 6.0
        assert evidence[1].score_contribution == 6.0
        # Weak experience evidence: 0.25 * 100 * -0.1 = -2.5
        assert evidence[2].score_contribution == -2.5

    def test_rounds_to_two_decimals(self, scorer):
        result = scorer.aggregate(
            skills_score=33.333,
            experience_score=66.667,
            seniority_score=50.0,
            industry_score=75.0,
            evidence=[],
        )

        # Check that individual scores are rounded
        assert result.skills == 33.33
        assert result.experience == 66.67
