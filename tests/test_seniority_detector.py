import pytest

from app.services.normalization.seniority_detector import SeniorityDetector


@pytest.fixture
def detector():
    return SeniorityDetector()


class TestTitleKeywords:
    def test_intern_in_title(self, detector):
        text = "Software Engineering Intern - Summer 2026"
        level, _confidence = detector.detect(text)
        assert level == "intern"

    def test_junior_in_title(self, detector):
        text = "Junior Software Developer at TechCorp"
        level, _ = detector.detect(text)
        assert level == "junior"

    def test_senior_in_title(self, detector):
        text = "Senior Backend Engineer\nWe need an experienced developer."
        level, _ = detector.detect(text)
        assert level == "senior"

    def test_lead_in_title(self, detector):
        text = "Tech Lead - Platform Team\nLead a team of 5 engineers."
        level, _ = detector.detect(text)
        assert level == "lead"

    def test_vp_in_title(self, detector):
        text = "VP of Engineering\nOversee the engineering division."
        level, _ = detector.detect(text)
        assert level == "vp"


class TestYearsOfExperience:
    def test_5_plus_years(self, detector):
        text = "Requirements: 5+ years of backend development experience"
        level, _ = detector.detect(text)
        assert level == "senior"

    def test_3_to_5_years(self, detector):
        text = "Requirements: 3-5 years of Python experience"
        level, _ = detector.detect(text)
        assert level in ("mid", "senior")

    def test_10_plus_years(self, detector):
        text = "Minimum of 10 years of software engineering experience"
        level, _ = detector.detect(text)
        assert level in ("staff", "principal")

    def test_1_year(self, detector):
        text = "At least 1 year of professional experience"
        level, _ = detector.detect(text)
        assert level in ("junior", "mid")


class TestResponsibilityScope:
    def test_mentor_signals_senior(self, detector):
        text = "You will mentor developers, make technical decisions, and architect systems."
        level, _ = detector.detect(text)
        assert level in ("senior", "lead", "staff")

    def test_manage_team_signals_manager(self, detector):
        text = "Manage a team of engineers, conduct performance reviews and hiring."
        level, _ = detector.detect(text)
        assert level in ("manager", "lead")


class TestConfidence:
    def test_confidence_in_valid_range(self, detector):
        texts = [
            "Intern position",
            "5+ years experience",
            "Some generic text about software",
        ]
        for text in texts:
            _, confidence = detector.detect(text)
            assert 0.0 <= confidence <= 1.0

    def test_multiple_signals_boost_confidence(self, detector):
        # Title + years should give higher confidence
        rich_text = "Senior Software Engineer\nRequires 5+ years of experience."
        sparse_text = "A software position"
        _, rich_conf = detector.detect(rich_text)
        _, sparse_conf = detector.detect(sparse_text)
        assert rich_conf > sparse_conf


class TestEdgeCases:
    def test_empty_text(self, detector):
        level, confidence = detector.detect("")
        assert level == "mid"
        assert confidence == 0.2

    def test_returns_valid_level(self, detector):
        from app.services.normalization.seniority_detector import SENIORITY_LEVELS

        level, _ = detector.detect("Some job description")
        assert level in SENIORITY_LEVELS
