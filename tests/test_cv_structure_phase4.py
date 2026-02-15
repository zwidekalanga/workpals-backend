"""Tests for Phase 4: CV structure schema additions — BulletFraming, CVTone, backward compat."""

from app.services.cv_structure.schemas import (
    BulletFraming,
    CVTone,
    ExperienceEntry,
    ParsedCV,
)


class TestBulletFraming:
    def test_bullet_framing_parsed(self):
        entry = ExperienceEntry(
            job_title="Engineer",
            company="Acme",
            description=["Built APIs", "Led team"],
            bullet_framing=[
                BulletFraming(category="impact", has_metric=True, metric_value="60%"),
                BulletFraming(category="leadership"),
            ],
        )
        assert len(entry.bullet_framing) == 2
        assert entry.bullet_framing[0].category == "impact"
        assert entry.bullet_framing[0].has_metric is True
        assert entry.bullet_framing[0].metric_value == "60%"
        assert entry.bullet_framing[1].category == "leadership"
        assert entry.bullet_framing[1].has_metric is False

    def test_bullet_framing_defaults_to_none(self):
        entry = ExperienceEntry(
            job_title="Engineer",
            company="Acme",
            description=["Built APIs"],
        )
        assert entry.bullet_framing is None

    def test_backward_compat_no_framing_in_dict(self):
        """Old data without bullet_framing or cv_tone should still parse."""
        data = {
            "contact": {"name": "John Doe"},
            "experience": [
                {
                    "job_title": "Engineer",
                    "company": "Acme",
                    "description": ["Built APIs"],
                }
            ],
            "skills": [],
            "seniority": {"inferred_level": "mid", "confidence": 0.8},
        }
        cv = ParsedCV(**data)
        assert cv.experience[0].bullet_framing is None
        assert cv.cv_tone is None


class TestCVTone:
    def test_cv_tone_parsed(self):
        data = {
            "contact": {"name": "John Doe"},
            "seniority": {"inferred_level": "mid", "confidence": 0.8},
            "cv_tone": "technical_impact",
        }
        cv = ParsedCV(**data)
        assert cv.cv_tone == CVTone.technical_impact

    def test_cv_tone_defaults_to_none(self):
        data = {
            "contact": {"name": "John Doe"},
            "seniority": {"inferred_level": "mid", "confidence": 0.8},
        }
        cv = ParsedCV(**data)
        assert cv.cv_tone is None

    def test_all_tone_values_valid(self):
        for tone in CVTone:
            data = {
                "contact": {"name": "Test"},
                "seniority": {"inferred_level": "mid", "confidence": 0.8},
                "cv_tone": tone.value,
            }
            cv = ParsedCV(**data)
            assert cv.cv_tone == tone
