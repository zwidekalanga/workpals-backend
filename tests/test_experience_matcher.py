import pytest

from app.services.cv_structure.schemas import (
    BulletFraming,
    ContactInfo,
    ExperienceEntry,
    ExtractedSkill,
    ParsedCV,
    SeniorityLevel,
    SenioritySignals,
    SkillCategory,
)
from app.services.scoring.experience_matcher import ExperienceMatcher, _detect_role_type


@pytest.fixture
def matcher():
    return ExperienceMatcher()


def _make_cv(
    level: str = "senior",
    years: int | None = 7,
    experience: list[ExperienceEntry] | None = None,
) -> ParsedCV:
    return ParsedCV(
        contact=ContactInfo(name="Test User"),
        experience=experience or [],
        skills=[ExtractedSkill(name="Python", category=SkillCategory.programming_language)],
        seniority=SenioritySignals(
            inferred_level=SeniorityLevel(level),
            confidence=0.9,
            total_years_experience=years,
        ),
    )


def _make_jd_sections(content: str = "We build fintech solutions.") -> list[dict]:
    return [{"name": "about", "content": content}]


class TestSeniorityScoring:
    def test_exact_match(self, matcher):
        cv = _make_cv(level="senior", years=7)
        result = matcher.match(cv, "senior", _make_jd_sections())

        assert result.seniority_score >= 90.0
        seniority_evidence = [e for e in result.evidence if e.category == "seniority"]
        assert len(seniority_evidence) == 1
        assert seniority_evidence[0].strength == "strong"

    def test_slightly_overqualified(self, matcher):
        cv = _make_cv(level="staff", years=10)
        result = matcher.match(cv, "senior", _make_jd_sections())

        assert result.seniority_score >= 80.0

    def test_slightly_underleveled(self, matcher):
        cv = _make_cv(level="mid", years=4)
        result = matcher.match(cv, "senior", _make_jd_sections())

        assert result.seniority_score <= 80.0
        assert result.seniority_score >= 50.0

    def test_significantly_underleveled(self, matcher):
        cv = _make_cv(level="junior", years=1)
        result = matcher.match(cv, "senior", _make_jd_sections())

        assert result.seniority_score <= 60.0

    def test_years_experience_boosts_score(self, matcher):
        cv_in_range = _make_cv(level="senior", years=7)
        cv_below_range = _make_cv(level="senior", years=2)

        result_in = matcher.match(cv_in_range, "senior", _make_jd_sections())
        result_below = matcher.match(cv_below_range, "senior", _make_jd_sections())

        assert result_in.seniority_score > result_below.seniority_score

    def test_no_years_experience(self, matcher):
        cv = _make_cv(level="senior", years=None)
        result = matcher.match(cv, "senior", _make_jd_sections())

        # Should still work without years data
        assert result.seniority_score >= 90.0

    def test_normalizes_entry_level(self, matcher):
        cv = _make_cv(level="junior", years=1)
        result = matcher.match(cv, "entry-level", _make_jd_sections())

        assert result.seniority_score >= 90.0


class TestIndustryScoring:
    def test_industry_overlap(self, matcher):
        cv = _make_cv(
            experience=[
                ExperienceEntry(
                    job_title="Software Engineer",
                    company="FinTech Corp",
                    description=["Built fintech payment solutions"],
                    technologies=["Python", "PostgreSQL"],
                ),
            ],
        )
        result = matcher.match(cv, "senior", _make_jd_sections("We are a fintech company."))

        assert result.industry_score > 50.0

    def test_no_industry_overlap(self, matcher):
        cv = _make_cv(
            experience=[
                ExperienceEntry(
                    job_title="Software Engineer",
                    company="Gaming Inc",
                    description=["Built gaming platform features"],
                    technologies=["Unity", "C#"],
                ),
            ],
        )
        result = matcher.match(cv, "senior", _make_jd_sections("We are a healthcare company."))

        assert result.industry_score <= 50.0

    def test_no_experience_data(self, matcher):
        cv = _make_cv(experience=[])
        result = matcher.match(cv, "senior", _make_jd_sections())

        # Should return neutral score
        assert result.industry_score == 50.0

    def test_no_industry_keywords_in_jd(self, matcher):
        cv = _make_cv(
            experience=[
                ExperienceEntry(
                    job_title="Engineer",
                    company="Acme",
                    description=["Built stuff"],
                ),
            ],
        )
        result = matcher.match(cv, "senior", _make_jd_sections("We build great products."))

        # Neutral when can't determine industry
        assert result.industry_score == 60.0


# ── Phase 4: Framing Alignment Tests ─────────────────────


def _make_framing(category: str, has_metric: bool = False) -> BulletFraming:
    return BulletFraming(category=category, has_metric=has_metric)


class TestRoleTypeDetection:
    def test_ic_role(self):
        assert _detect_role_type("Senior Backend Engineer") == "ic"

    def test_manager_role(self):
        assert _detect_role_type("Engineering Manager") == "manager"

    def test_director_role(self):
        assert _detect_role_type("Director of Engineering") == "manager"

    def test_team_lead_role(self):
        assert _detect_role_type("Team Lead - Platform") == "manager"

    def test_startup_role_from_title(self):
        assert _detect_role_type("Founding Engineer") == "startup"

    def test_startup_role_from_context(self):
        assert _detect_role_type("Software Engineer", "Join our early-stage startup") == "startup"

    def test_default_is_ic(self):
        assert _detect_role_type("Software Developer") == "ic"


class TestFramingAlignment:
    def test_ic_impact_scores_high(self, matcher):
        cv = _make_cv(
            experience=[
                ExperienceEntry(
                    job_title="Software Engineer",
                    company="Acme",
                    description=[
                        "Reduced API latency by 60% via caching",
                        "Built event pipeline handling 2M events/day",
                    ],
                    bullet_framing=[
                        _make_framing("impact", has_metric=True),
                        _make_framing("impact", has_metric=True),
                    ],
                ),
            ],
        )
        result = matcher.match(
            cv, "senior", _make_jd_sections(), jd_title="Senior Backend Engineer"
        )
        assert result.framing_score is not None
        assert result.framing_score >= 70.0

    def test_ic_task_based_scores_low(self, matcher):
        cv = _make_cv(
            experience=[
                ExperienceEntry(
                    job_title="Software Engineer",
                    company="Acme",
                    description=[
                        "Responsible for maintaining backend services",
                        "Worked on database queries",
                        "Attended team meetings",
                    ],
                    bullet_framing=[
                        _make_framing("task_based"),
                        _make_framing("task_based"),
                        _make_framing("task_based"),
                    ],
                ),
            ],
        )
        result = matcher.match(
            cv, "senior", _make_jd_sections(), jd_title="Senior Backend Engineer"
        )
        assert result.framing_score is not None
        assert result.framing_score < 30.0

    def test_manager_leadership_scores_high(self, matcher):
        cv = _make_cv(
            experience=[
                ExperienceEntry(
                    job_title="Engineering Manager",
                    company="Big Corp",
                    description=[
                        "Led team of 8 engineers across 3 product areas",
                        "Grew team from 4 to 12 engineers in 18 months",
                    ],
                    bullet_framing=[
                        _make_framing("leadership"),
                        _make_framing("leadership"),
                    ],
                ),
            ],
        )
        result = matcher.match(cv, "senior", _make_jd_sections(), jd_title="Engineering Manager")
        assert result.framing_score is not None
        assert result.framing_score >= 70.0

    def test_no_framing_data_returns_none(self, matcher):
        cv = _make_cv(
            experience=[
                ExperienceEntry(
                    job_title="Engineer",
                    company="Acme",
                    description=["Built APIs"],
                ),
            ],
        )
        result = matcher.match(cv, "senior", _make_jd_sections())
        assert result.framing_score is None

    def test_mixed_framing_scores_moderate(self, matcher):
        cv = _make_cv(
            experience=[
                ExperienceEntry(
                    job_title="Software Engineer",
                    company="Acme",
                    description=[
                        "Reduced latency by 40%",
                        "Maintained CI pipeline",
                        "Owned deployment process end-to-end",
                    ],
                    bullet_framing=[
                        _make_framing("impact", has_metric=True),
                        _make_framing("task_based"),
                        _make_framing("ownership"),
                    ],
                ),
            ],
        )
        result = matcher.match(
            cv, "senior", _make_jd_sections(), jd_title="Senior Software Engineer"
        )
        assert result.framing_score is not None
        assert 40.0 <= result.framing_score <= 80.0

    def test_framing_evidence_added(self, matcher):
        cv = _make_cv(
            experience=[
                ExperienceEntry(
                    job_title="Engineer",
                    company="Acme",
                    description=["Built fast APIs"],
                    bullet_framing=[_make_framing("impact")],
                ),
            ],
        )
        result = matcher.match(cv, "senior", _make_jd_sections(), jd_title="Backend Engineer")
        framing_evidence = [
            e
            for e in result.evidence
            if e.category == "experience" and "framing" in e.claim.lower()
        ]
        assert len(framing_evidence) == 1
