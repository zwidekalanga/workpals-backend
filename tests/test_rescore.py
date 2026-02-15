"""Tests for Phase 3: rescore_skills — zero-LLM score recalculation on apply-fix."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.scoring.service import ScoringService

# ── Helpers ───────────────────────────────────────────────


def _make_cv_data():
    return {
        "contact": {"name": "Jane Doe"},
        "professional_summary": "Backend developer with Python and SQL experience.",
        "experience": [
            {
                "job_title": "Software Engineer",
                "company": "Acme Corp",
                "description": ["Built REST APIs", "Managed databases"],
                "technologies": ["Python"],
            },
        ],
        "education": [{"institution": "MIT", "degree": "BS CS"}],
        "skills": [
            {"name": "Python", "category": "programming_language"},
            {"name": "SQL", "category": "database"},
        ],
        "certifications": [],
        "projects": [],
        "publications": [],
        "languages": [],
        "volunteer_experience": [],
        "awards": [],
        "interests": [],
        "seniority": {"inferred_level": "mid", "confidence": 0.8},
        "cv_language": "en",
        "cv_type": "standard",
        "raw_section_headers": [],
        "extraction_notes": [],
    }


def _make_fix_patches():
    return {
        "patches": [
            {
                "section": "skills",
                "patched": json.dumps(
                    [
                        {"name": "Python", "category": "programming_language"},
                        {"name": "SQL", "category": "database"},
                        {"name": "Docker", "category": "devops"},
                        {"name": "FastAPI", "category": "framework"},
                    ]
                ),
                "diff_summary": "Added Docker and FastAPI",
                "section_label": "Skills",
                "original": "",
                "rationale": "JD requires Docker and FastAPI",
            },
        ],
        "guardrail_notes": [],
    }


def _make_jd_skill_clusters():
    return [
        {
            "category": "technical",
            "skills": [
                {"name": "Python", "required": True},
                {"name": "SQL", "required": True},
                {"name": "Docker", "required": True},
                {"name": "FastAPI", "required": False},
            ],
        },
    ]


def _mock_supabase(cv_data, fix_patches, skill_clusters, current_scores=None):
    """Create a mock supabase that returns the right data per table."""
    if current_scores is None:
        current_scores = {
            "overall": 55.0,
            "skills": 50.0,
            "experience": 60.0,
            "seniority": 70.0,
            "industry": 40.0,
        }

    supabase = AsyncMock()

    def table_router(table_name):
        mock_chain = AsyncMock()
        mock_chain.select = MagicMock(return_value=mock_chain)
        mock_chain.eq = MagicMock(return_value=mock_chain)

        if table_name == "match_reports":
            mock_chain.execute = AsyncMock(
                return_value=MagicMock(
                    data=[
                        {
                            "id": "report-1",
                            "scores": current_scores,
                            "fix_patches": fix_patches,
                            "weights_used": None,  # use defaults
                        },
                    ]
                )
            )
        elif table_name == "cv_structures":
            mock_chain.execute = AsyncMock(
                return_value=MagicMock(
                    data=[
                        {"parsed_data": cv_data},
                    ]
                )
            )
        elif table_name == "normalized_jds":
            mock_chain.execute = AsyncMock(
                return_value=MagicMock(
                    data=[
                        {"skill_clusters": skill_clusters},
                    ]
                )
            )
        else:
            mock_chain.execute = AsyncMock(return_value=MagicMock(data=[]))

        return mock_chain

    supabase.table = MagicMock(side_effect=table_router)
    return supabase


# ── Tests ─────────────────────────────────────────────────


class TestRescoreSkills:
    @pytest.mark.asyncio
    async def test_rescore_with_no_patches_returns_base_score(self):
        """No patches applied → score based on original CV skills."""
        supabase = _mock_supabase(_make_cv_data(), _make_fix_patches(), _make_jd_skill_clusters())
        llm = AsyncMock()
        emb = AsyncMock()
        svc = ScoringService(supabase, llm, emb)

        scores = await svc.rescore_skills("run-1", [])

        # With 2/4 JD skills matched (python, sql) → ~50% skills
        assert 40 <= scores.skills <= 60
        assert scores.experience == 60.0
        assert scores.seniority == 70.0
        assert scores.industry == 40.0

    @pytest.mark.asyncio
    async def test_rescore_with_skills_patch_increases_score(self):
        """Applying skills patch that adds Docker & FastAPI should raise skills score."""
        supabase = _mock_supabase(_make_cv_data(), _make_fix_patches(), _make_jd_skill_clusters())
        llm = AsyncMock()
        emb = AsyncMock()
        svc = ScoringService(supabase, llm, emb)

        no_patch_scores = await svc.rescore_skills("run-1", [])
        with_patch_scores = await svc.rescore_skills("run-1", [0])

        # Skills score should increase after adding missing skills
        assert with_patch_scores.skills > no_patch_scores.skills
        # Overall should also increase
        assert with_patch_scores.overall > no_patch_scores.overall

    @pytest.mark.asyncio
    async def test_rescore_preserves_non_skill_scores(self):
        """Experience, seniority, industry should remain from original scores."""
        supabase = _mock_supabase(_make_cv_data(), _make_fix_patches(), _make_jd_skill_clusters())
        llm = AsyncMock()
        emb = AsyncMock()
        svc = ScoringService(supabase, llm, emb)

        scores = await svc.rescore_skills("run-1", [0])

        assert scores.experience == 60.0
        assert scores.seniority == 70.0
        assert scores.industry == 40.0

    @pytest.mark.asyncio
    async def test_rescore_skills_all_matched_gives_100(self):
        """When all JD skills are matched, skills score should be 100."""
        cv_data = _make_cv_data()
        # Give the CV all 4 required skills
        cv_data["skills"] = [
            {"name": "Python", "category": "programming_language"},
            {"name": "SQL", "category": "database"},
            {"name": "Docker", "category": "devops"},
            {"name": "FastAPI", "category": "framework"},
        ]
        supabase = _mock_supabase(cv_data, _make_fix_patches(), _make_jd_skill_clusters())
        llm = AsyncMock()
        emb = AsyncMock()
        svc = ScoringService(supabase, llm, emb)

        scores = await svc.rescore_skills("run-1", [])
        assert scores.skills == 100.0

    @pytest.mark.asyncio
    async def test_rescore_no_report_raises(self):
        """Missing match report should raise ValueError."""
        supabase = AsyncMock()
        empty_chain = AsyncMock()
        empty_chain.select = MagicMock(return_value=empty_chain)
        empty_chain.eq = MagicMock(return_value=empty_chain)
        empty_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
        supabase.table = MagicMock(return_value=empty_chain)

        llm = AsyncMock()
        emb = AsyncMock()
        svc = ScoringService(supabase, llm, emb)

        with pytest.raises(ValueError, match="No match report"):
            await svc.rescore_skills("run-missing", [])

    @pytest.mark.asyncio
    async def test_rescore_experience_tech_merge(self):
        """Experience technologies should also count as matched skills."""
        cv_data = _make_cv_data()
        # No explicit skills — rely on experience technologies
        cv_data["skills"] = []
        # Add Docker and PostgreSQL to experience technologies
        cv_data["experience"][0]["technologies"] = ["Python", "PostgreSQL", "Docker"]
        supabase = _mock_supabase(cv_data, _make_fix_patches(), _make_jd_skill_clusters())
        llm = AsyncMock()
        emb = AsyncMock()
        svc = ScoringService(supabase, llm, emb)

        scores = await svc.rescore_skills("run-1", [])

        # Python + Docker from technologies, PostgreSQL→sql alias → 3/4 matched
        assert scores.skills >= 50.0

    @pytest.mark.asyncio
    async def test_rescore_returns_valid_match_scores(self):
        """Result should be a valid MatchScores with all fields in [0, 100]."""
        supabase = _mock_supabase(_make_cv_data(), _make_fix_patches(), _make_jd_skill_clusters())
        llm = AsyncMock()
        emb = AsyncMock()
        svc = ScoringService(supabase, llm, emb)

        scores = await svc.rescore_skills("run-1", [0])

        assert 0 <= scores.overall <= 100
        assert 0 <= scores.skills <= 100
        assert 0 <= scores.experience <= 100
        assert 0 <= scores.seniority <= 100
        assert 0 <= scores.industry <= 100
