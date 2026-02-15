from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.insights.patch_engine import PatchEngine, _detect_weakness_type


@pytest.fixture
def mock_llm_client():
    client = MagicMock()
    client.call_with_tools = AsyncMock()
    return client


@pytest.fixture
def sample_context():
    return {
        "scores": {
            "overall": 55,
            "skills": 45,
            "experience": 60,
            "seniority": 70,
            "industry": 50,
        },
        "evidence": [
            {"category": "skills", "claim": "Python experience", "strength": "moderate"},
        ],
        "cv_structure": {
            "professional_summary": "Experienced developer",
            "skills": [
                {"name": "Python", "category": "programming_language", "proficiency": "expert"},
                {"name": "SQL", "category": "database", "proficiency": "intermediate"},
            ],
            "experience": [
                {
                    "job_title": "Software Engineer",
                    "company": "Acme Corp",
                    "dates": {"start_date": "2022-01", "is_current": True},
                    "description": ["Built APIs", "Managed deployments"],
                },
            ],
        },
        "jd_summary": "Senior Python developer role requiring FastAPI and AWS experience",
    }


class TestPatchEngineLLM:
    async def test_generates_patches_from_llm(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "patches": [
                    {
                        "section": "skills",
                        "section_label": "Skills",
                        "original": "Python, SQL",
                        "patched": "Python (3+ years), SQL, FastAPI, Docker",
                        "rationale": "Added specificity and related skills",
                        "diff_summary": "Added years of experience and related technologies",
                    },
                ],
                "guardrail_notes": [],
            },
            "tool_name": "suggest_patches",
            "usage": {},
        }

        engine = PatchEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        assert len(result["patches"]) == 1
        assert result["patches"][0]["section"] == "skills"
        assert "Python" in result["patches"][0]["patched"]

    async def test_filters_fabrication_markers(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "patches": [
                    {
                        "section": "experience",
                        "section_label": "Experience",
                        "original": "2 years at startup",
                        "patched": "I have extensive experience leading teams",
                        "rationale": "Enhanced leadership",
                        "diff_summary": "Added leadership claim",
                    },
                    {
                        "section": "skills",
                        "section_label": "Skills",
                        "original": "Python",
                        "patched": "Python, FastAPI",
                        "rationale": "Added related tech",
                        "diff_summary": "Added FastAPI",
                    },
                ],
                "guardrail_notes": [],
            },
            "tool_name": "suggest_patches",
            "usage": {},
        }

        engine = PatchEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        # Fabrication patch should be filtered
        assert len(result["patches"]) == 1
        assert result["patches"][0]["section"] == "skills"
        assert any("fabrication" in n.lower() for n in result["guardrail_notes"])

    async def test_generates_experience_patches_with_role_index(
        self, mock_llm_client, sample_context
    ):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "patches": [
                    {
                        "section": "experience",
                        "section_label": "Work Experience",
                        "original": '["Built APIs", "Managed deployments"]',
                        "patched": '["Designed and built RESTful APIs serving 10K+ requests/day using FastAPI", "Automated deployment pipeline reducing release time by 40%"]',
                        "rationale": "Rewritten using CAR format with metrics",
                        "diff_summary": "Condensed to impactful bullets with measurable outcomes",
                        "role_index": 0,
                    },
                ],
                "guardrail_notes": [],
            },
            "tool_name": "suggest_patches",
            "usage": {},
        }

        engine = PatchEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        assert len(result["patches"]) == 1
        assert result["patches"][0]["section"] == "experience"
        assert result["patches"][0]["role_index"] == 0

    async def test_prompt_includes_jd_summary(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {"patches": [], "guardrail_notes": []},
            "tool_name": "suggest_patches",
            "usage": {},
        }

        engine = PatchEngine(mock_llm_client)
        await engine.generate(sample_context)

        call_args = mock_llm_client.call_with_tools.call_args
        messages = call_args.kwargs.get("messages") or call_args[1].get("messages", [])
        user_msg = next(m["content"] for m in messages if m["role"] == "user")
        assert "Senior Python developer role" in user_msg
        assert "Job Description Summary" in user_msg

    async def test_prompt_includes_experience_rewriting_instructions(
        self, mock_llm_client, sample_context
    ):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {"patches": [], "guardrail_notes": []},
            "tool_name": "suggest_patches",
            "usage": {},
        }

        engine = PatchEngine(mock_llm_client)
        await engine.generate(sample_context)

        call_args = mock_llm_client.call_with_tools.call_args
        messages = call_args.kwargs.get("messages") or call_args[1].get("messages", [])
        user_msg = next(m["content"] for m in messages if m["role"] == "user")
        assert "role_index" in user_msg
        assert "weakness_type" in user_msg

    async def test_prompt_without_jd_summary_still_works(self, mock_llm_client):
        context = {
            "scores": {"overall": 50, "skills": 40},
            "evidence": [],
            "cv_structure": {
                "skills": [{"name": "Python"}],
            },
        }
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {"patches": [], "guardrail_notes": []},
            "tool_name": "suggest_patches",
            "usage": {},
        }

        engine = PatchEngine(mock_llm_client)
        result = await engine.generate(context)

        assert "patches" in result
        # JD summary line should not appear
        call_args = mock_llm_client.call_with_tools.call_args
        messages = call_args.kwargs.get("messages") or call_args[1].get("messages", [])
        user_msg = next(m["content"] for m in messages if m["role"] == "user")
        assert "Job Description Summary" not in user_msg

    async def test_role_index_is_optional(self, mock_llm_client, sample_context):
        """role_index should be None by default for non-experience patches."""
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "patches": [
                    {
                        "section": "professional_summary",
                        "section_label": "Professional Summary",
                        "original": "Experienced developer",
                        "patched": "Python engineer with 5 years of backend experience",
                        "rationale": "More specific to the JD",
                        "diff_summary": "Added specificity",
                    },
                ],
                "guardrail_notes": [],
            },
            "tool_name": "suggest_patches",
            "usage": {},
        }

        engine = PatchEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        assert result["patches"][0]["role_index"] is None


class TestPatchEngineFallback:
    async def test_fallback_on_llm_failure(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.side_effect = Exception("LLM unavailable")

        engine = PatchEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        assert "patches" in result
        assert any("Rule-based" in n for n in result["guardrail_notes"])

    async def test_fallback_targets_low_scoring_sections(self, mock_llm_client):
        context = {
            "scores": {
                "overall": 40,
                "skills": 30,
                "experience": 80,
                "seniority": 70,
                "industry": 60,
            },
            "evidence": [],
            "cv_structure": {
                "skills": [
                    {"name": "Python", "category": "programming_language", "proficiency": "basic"},
                ],
                "experience": [
                    {
                        "job_title": "Senior Dev",
                        "company": "BigCo",
                        "dates": {"start_date": "2018-01"},
                        "description": ["Led team", "Built systems"],
                    },
                ],
            },
            "jd_summary": "Backend developer",
        }
        mock_llm_client.call_with_tools.side_effect = Exception("LLM down")

        engine = PatchEngine(mock_llm_client)
        result = await engine.generate(context)

        # Should target the low-scoring skills section
        if result["patches"]:
            assert any(p["section"] == "skills" for p in result["patches"])


# ── Weakness Detection (regex fallback) ──────────────────


class TestWeaknessDetection:
    def test_duty_listing_design_develop(self):
        assert (
            _detect_weakness_type("Design, develop, test and deploy complex software solutions")
            == "duty_listing"
        )

    def test_duty_listing_work_independently(self):
        assert (
            _detect_weakness_type(
                "Work independently on intermediate level components that are part of a larger system"
            )
            == "duty_listing"
        )

    def test_duty_listing_collaborate_cross_functional(self):
        assert (
            _detect_weakness_type(
                "Collaborate with cross-functional teams to drive project success"
            )
            == "duty_listing"
        )

    def test_duty_listing_diagnose_debug(self):
        assert (
            _detect_weakness_type("Diagnose and efficiently debug problems under time constraints")
            == "duty_listing"
        )

    def test_generic_filler_stay_current(self):
        assert (
            _detect_weakness_type(
                "Stay current with industry trends and advancements in software development"
            )
            == "generic_filler"
        )

    def test_generic_filler_adhere_best_practices(self):
        assert (
            _detect_weakness_type("Adhere to 2U software engineering best practices")
            == "generic_filler"
        )

    def test_generic_filler_tod(self):
        assert (
            _detect_weakness_type("Being TOD (Tech on Duty) every 1 week a month")
            == "generic_filler"
        )

    def test_generic_filler_communicate_tradeoffs(self):
        assert (
            _detect_weakness_type(
                "Effectively communicate trade offs considered in the work of team members"
            )
            == "generic_filler"
        )

    def test_passive_voice_was_responsible(self):
        assert (
            _detect_weakness_type("Was responsible for maintaining the deployment pipeline")
            == "passive_voice"
        )

    def test_no_outcome_mentoring(self):
        assert _detect_weakness_type("Mentored less experienced engineers") == "no_outcome"

    def test_no_outcome_peer_review(self):
        assert _detect_weakness_type("Peer review - code to technical doc reviews") == "no_outcome"

    def test_strong_bullet_not_flagged(self):
        """Impact bullet with a metric should return None."""
        assert (
            _detect_weakness_type("Reduced API latency by 40% by implementing Redis caching layer")
            is None
        )

    def test_strong_bullet_with_dollar(self):
        assert (
            _detect_weakness_type("Built payment pipeline processing $2M in monthly transactions")
            is None
        )

    def test_empty_bullet_returns_none(self):
        assert _detect_weakness_type("") is None

    def test_short_bullet_returns_none(self):
        """Very short bullets (< 20 chars) are not flagged as no_outcome."""
        assert _detect_weakness_type("Built APIs") is None


# ── Weakness Manifest ────────────────────────────────────


class TestWeaknessManifest:
    def test_manifest_from_framing_data(self):
        """Uses weakness_type from bullet_framing when available."""
        cv = {
            "experience": [
                {
                    "job_title": "Senior Engineer",
                    "company": "2U",
                    "description": [
                        "Design, develop, test and deploy complex software solutions",
                        "Reduced API latency by 40%",
                    ],
                    "bullet_framing": [
                        {"category": "task_based", "weakness_type": "duty_listing"},
                        {"category": "impact", "weakness_type": None},
                    ],
                },
            ],
        }
        manifest = PatchEngine._build_weakness_manifest(cv)
        assert "duty_listing" in manifest
        assert "bullet 0" in manifest
        assert "bullet 1" not in manifest  # Strong bullet not in manifest

    def test_manifest_falls_back_to_regex(self):
        """Falls back to regex when no bullet_framing data."""
        cv = {
            "experience": [
                {
                    "job_title": "Engineer",
                    "company": "Docfox",
                    "description": [
                        "Being TOD (Tech on Duty) every 1 week a month",
                        "Reduced deployment time from 2 hours to 15 minutes",
                    ],
                },
            ],
        }
        manifest = PatchEngine._build_weakness_manifest(cv)
        assert "generic_filler" in manifest
        assert "bullet 0" in manifest
        assert "bullet 1" not in manifest

    def test_manifest_empty_when_all_strong(self):
        cv = {
            "experience": [
                {
                    "job_title": "Engineer",
                    "company": "Acme",
                    "description": [
                        "Reduced API latency by 40% via Redis caching",
                        "Delivered payment pipeline processing $2M monthly",
                    ],
                },
            ],
        }
        manifest = PatchEngine._build_weakness_manifest(cv)
        assert manifest == ""

    def test_manifest_multiple_roles(self):
        cv = {
            "experience": [
                {
                    "job_title": "Senior Engineer",
                    "company": "2U",
                    "description": [
                        "Design, develop, test and deploy complex software solutions",
                    ],
                },
                {
                    "job_title": "Engineer",
                    "company": "Docfox",
                    "description": [
                        "Stay current with industry trends",
                    ],
                },
            ],
        }
        manifest = PatchEngine._build_weakness_manifest(cv)
        assert "Role 0 (Senior Engineer at 2U)" in manifest
        assert "Role 1 (Engineer at Docfox)" in manifest

    def test_manifest_truncates_long_bullets(self):
        long_bullet = "Design, develop " + "x" * 200
        cv = {
            "experience": [
                {
                    "job_title": "Dev",
                    "company": "Co",
                    "description": [long_bullet],
                },
            ],
        }
        manifest = PatchEngine._build_weakness_manifest(cv)
        # Bullet text should be truncated to 150 chars
        assert len(manifest.split('"')[1]) <= 150
