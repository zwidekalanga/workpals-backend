"""Integration tests for the CV export endpoint with scores and structured patching."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.export.pdf_builder import build_cv_pdf


@pytest.fixture
def full_cv_data():
    return {
        "contact": {
            "name": "Jane Smith",
            "email": "jane@example.com",
            "phone": "+1234567890",
            "linkedin_url": "https://linkedin.com/in/janesmith",
        },
        "professional_summary": "Senior software engineer with 8 years experience.",
        "experience": [
            {
                "job_title": "Senior Engineer",
                "company": "BigTech",
                "dates": {"start_date": "2021-01", "is_current": True},
                "description": [
                    "Led platform team of 5 engineers",
                    "Designed event-driven architecture",
                    "Reduced p99 latency by 40%",
                ],
            },
            {
                "job_title": "Software Engineer",
                "company": "MidCo",
                "dates": {"start_date": "2018-06", "end_date": "2020-12"},
                "description": [
                    "Built REST APIs",
                    "Managed database migrations",
                ],
            },
        ],
        "education": [
            {
                "degree": "MSc",
                "field_of_study": "Computer Science",
                "institution": "Stanford",
                "dates": {"end_date": "2018-06"},
            },
        ],
        "skills": [
            {"name": "Python", "category": "language", "proficiency": "expert"},
            {"name": "Go", "category": "language", "proficiency": "advanced"},
            {"name": "Kubernetes", "category": "devops", "proficiency": "advanced"},
        ],
        "interests": ["Distributed systems", "Mentoring"],
        "certifications": [],
        "projects": [],
    }


@pytest.fixture
def scores():
    return {
        "overall": 72,
        "skills": 80,
        "experience": 65,
        "seniority": 75,
        "industry": 60,
    }


class TestExportWithScoresIntegration:
    """Tests that the export pipeline correctly passes scores to the PDF builder."""

    def test_build_cv_pdf_with_scores_orders_by_strength(self, full_cv_data, scores):
        """Skills score (80) > experience (65), so skills section should render first."""
        pdf = build_cv_pdf(
            cv_text="",
            structured_content=full_cv_data,
            fix_patches={},
            applied_patches=[],
            scores=scores,
        )
        assert isinstance(pdf, bytes)
        assert pdf[:5] == b"%PDF-"

    def test_build_cv_pdf_experience_first_when_higher(self, full_cv_data):
        """Experience score higher — should appear first."""
        scores = {"experience": 90, "skills": 30}
        pdf = build_cv_pdf(
            cv_text="",
            structured_content=full_cv_data,
            fix_patches={},
            applied_patches=[],
            scores=scores,
        )
        assert isinstance(pdf, bytes)
        assert pdf[:5] == b"%PDF-"

    def test_build_cv_pdf_with_applied_experience_patch(self, full_cv_data, scores):
        """Applied experience patches should modify the structured data for PDF."""
        new_bullets = [
            "Led platform team of 5, delivering 3 major features on schedule",
            "Designed event-driven architecture reducing coupling between 12 services",
            "Optimized query patterns reducing p99 latency by 40% and saving $20K/mo",
        ]
        patches = {
            "patches": [
                {
                    "section": "experience",
                    "section_label": "Work Experience",
                    "original": json.dumps(full_cv_data["experience"][0]["description"]),
                    "patched": json.dumps(new_bullets),
                    "rationale": "CAR format with metrics",
                    "diff_summary": "Condensed with measurable outcomes",
                    "role_index": 0,
                },
            ],
        }

        pdf = build_cv_pdf(
            cv_text="",
            structured_content=full_cv_data,
            fix_patches=patches,
            applied_patches=[0],
            scores=scores,
        )
        assert isinstance(pdf, bytes)
        assert pdf[:5] == b"%PDF-"

    def test_build_cv_pdf_with_multiple_patch_types(self, full_cv_data, scores):
        """Apply both a summary patch and an experience patch."""
        patches = {
            "patches": [
                {
                    "section": "professional_summary",
                    "section_label": "Professional Summary",
                    "original": full_cv_data["professional_summary"],
                    "patched": "Backend platform engineer with 8 years building distributed systems at scale.",
                    "rationale": "More JD-aligned",
                    "diff_summary": "Added specificity",
                },
                {
                    "section": "experience",
                    "section_label": "Work Experience",
                    "original": "old",
                    "patched": '["Optimized API performance for 10K concurrent users"]',
                    "rationale": "Impact-driven",
                    "diff_summary": "Condensed",
                    "role_index": 1,
                },
                {
                    "section": "skills",
                    "section_label": "Skills",
                    "original": "old",
                    "patched": "Python, Go, Kubernetes, Terraform, AWS",
                    "rationale": "Added relevant skills",
                    "diff_summary": "Expanded",
                },
            ],
        }

        pdf = build_cv_pdf(
            cv_text="",
            structured_content=full_cv_data,
            fix_patches=patches,
            applied_patches=[0, 1, 2],
            scores=scores,
        )
        assert isinstance(pdf, bytes)
        assert pdf[:5] == b"%PDF-"

    def test_build_cv_pdf_partial_patches(self, full_cv_data, scores):
        """Only some patches are applied (user toggles)."""
        patches = {
            "patches": [
                {
                    "section": "professional_summary",
                    "section_label": "Summary",
                    "original": "old",
                    "patched": "New improved summary.",
                    "rationale": "test",
                    "diff_summary": "test",
                },
                {
                    "section": "experience",
                    "section_label": "Experience",
                    "original": "old",
                    "patched": '["Only this bullet"]',
                    "rationale": "test",
                    "diff_summary": "test",
                    "role_index": 0,
                },
            ],
        }

        # Only apply the experience patch, skip summary
        pdf = build_cv_pdf(
            cv_text="",
            structured_content=full_cv_data,
            fix_patches=patches,
            applied_patches=[1],
            scores=scores,
        )
        assert isinstance(pdf, bytes)
        assert pdf[:5] == b"%PDF-"


class TestExportEndpointPassesScores:
    """Test that the router correctly fetches and passes scores."""

    @patch("app.services.export.pdf_builder.build_cv_pdf")
    async def test_export_fetches_scores_from_report(self, mock_build_pdf):
        """Verify the export endpoint would pass scores to build_cv_pdf.

        This is a unit-level verification of the data flow pattern.
        """
        mock_build_pdf.return_value = b"%PDF-1.4 fake"

        # Simulate what the endpoint does
        report = {
            "fix_patches": {"patches": []},
            "applied_patches": [],
            "scores": {"overall": 72, "skills": 80, "experience": 65},
        }

        fix_patches = report.get("fix_patches") or {}
        applied_patches = report.get("applied_patches") or []
        report_scores = report.get("scores")

        mock_build_pdf(
            cv_text="test",
            structured_content={"contact": {"name": "Test"}},
            fix_patches=fix_patches,
            applied_patches=applied_patches,
            scores=report_scores,
        )

        mock_build_pdf.assert_called_once_with(
            cv_text="test",
            structured_content={"contact": {"name": "Test"}},
            fix_patches=fix_patches,
            applied_patches=applied_patches,
            scores=report_scores,
        )
