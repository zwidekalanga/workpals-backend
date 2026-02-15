"""Tests for Phase 3: patch_applicator — shared patch application logic."""

import json

import pytest

from app.services.export.patch_applicator import apply_structured_patches

# ── Fixtures ──────────────────────────────────────────────


@pytest.fixture
def base_cv():
    return {
        "contact": {"name": "Jane Doe"},
        "professional_summary": "Experienced developer.",
        "experience": [
            {
                "job_title": "Engineer",
                "company": "Acme",
                "description": ["Built APIs", "Managed databases"],
                "technologies": ["Python", "SQL"],
            },
            {
                "job_title": "Intern",
                "company": "StartupCo",
                "description": ["Assisted dev team"],
                "technologies": ["JavaScript"],
            },
        ],
        "skills": [
            {"name": "Python", "category": "programming_language"},
            {"name": "SQL", "category": "database"},
        ],
        "seniority": {"inferred_level": "mid", "confidence": 0.8},
    }


@pytest.fixture
def fix_patches_with_all_sections():
    return {
        "patches": [
            {
                "section": "professional_summary",
                "patched": "Senior full-stack developer with 5 years of experience.",
                "diff_summary": "Rewrote summary",
            },
            {
                "section": "experience",
                "role_index": 0,
                "patched": json.dumps(["Built scalable REST APIs", "Led database migration"]),
                "diff_summary": "Enhanced first role",
            },
            {
                "section": "skills",
                "patched": json.dumps(
                    [
                        {"name": "Python", "category": "programming_language"},
                        {"name": "SQL", "category": "database"},
                        {"name": "Docker", "category": "devops"},
                    ]
                ),
                "diff_summary": "Added Docker",
            },
            {
                "section": "experience",
                "role_index": 1,
                "patched": json.dumps(["Assisted dev team", "Built onboarding flow"]),
                "diff_summary": "Enhanced second role",
            },
        ],
    }


# ── Tests ─────────────────────────────────────────────────


class TestPatchApplicator:
    def test_no_patches_applied_returns_original(self, base_cv, fix_patches_with_all_sections):
        result = apply_structured_patches(base_cv, fix_patches_with_all_sections, [])
        assert result["professional_summary"] == "Experienced developer."
        assert result["experience"][0]["description"] == ["Built APIs", "Managed databases"]

    def test_does_not_mutate_original(self, base_cv, fix_patches_with_all_sections):
        original_summary = base_cv["professional_summary"]
        apply_structured_patches(base_cv, fix_patches_with_all_sections, [0])
        assert base_cv["professional_summary"] == original_summary

    def test_apply_professional_summary_patch(self, base_cv, fix_patches_with_all_sections):
        result = apply_structured_patches(base_cv, fix_patches_with_all_sections, [0])
        assert (
            result["professional_summary"]
            == "Senior full-stack developer with 5 years of experience."
        )

    def test_apply_experience_patch(self, base_cv, fix_patches_with_all_sections):
        result = apply_structured_patches(base_cv, fix_patches_with_all_sections, [1])
        assert result["experience"][0]["description"] == [
            "Built scalable REST APIs",
            "Led database migration",
        ]
        # Second role unchanged
        assert result["experience"][1]["description"] == ["Assisted dev team"]

    def test_apply_skills_patch(self, base_cv, fix_patches_with_all_sections):
        result = apply_structured_patches(base_cv, fix_patches_with_all_sections, [2])
        assert len(result["skills"]) == 3
        assert result["skills"][2]["name"] == "Docker"

    def test_apply_multiple_patches(self, base_cv, fix_patches_with_all_sections):
        result = apply_structured_patches(base_cv, fix_patches_with_all_sections, [0, 1, 2])
        assert "Senior full-stack" in result["professional_summary"]
        assert "Built scalable REST APIs" in result["experience"][0]["description"]
        assert len(result["skills"]) == 3

    def test_apply_second_role_patch(self, base_cv, fix_patches_with_all_sections):
        result = apply_structured_patches(base_cv, fix_patches_with_all_sections, [3])
        assert "Built onboarding flow" in result["experience"][1]["description"]
        # First role unchanged
        assert result["experience"][0]["description"] == ["Built APIs", "Managed databases"]

    def test_invalid_patch_index_skipped(self, base_cv, fix_patches_with_all_sections):
        result = apply_structured_patches(base_cv, fix_patches_with_all_sections, [99, -1])
        assert result["professional_summary"] == "Experienced developer."

    def test_empty_fix_patches(self, base_cv):
        result = apply_structured_patches(base_cv, {}, [0])
        assert result["professional_summary"] == "Experienced developer."

    def test_experience_patch_with_plain_text_fallback(self, base_cv):
        patches = {
            "patches": [
                {
                    "section": "experience",
                    "role_index": 0,
                    "patched": "Built APIs\nManaged team\nDeployed services",
                    "diff_summary": "Plain text bullets",
                },
            ],
        }
        result = apply_structured_patches(base_cv, patches, [0])
        assert result["experience"][0]["description"] == [
            "Built APIs",
            "Managed team",
            "Deployed services",
        ]

    def test_skills_patch_with_csv_fallback(self, base_cv):
        patches = {
            "patches": [
                {
                    "section": "skills",
                    "patched": "Python, SQL, Docker, Kubernetes",
                    "diff_summary": "CSV skills",
                },
            ],
        }
        result = apply_structured_patches(base_cv, patches, [0])
        assert len(result["skills"]) == 4
        assert result["skills"][0]["name"] == "Python"
        assert result["skills"][3]["name"] == "Kubernetes"

    def test_out_of_range_role_index_ignored(self, base_cv):
        patches = {
            "patches": [
                {
                    "section": "experience",
                    "role_index": 99,
                    "patched": json.dumps(["Should not apply"]),
                    "diff_summary": "Bad role index",
                },
            ],
        }
        result = apply_structured_patches(base_cv, patches, [0])
        assert result["experience"][0]["description"] == ["Built APIs", "Managed databases"]
