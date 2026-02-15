import pytest

from app.services.cv_structure.schemas import ExtractedSkill, SkillCategory
from app.services.scoring.skill_matcher import SkillMatcher


@pytest.fixture
def matcher():
    return SkillMatcher()


def _make_cv_skill(name: str, category: str = "other") -> ExtractedSkill:
    return ExtractedSkill(name=name, category=SkillCategory(category))


def _make_jd_cluster(skills: list[dict]) -> dict:
    return {"category": "technical", "skills": skills}


class TestSkillMatcher:
    def test_exact_match(self, matcher):
        jd_clusters = [
            _make_jd_cluster(
                [
                    {"name": "Python", "required": True},
                    {"name": "Docker", "required": True},
                ]
            )
        ]
        cv_skills = [
            _make_cv_skill("Python", "programming_language"),
            _make_cv_skill("Docker", "devops"),
        ]

        result = matcher.match(jd_clusters, cv_skills)

        assert result.match_ratio == 1.0
        assert len(result.matched) == 2
        assert len(result.missing) == 0
        assert any(e.category == "skills" and e.strength == "strong" for e in result.evidence)

    def test_fuzzy_match_variants(self, matcher):
        """React.js in JD should match React in CV via alias mapping."""
        jd_clusters = [_make_jd_cluster([{"name": "React.js", "required": True}])]
        cv_skills = [_make_cv_skill("React", "framework")]

        result = matcher.match(jd_clusters, cv_skills)

        assert result.match_ratio == 1.0
        assert len(result.matched) == 1
        assert result.matched[0] == ("React.js", "React")

    def test_fuzzy_match_nodejs(self, matcher):
        jd_clusters = [_make_jd_cluster([{"name": "Node.js", "required": True}])]
        cv_skills = [_make_cv_skill("NodeJS", "framework")]

        result = matcher.match(jd_clusters, cv_skills)

        assert result.match_ratio == 1.0

    def test_missing_skills(self, matcher):
        jd_clusters = [
            _make_jd_cluster(
                [
                    {"name": "Python", "required": True},
                    {"name": "Kubernetes", "required": True},
                    {"name": "Terraform", "required": False},
                ]
            )
        ]
        cv_skills = [_make_cv_skill("Python", "programming_language")]

        result = matcher.match(jd_clusters, cv_skills)

        assert len(result.matched) == 1
        assert "Kubernetes" in result.missing
        assert "Terraform" in result.missing
        assert result.match_ratio == pytest.approx(1 / 3)

    def test_empty_jd_skills(self, matcher):
        result = matcher.match([], [_make_cv_skill("Python")])

        assert result.match_ratio == 1.0
        assert len(result.evidence) == 0

    def test_empty_cv_skills(self, matcher):
        jd_clusters = [_make_jd_cluster([{"name": "Python", "required": True}])]
        result = matcher.match(jd_clusters, [])

        assert result.match_ratio == 0.0
        assert len(result.missing) == 1

    def test_case_insensitive(self, matcher):
        jd_clusters = [_make_jd_cluster([{"name": "PYTHON", "required": True}])]
        cv_skills = [_make_cv_skill("python", "programming_language")]

        result = matcher.match(jd_clusters, cv_skills)

        assert result.match_ratio == 1.0

    def test_evidence_marks_preferred_as_moderate(self, matcher):
        jd_clusters = [_make_jd_cluster([{"name": "Python", "required": False}])]
        cv_skills = [_make_cv_skill("Python")]

        result = matcher.match(jd_clusters, cv_skills)

        assert result.evidence[0].strength == "moderate"

    def test_evidence_marks_missing_as_weak(self, matcher):
        jd_clusters = [_make_jd_cluster([{"name": "Rust", "required": True}])]

        result = matcher.match(jd_clusters, [])

        assert result.evidence[0].strength == "weak"
        assert "Missing" in result.evidence[0].claim

    def test_kubernetes_k8s_alias(self, matcher):
        jd_clusters = [_make_jd_cluster([{"name": "K8s", "required": True}])]
        cv_skills = [_make_cv_skill("Kubernetes", "devops")]

        result = matcher.match(jd_clusters, cv_skills)

        assert result.match_ratio == 1.0

    # --- Phase 1: Experience technologies & expanded aliases ---

    def test_matches_skill_from_experience_technologies(self, matcher):
        """Skills in experience[].technologies[] should be found."""
        jd_clusters = [_make_jd_cluster([{"name": "Docker", "required": True}])]
        cv_experience = [{"technologies": ["Docker"]}]

        result = matcher.match(jd_clusters, [], cv_experience=cv_experience)

        assert result.match_ratio > 0
        assert len(result.matched) == 1
        assert any(e.strength == "strong" for e in result.evidence)

    def test_experience_tech_does_not_override_explicit_skill(self, matcher):
        """Explicit CV skill should take precedence over experience tech (no dupes)."""
        jd_clusters = [_make_jd_cluster([{"name": "Docker", "required": True}])]
        cv_skills = [
            ExtractedSkill(name="Docker", category=SkillCategory.devops, proficiency="expert")
        ]
        cv_experience = [{"technologies": ["Docker"]}]

        result = matcher.match(jd_clusters, cv_skills, cv_experience=cv_experience)

        assert result.match_ratio == 1.0
        assert len(result.matched) == 1
        # Should use the explicit skill with proficiency, not experience version
        assert "expert" in result.evidence[0].cv_excerpt

    def test_alias_scrum_matches_agile(self, matcher):
        jd_clusters = [_make_jd_cluster([{"name": "Agile", "required": True}])]
        cv_skills = [_make_cv_skill("Scrum", "methodology")]

        result = matcher.match(jd_clusters, cv_skills)

        assert result.match_ratio == 1.0

    def test_alias_circleci_matches_cicd(self, matcher):
        jd_clusters = [_make_jd_cluster([{"name": "CI/CD", "required": True}])]
        cv_experience = [{"technologies": ["CircleCI"]}]

        result = matcher.match(jd_clusters, [], cv_experience=cv_experience)

        assert result.match_ratio == 1.0

    def test_alias_mysql_matches_sql(self, matcher):
        jd_clusters = [_make_jd_cluster([{"name": "SQL", "required": True}])]
        cv_skills = [_make_cv_skill("MySQL", "database")]

        result = matcher.match(jd_clusters, cv_skills)

        assert result.match_ratio == 1.0

    def test_alias_postgresql_matches_sql(self, matcher):
        jd_clusters = [_make_jd_cluster([{"name": "SQL", "required": True}])]
        cv_experience = [{"technologies": ["PostgreSQL"]}]

        result = matcher.match(jd_clusters, [], cv_experience=cv_experience)

        assert result.match_ratio == 1.0

    def test_multiple_experience_entries_merged(self, matcher):
        """Technologies from multiple experience entries should all be in the pool."""
        jd_clusters = [
            _make_jd_cluster(
                [
                    {"name": "Docker", "required": True},
                    {"name": "SQL", "required": True},
                    {"name": "Redis", "required": False},
                ]
            )
        ]
        cv_experience = [
            {"technologies": ["Docker"]},
            {"technologies": ["PostgreSQL", "Redis"]},
        ]

        result = matcher.match(jd_clusters, [], cv_experience=cv_experience)

        assert len(result.matched) == 3
        assert len(result.missing) == 0

    def test_empty_experience_no_error(self, matcher):
        """Empty experience list should work the same as no experience."""
        jd_clusters = [_make_jd_cluster([{"name": "Python", "required": True}])]
        cv_skills = [_make_cv_skill("Python", "programming_language")]

        result = matcher.match(jd_clusters, cv_skills, cv_experience=[])

        assert result.match_ratio == 1.0

    def test_none_experience_backward_compat(self, matcher):
        """Not passing cv_experience should work (backward compatible)."""
        jd_clusters = [_make_jd_cluster([{"name": "Python", "required": True}])]
        cv_skills = [_make_cv_skill("Python", "programming_language")]

        result = matcher.match(jd_clusters, cv_skills)

        assert result.match_ratio == 1.0

    # --- Phase 2: Tier-weighted scoring & inference ---

    def test_tier_weighted_primary_skill_high_weight(self, matcher):
        """Primary skill matched should give high weighted score."""
        jd_clusters = [
            _make_jd_cluster(
                [
                    {"name": "Java", "required": True, "tier": "primary"},
                    {"name": "Docker", "required": False, "tier": "tooling"},
                ]
            )
        ]
        cv_skills = [_make_cv_skill("Java", "programming_language")]

        result = matcher.match(jd_clusters, cv_skills)

        assert result.weighted_score is not None
        # Java (primary, 3.0) matched, Docker (tooling, 0.5) missing
        # earned=3.0, total=3.5 → 85.7%
        assert result.weighted_score > 50
        assert result.primary_matched is True

    def test_tier_weighted_tooling_only_low_score(self, matcher):
        """Only matching tooling skill should give low weighted score."""
        jd_clusters = [
            _make_jd_cluster(
                [
                    {"name": "Java", "required": True, "tier": "primary"},
                    {"name": "Docker", "required": False, "tier": "tooling"},
                ]
            )
        ]
        cv_skills = [_make_cv_skill("Docker", "devops")]

        result = matcher.match(jd_clusters, cv_skills)

        assert result.weighted_score is not None
        # Docker (tooling, 0.5) matched, Java (primary, 3.0) missing
        # earned=0.5, total=3.5 → 14.3%, but primary gate caps at 40%
        assert result.weighted_score < 30
        assert result.primary_matched is False

    def test_primary_skill_gate_caps_at_40(self, matcher):
        """Missing primary skill (not inferable) caps score at 40%."""
        jd_clusters = [
            _make_jd_cluster(
                [
                    {"name": "Java", "required": True, "tier": "primary"},
                    {"name": "Docker", "required": True, "tier": "tooling"},
                    {"name": "AWS", "required": True, "tier": "supporting"},
                    {"name": "SQL", "required": True, "tier": "supporting"},
                ]
            )
        ]
        cv_skills = [
            _make_cv_skill("Docker", "devops"),
            _make_cv_skill("AWS", "cloud"),
            _make_cv_skill("MySQL", "database"),
        ]

        result = matcher.match(jd_clusters, cv_skills)

        assert result.weighted_score is not None
        assert result.weighted_score <= 40.0

    def test_primary_inferable_caps_at_75(self, matcher):
        """Inferable primary skill caps score at 75%."""
        from app.services.scoring.skill_inferrer import SkillInference

        jd_clusters = [
            _make_jd_cluster(
                [
                    {"name": "Java", "required": True, "tier": "primary"},
                    {"name": "SQL", "required": True, "tier": "supporting"},
                ]
            )
        ]
        cv_skills = [
            _make_cv_skill("Kotlin", "programming_language"),
            _make_cv_skill("MySQL", "database"),
        ]
        inferences = [
            SkillInference(
                missing_skill="Java",
                inferred_from="Kotlin",
                confidence=0.9,
                reasoning="JVM ecosystem",
            )
        ]

        result = matcher.match(jd_clusters, cv_skills, inferences=inferences)

        assert result.weighted_score is not None
        assert result.weighted_score <= 75.0
        assert len(result.inferred_matches) == 1

    def test_no_tier_defaults_to_supporting(self, matcher):
        """JD skill without tier field is treated as supporting (1x weight)."""
        jd_clusters = [_make_jd_cluster([{"name": "Python", "required": True}])]
        cv_skills = [_make_cv_skill("Python", "programming_language")]

        result = matcher.match(jd_clusters, cv_skills)

        # No tier fields → weighted_score is None (backward compat)
        assert result.weighted_score is None
        assert result.match_ratio == 1.0

    def test_backward_compat_without_tiers(self, matcher):
        """JD skills without tier fields fall back to simple match_ratio."""
        jd_clusters = [
            _make_jd_cluster(
                [
                    {"name": "Python", "required": True},
                    {"name": "Docker", "required": True},
                ]
            )
        ]
        cv_skills = [_make_cv_skill("Python", "programming_language")]

        result = matcher.match(jd_clusters, cv_skills)

        assert result.weighted_score is None
        assert result.match_ratio == 0.5

    def test_inference_match_gets_confidence_weighted_credit(self, matcher):
        """Inferred skill gets confidence * tier_weight credit, not full."""
        from app.services.scoring.skill_inferrer import SkillInference

        jd_clusters = [
            _make_jd_cluster(
                [
                    {"name": "SQL", "required": True, "tier": "supporting"},
                ]
            )
        ]
        inferences = [
            SkillInference(
                missing_skill="SQL",
                inferred_from="MySQL",
                confidence=0.95,
                reasoning="MySQL is SQL",
            )
        ]

        result = matcher.match(jd_clusters, [], inferences=inferences)

        assert result.weighted_score is not None
        # supporting weight=1.0, confidence=0.95 → 95%
        assert result.weighted_score == pytest.approx(95.0, abs=1.0)

    def test_inferred_skill_evidence_marked(self, matcher):
        """Inferred skill evidence should mention inference."""
        from app.services.scoring.skill_inferrer import SkillInference

        jd_clusters = [_make_jd_cluster([{"name": "SQL", "required": True, "tier": "core"}])]
        inferences = [
            SkillInference(
                missing_skill="SQL",
                inferred_from="MySQL",
                confidence=0.9,
                reasoning="MySQL is SQL",
            )
        ]

        result = matcher.match(jd_clusters, [], inferences=inferences)

        assert any("Inferred" in e.claim for e in result.evidence)

    def test_no_inferences_falls_back_gracefully(self, matcher):
        """inferences=None should work (same as Phase 1 behavior)."""
        jd_clusters = [_make_jd_cluster([{"name": "Python", "required": True, "tier": "primary"}])]
        cv_skills = [_make_cv_skill("Python", "programming_language")]

        result = matcher.match(jd_clusters, cv_skills, inferences=None)

        assert result.weighted_score is not None
        assert result.weighted_score == 100.0
        assert len(result.inferred_matches) == 0
