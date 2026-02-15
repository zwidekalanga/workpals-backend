"""Keyword-based skill matching between JD and CV with tier-weighted scoring."""

from __future__ import annotations

import logging
import re

from app.services.cv_structure.schemas import ExtractedSkill, SkillCategory
from app.services.scoring.schemas import EvidenceItem

logger = logging.getLogger(__name__)

# Common variant mappings for fuzzy matching
_SKILL_ALIASES: dict[str, set[str]] = {
    "react": {"reactjs", "react.js", "react js", "react native"},
    "node": {"nodejs", "node.js", "node js"},
    "vue": {"vuejs", "vue.js", "vue js"},
    "angular": {"angularjs", "angular.js"},
    "next": {"nextjs", "next.js", "next js"},
    "typescript": {"ts"},
    "javascript": {"js", "ecmascript"},
    "python": {"python3", "py"},
    "mongo": {"mongodb"},
    "redis": {"redis"},
    "docker": {
        "docker swarm",
        "docker compose",
        "docker-compose",
        "containerization",
        "containers",
    },
    "kubernetes": {"k8s"},
    "aws": {"amazon web services"},
    "gcp": {"google cloud", "google cloud platform"},
    "azure": {"microsoft azure"},
    "ci/cd": {
        "cicd",
        "ci cd",
        "continuous integration",
        "continuous deployment",
        "circleci",
        "circle ci",
        "jenkins",
        "github actions",
        "gitlab ci",
        "argocd",
        "concourse ci",
        "travis ci",
        "bamboo",
    },
    "graphql": {"graph ql"},
    "rest": {"rest api", "restful", "rest apis", "restful api", "restful apis", "rest api design"},
    "machine learning": {"ml"},
    "artificial intelligence": {"ai"},
    "natural language processing": {"nlp"},
    "css": {"css3"},
    "html": {"html5"},
    "c++": {"cpp"},
    "c#": {"csharp", "c sharp"},
    ".net": {"dotnet", "dot net"},
    "agile": {"scrum", "kanban", "sprint planning", "standup"},
    "sql": {
        "mysql",
        "postgresql",
        "postgres",
        "pgsql",
        "sql server",
        "mssql",
        "sqlite",
        "mariadb",
        "oracle db",
    },
    "microservices": {"micro services", "service-oriented", "soa", "microservice architecture"},
    "spring": {"spring boot", "spring framework", "spring mvc"},
}

# Build reverse lookup: alias → canonical name
_ALIAS_REVERSE: dict[str, str] = {}
for canonical, aliases in _SKILL_ALIASES.items():
    _ALIAS_REVERSE[canonical] = canonical
    for alias in aliases:
        _ALIAS_REVERSE[alias] = canonical


def _normalize_skill_name(name: str) -> str:
    """Normalize a skill name for comparison."""
    return re.sub(r"[^\w\s/#+.]", "", name.lower()).strip()


def _get_canonical(name: str) -> str:
    """Get the canonical form of a skill name."""
    normalized = _normalize_skill_name(name)
    return _ALIAS_REVERSE.get(normalized, normalized)


_TIER_WEIGHTS = {"primary": 3.0, "core": 2.0, "supporting": 1.0, "tooling": 0.5}


class SkillMatchResult:
    def __init__(
        self,
        matched: list[tuple[str, str]],
        missing: list[str],
        match_ratio: float,
        evidence: list[EvidenceItem],
        weighted_score: float | None = None,
        primary_matched: bool = False,
        inferred_matches: list[dict] | None = None,
    ):
        self.matched = matched  # (jd_skill, cv_skill) pairs
        self.missing = missing  # JD skills not found in CV
        self.match_ratio = match_ratio
        self.evidence = evidence
        self.weighted_score = weighted_score  # 0-100, tier-weighted
        self.primary_matched = primary_matched
        self.inferred_matches = inferred_matches or []


class SkillMatcher:
    """Match JD required skills against CV skills."""

    def match(
        self,
        jd_skill_clusters: list[dict],
        cv_skills: list[ExtractedSkill],
        cv_experience: list[dict] | None = None,
        inferences: list | None = None,
    ) -> SkillMatchResult:
        """Compare JD skill clusters to CV extracted skills.

        Returns matched pairs, missing skills, ratio, and evidence items.
        cv_experience: optional list of experience dicts with 'technologies' lists.
        inferences: optional list of SkillInference objects from LLM inference.
        """
        # Extract all JD skill names and their required status
        jd_skills: list[dict] = []
        for cluster in jd_skill_clusters:
            for skill in cluster.get("skills", []):
                jd_skills.append(skill)

        if not jd_skills:
            return SkillMatchResult(matched=[], missing=[], match_ratio=1.0, evidence=[])

        # Build CV skill canonical map
        cv_canonical: dict[str, ExtractedSkill] = {}
        for skill in cv_skills:
            canon = _get_canonical(skill.name)
            cv_canonical[canon] = skill

        # Merge experience technologies into skill pool
        if cv_experience:
            for entry in cv_experience:
                for tech in entry.get("technologies", []):
                    canon = _get_canonical(tech)
                    if canon not in cv_canonical:
                        cv_canonical[canon] = ExtractedSkill(
                            name=tech,
                            category=SkillCategory.other,
                            proficiency=None,
                            source="experience",
                        )

        # Build inference lookup: missing_skill (lowercase) → inference
        inference_map: dict[str, object] = {}
        if inferences:
            for inf in inferences:
                inference_map[inf.missing_skill.lower()] = inf

        matched: list[tuple[str, str]] = []
        missing: list[str] = []
        evidence: list[EvidenceItem] = []
        inferred_matches: list[dict] = []

        # Track tier-weighted scoring
        has_tiers = any(s.get("tier") for s in jd_skills)
        has_primary = any(s.get("tier") == "primary" for s in jd_skills)
        total_weight = 0.0
        earned_weight = 0.0
        primary_matched = False
        primary_inferable = False

        for jd_skill in jd_skills:
            jd_name = jd_skill.get("name", "")
            jd_canon = _get_canonical(jd_name)
            is_required = jd_skill.get("required", True)
            tier = jd_skill.get("tier", "supporting")
            tier_weight = _TIER_WEIGHTS.get(tier, 1.0)
            total_weight += tier_weight

            cv_match = cv_canonical.get(jd_canon)
            if cv_match:
                # Exact or alias match — full credit
                matched.append((jd_name, cv_match.name))
                earned_weight += tier_weight
                if tier == "primary":
                    primary_matched = True
                evidence.append(
                    EvidenceItem(
                        category="skills",
                        claim=f"Candidate has {cv_match.name} (required: {jd_name})",
                        cv_excerpt=f"Skill: {cv_match.name}"
                        + (f" ({cv_match.proficiency})" if cv_match.proficiency else ""),
                        jd_excerpt=f"{'Required' if is_required else 'Preferred'}: {jd_name}",
                        strength="strong" if is_required else "moderate",
                        score_contribution=0.0,
                    )
                )
            elif jd_name.lower() in inference_map:
                # LLM inference match — confidence-weighted credit
                inf = inference_map[jd_name.lower()]
                conf = inf.confidence
                earned_weight += tier_weight * conf
                inferred_matches.append(
                    {
                        "skill": jd_name,
                        "inferred_from": inf.inferred_from,
                        "confidence": conf,
                        "reasoning": inf.reasoning,
                    }
                )
                if tier == "primary" and conf > 0.7:
                    primary_inferable = True
                evidence.append(
                    EvidenceItem(
                        category="skills",
                        claim=f"Inferred {jd_name} from {inf.inferred_from} "
                        f"(confidence: {conf:.0%})",
                        cv_excerpt=f"Inferred from: {inf.inferred_from}",
                        jd_excerpt=f"{'Required' if is_required else 'Preferred'}: {jd_name}",
                        strength="moderate",
                        score_contribution=0.0,
                    )
                )
            else:
                missing.append(jd_name)
                evidence.append(
                    EvidenceItem(
                        category="skills",
                        claim=f"Missing skill: {jd_name}",
                        cv_excerpt="Not found in CV",
                        jd_excerpt=f"{'Required' if is_required else 'Preferred'}: {jd_name}",
                        strength="weak",
                        score_contribution=0.0,
                    )
                )

        total_matched = len(matched) + len(inferred_matches)
        total = len(jd_skills)
        match_ratio = len(matched) / total if total > 0 else 1.0

        # Compute tier-weighted score
        weighted_score: float | None = None
        if has_tiers and total_weight > 0:
            raw_score = (earned_weight / total_weight) * 100
            # Apply primary skill gate (only when JD has primary skills)
            if has_primary and not primary_matched and not primary_inferable:
                raw_score = min(raw_score, 40.0)
            elif has_primary and not primary_matched and primary_inferable:
                raw_score = min(raw_score, 75.0)
            weighted_score = round(min(max(raw_score, 0.0), 100.0), 2)

        logger.info(
            "Skill match: %d/%d (%.0f%%), inferred=%d, missing=%s, weighted=%s",
            len(matched),
            total,
            match_ratio * 100,
            len(inferred_matches),
            missing[:5],
            weighted_score,
        )

        return SkillMatchResult(
            matched=matched,
            missing=missing,
            match_ratio=match_ratio,
            evidence=evidence,
            weighted_score=weighted_score,
            primary_matched=primary_matched,
            inferred_matches=inferred_matches,
        )
