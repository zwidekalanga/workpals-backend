"""Clarification Engine: generates proficiency-validated questions from gap analysis."""

import logging
from typing import Any

from app.services.insights.schemas import (
    ClarificationOption,
    ClarificationQuestion,
    ClarificationResult,
    FitAssessment,
)
from app.services.scoring.schemas import MatchScores

logger = logging.getLogger(__name__)

# Tier sort priority: inference first (quick wins), then direct, then learning
_QUESTION_TYPE_PRIORITY = {"inference": 0, "direct": 1, "learning": 2}

_MAX_QUESTIONS = 10


def _build_options_for_tier(tier: str) -> list[ClarificationOption]:
    """Build proficiency-validated options scaled to the skill's tier."""
    if tier == "primary":
        return [
            ClarificationOption(
                label="Expert — 5+ years, designed systems, mentored others",
                proficiency="expert",
                score_weight=1.0,
            ),
            ClarificationOption(
                label="Proficient — 2-5 years production experience",
                proficiency="proficient",
                score_weight=0.7,
            ),
            ClarificationOption(
                label="Familiar — some professional use, can read/modify confidently",
                proficiency="familiar",
                score_weight=0.4,
            ),
            ClarificationOption(
                label="Used similar technologies but not this directly",
                proficiency="adjacent",
                score_weight=0.3,
            ),
            ClarificationOption(
                label="No experience",
                proficiency="none",
                score_weight=0.0,
            ),
        ]
    elif tier == "core":
        return [
            ClarificationOption(
                label="Yes — I've configured and maintained this in production",
                proficiency="expert",
                score_weight=1.0,
            ),
            ClarificationOption(
                label="Yes — I've used it but didn't set it up myself",
                proficiency="proficient",
                score_weight=0.7,
            ),
            ClarificationOption(
                label="I understand the concepts but limited hands-on experience",
                proficiency="familiar",
                score_weight=0.4,
            ),
            ClarificationOption(
                label="No experience",
                proficiency="none",
                score_weight=0.0,
            ),
        ]
    elif tier == "tooling":
        return [
            ClarificationOption(
                label="Yes — I've used it in a professional setting",
                proficiency="proficient",
                score_weight=1.0,
            ),
            ClarificationOption(
                label="I know what it is but haven't used it hands-on",
                proficiency="familiar",
                score_weight=0.4,
            ),
            ClarificationOption(
                label="No experience",
                proficiency="none",
                score_weight=0.0,
            ),
        ]
    else:  # supporting
        return [
            ClarificationOption(
                label="Yes — I've used this professionally",
                proficiency="proficient",
                score_weight=1.0,
            ),
            ClarificationOption(
                label="I've used it in personal projects or learning",
                proficiency="familiar",
                score_weight=0.4,
            ),
            ClarificationOption(
                label="No experience",
                proficiency="none",
                score_weight=0.0,
            ),
        ]


class ClarificationEngine:
    """Generate proficiency-validated clarification questions from gap analysis."""

    def generate(self, context: dict[str, Any]) -> ClarificationResult:
        """Generate questions from missing skills + inferred skills.

        Asks about:
        1. Truly missing skills — not found on CV at all
        2. Inferred skills — system guessed from related experience, needs confirmation

        Uses inference signals (Phase 2) + experience technologies (Phase 1).
        Entirely rule-based — zero LLM cost.
        """
        missing_skills: list[str] = context.get("missing_skills", [])
        inferred_skill_names: set[str] = context.get("inferred_skill_names", set())
        cv_experience: list[dict] = context.get("cv_experience", [])
        skill_tiers: dict[str, str] = context.get("skill_tiers", {})
        inferred_skills: list[dict] = context.get("inferred_skills", [])

        if not missing_skills and not inferred_skill_names:
            return ClarificationResult(questions=[])

        # Build inference lookup
        inference_map: dict[str, dict] = {}
        for inf in inferred_skills:
            inference_map[inf.get("skill", "").lower()] = inf

        # Build experience tech lookup for context
        tech_to_company: dict[str, str] = {}
        for exp in cv_experience:
            company = exp.get("company", "")
            for tech in exp.get("technologies", []):
                tech_to_company[tech.lower()] = company

        questions: list[ClarificationQuestion] = []
        asked_skills: set[str] = set()

        # 1. Questions for truly missing skills
        for skill in missing_skills:
            tier = skill_tiers.get(skill, "supporting")
            inference = inference_map.get(skill.lower())
            asked_skills.add(skill.lower())

            if inference:
                questions.append(
                    self._build_inference_question(skill, tier, inference, tech_to_company)
                )
            elif tier in ("primary", "core"):
                questions.append(self._build_direct_question(skill, tier))
            else:
                questions.append(self._build_learning_question(skill, tier))

        # 2. Questions for inferred (unverified) skills — need confirmation
        for skill_name in inferred_skill_names:
            if skill_name.lower() in asked_skills:
                continue
            asked_skills.add(skill_name.lower())
            tier = skill_tiers.get(skill_name, "supporting")
            inference = inference_map.get(skill_name.lower())
            if inference:
                questions.append(
                    self._build_inference_question(skill_name, tier, inference, tech_to_company)
                )

        # Sort: inference first, then direct, then learning
        questions.sort(key=lambda q: _QUESTION_TYPE_PRIORITY.get(q.question_type, 2))

        return ClarificationResult(questions=questions[:_MAX_QUESTIONS])

    def _build_inference_question(
        self,
        skill: str,
        tier: str,
        inference: dict,
        tech_to_company: dict[str, str],
    ) -> ClarificationQuestion:
        inferred_from = inference.get("inferred_from", "your experience")
        company = tech_to_company.get(inferred_from.lower(), "")
        source = f"{inferred_from} at {company}" if company else inferred_from

        return ClarificationQuestion(
            skill=skill,
            question_type="inference",
            question_text=(
                f"Based on your experience with {inferred_from}"
                f"{f' at {company}' if company else ''}, "
                f"how would you rate your {skill} proficiency?"
            ),
            context=f"We noticed you used {inferred_from}, which often involves {skill}.",
            inference_source=source,
            tier=tier,
            options=_build_options_for_tier(tier),
        )

    def _build_direct_question(
        self,
        skill: str,
        tier: str,
    ) -> ClarificationQuestion:
        return ClarificationQuestion(
            skill=skill,
            question_type="direct",
            question_text=(f"This role requires {skill}. What is your experience level?"),
            context=(
                f"{skill} is a {'primary' if tier == 'primary' else 'core'} "
                f"requirement for this position."
            ),
            inference_source=None,
            tier=tier,
            options=_build_options_for_tier(tier),
        )

    def _build_learning_question(
        self,
        skill: str,
        tier: str,
    ) -> ClarificationQuestion:
        return ClarificationQuestion(
            skill=skill,
            question_type="learning",
            question_text=f"Have you used {skill} in a professional setting?",
            context=f"{skill} is listed as a supporting tool for this role.",
            inference_source=None,
            tier=tier,
            options=_build_options_for_tier(tier),
        )

    def generate_fit_assessment(
        self,
        scores: MatchScores,
        confirmed_skills: list[str],
        confirmed_gaps: list[str],
        partial_skills: list[str],
        primary_matched: bool,
    ) -> FitAssessment:
        """Rule-based honest fit assessment. Zero LLM cost."""
        if scores.overall >= 75 and primary_matched:
            tier = "strong_fit"
            summary = (
                "You're a strong match for this role. Your confirmed skills "
                "directly align with what they're looking for."
            )
        elif scores.overall >= 55 and primary_matched:
            gap_text = ", ".join(confirmed_gaps[:3]) if confirmed_gaps else "a few areas"
            summary = (
                f"You're a solid candidate. You're missing {gap_text} "
                f"but your background shows you can pick these up."
            )
            tier = "good_fit_with_gaps"
        elif scores.overall >= 40 or primary_matched:
            summary = (
                "You have transferable skills but this role expects direct experience "
                "with some key technologies. Be prepared to demonstrate knowledge in interviews."
            )
            tier = "adjacent_fit"
        else:
            summary = (
                "This role may not be the best match right now. Consider roles that "
                "better align with your current skill set, or invest time in the "
                "recommended learning areas."
            )
            tier = "weak_fit"

        # Generate recommendations
        recommendations: list[str] = []
        if confirmed_gaps:
            recommendations.append(f"Focus on learning: {', '.join(confirmed_gaps[:3])}")
        if partial_skills:
            recommendations.append(f"Deepen your experience with: {', '.join(partial_skills[:3])}")
        if tier in ("strong_fit", "good_fit_with_gaps"):
            recommendations.append("Highlight your confirmed skills prominently in your CV")
        if tier == "adjacent_fit":
            recommendations.append(
                "Consider building a portfolio project using the role's key technologies"
            )
        if tier == "weak_fit":
            recommendations.append("Look for roles that better match your current expertise")

        return FitAssessment(
            tier=tier,
            summary=summary,
            confirmed_skills=confirmed_skills,
            confirmed_gaps=confirmed_gaps,
            partial_skills=partial_skills,
            recommendations=recommendations,
        )
