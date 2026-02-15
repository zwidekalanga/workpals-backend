"""Patch Engine: rewrites weak CV sections with guardrails against fabrication."""

import json
import logging
import re
from typing import Any

from pydantic import BaseModel

from app.services.insights.base import InsightEngine
from app.services.insights.schemas import FixPatch, FixPatchResult

logger = logging.getLogger(__name__)

_FABRICATION_MARKERS = [
    "i have extensive",
    "proven track record",
    "i successfully led",
    "i spearheaded",
    "i pioneered",
    "demonstrated expertise",
    "seasoned professional",
    "extensive experience in",
    "world-class",
    "cutting-edge",
]

# Regex patterns for inline weakness detection (fallback for CVs parsed before schema change)
_DUTY_LISTING_PATTERNS = re.compile(
    r"(?i)^(design,?\s*develop|work\s+independently|work\s+with\s+the\s+team|"
    r"should\s+be\s+flexible|collaborate\s+with\s+cross-functional|"
    r"diagnose\s+and\s+(efficiently\s+)?debug|leverage\s+.+\s+tools?\s+to\s+assist|"
    r"lead\s+technical\s+design\s+of\s+the\s+owned|help\s+refine\s+project)",
)

_GENERIC_FILLER_PATTERNS = re.compile(
    r"(?i)(stay\s+current\s+with|adhere\s+to\s+.+\s+best\s+practices|"
    r"build\s+relationships\s+and\s+collaborate|proactively\s+communicate\s+status|"
    r"being\s+tod\b|tech\s+on\s+duty|"
    r"in\s+discussion\s+of\s+specifications|"
    r"effectively\s+communicate\s+trade.?offs)",
)

_PASSIVE_VOICE_PATTERNS = re.compile(
    r"(?i)(was\s+responsible\s+for|were\s+communicated|"
    r"was\s+involved\s+in|were\s+resolved|was\s+managed|"
    r"is\s+responsible\s+for|are\s+being\s+\w+ed)",
)

_OUTCOME_INDICATORS = re.compile(
    r"(?i)(result(ing|ed)\s+in|lead(ing)?\s+to|saving|"
    r"reduc(ing|ed)|improv(ing|ed)|increas(ing|ed)|"
    r"achiev(ing|ed)|deliver(ing|ed)|generat(ing|ed)|"
    r"\d+%|\$\d|\d+x\b|\d+\s*(ms|seconds|minutes|hours|days))",
)


def _detect_weakness_type(bullet: str) -> str | None:
    """Detect weakness type from bullet text using regex patterns.

    Fallback for CVs parsed before the weakness_type schema was added.
    """
    text = bullet.strip()
    if not text:
        return None

    if _GENERIC_FILLER_PATTERNS.search(text):
        return "generic_filler"
    if _DUTY_LISTING_PATTERNS.match(text):
        return "duty_listing"
    if _PASSIVE_VOICE_PATTERNS.search(text):
        return "passive_voice"

    # Check for action without outcome
    has_outcome = bool(_OUTCOME_INDICATORS.search(text))
    if not has_outcome and len(text) > 20:
        # Has some content but no measurable result
        return "no_outcome"

    return None


_SYSTEM_PROMPT = """\
You are an expert CV coach. Given a candidate's CV sections, their match scores against \
a job description, and the job description summary, rewrite the weakest sections to better \
highlight relevant experience.

CRITICAL RULES:
- NEVER fabricate experience, skills, or achievements the candidate doesn't have
- Only reorganize, rephrase, and emphasize existing content
- Focus on sections scoring below 70%
- Provide a clear rationale for each change
- Keep the candidate's authentic voice
- When you cannot infer a specific metric or detail, use [X] placeholders and explain \
what the candidate should fill in (e.g. "[X requests/day]", "[specific system name]")

EXPERIENCE REWRITING RULES:
- Condense each recent role (< 5 years old) to 3-5 impactful bullets
- Condense older roles (> 5 years old) to 1-3 bullets
- Every bullet MUST answer: "What did you build/do, with what technology, and what was the result?"
- Include specific technologies, metrics, and measurable outcomes
- Remove filler phrases: "responsible for", "worked on", "managed day-to-day", "etc."
- Order bullets by relevance to the job description
- When rewriting experience, set section to "experience" and include role_index (0-based) \
to identify which role entry to update
- The patched field for experience should be a JSON array of the new bullet strings
- Bullets that are pure filler with zero recoverable signal should be REMOVED, not rewritten

WEAKNESS-SPECIFIC REWRITING GUIDE:

1. duty_listing — Bullet reads like a job spec, not an achievement.
   BAD:  "Design, develop, test and deploy complex software solutions"
   GOOD: "Built [specific system/feature] using [technologies from their CV], reducing [metric] by [X%]"
   BAD:  "Work independently on intermediate level components that are part of a larger system"
   GOOD: "Designed and shipped [component name] for [system], handling [X requests/day]"
   → Ask yourself: what SPECIFIC thing did this person build? Use their technologies list as clues.

2. generic_filler — Bullet adds zero signal about the candidate's caliber. Remove or transform.
   BAD:  "Being TOD (Tech on Duty) every 1 week a month"
   GOOD: "Resolved [X] production incidents during on-call rotations, reducing MTTR from [X] to [Y] minutes"
   BAD:  "Stay current with industry trends and advancements in software development"
   → REMOVE entirely. This tells a hiring manager nothing.
   BAD:  "Adhere to 2U software engineering best practices"
   → REMOVE entirely. Every engineer does this.

3. no_outcome — Has an action but no result. Add the "so what?"
   BAD:  "Mentored less experienced engineers"
   GOOD: "Mentored [X] junior engineers, [X] promoted to mid-level within [timeframe]"
   BAD:  "Peer review - code to technical doc reviews"
   GOOD: "Reviewed [X] PRs/month, catching [specific type of issues] before production"

4. no_metric — Framed as impact but missing quantification.
   BAD:  "Improved system performance significantly"
   GOOD: "Improved API response time from [X]ms to [Y]ms by [specific optimization]"
   BAD:  "Reduced deployment time"
   GOOD: "Reduced deployment time from [X] hours to [Y] minutes by implementing [CI/CD tool]"

5. passive_voice — Hides who did the work. Make the candidate the actor.
   BAD:  "Trade-offs were communicated through code reviews"
   GOOD: "Led architectural trade-off discussions in [X] code reviews, establishing [pattern/practice]"

FRAMING-SPECIFIC ADVICE:
- If bullets are "task_based" for an IC role: rewrite to show impact and measurable outcomes
- If bullets are "leadership" for an IC role: refocus on what YOU built, not what you coordinated
- If bullets are "task_based" for a manager role: add people impact (team size, mentoring outcomes)
- If CV tone is "generic_passive": replace "responsible for" / "involved in" with action verbs"""

_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "suggest_patches",
        "description": "Suggest improved versions of weak CV sections",
        "parameters": {
            "type": "object",
            "properties": {
                "patches": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "section": {"type": "string"},
                            "section_label": {"type": "string"},
                            "original": {"type": "string"},
                            "patched": {"type": "string"},
                            "rationale": {"type": "string"},
                            "diff_summary": {"type": "string"},
                            "role_index": {
                                "type": "integer",
                                "description": "0-based index of the experience role this patch applies to. Required when section is 'experience'.",
                            },
                            "weakness_type": {
                                "type": "string",
                                "description": "The type of weakness detected: duty_listing, generic_filler, passive_voice, no_outcome, no_metric. Null if not applicable.",
                            },
                        },
                        "required": [
                            "section",
                            "section_label",
                            "original",
                            "patched",
                            "rationale",
                            "diff_summary",
                        ],
                    },
                },
                "guardrail_notes": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["patches", "guardrail_notes"],
        },
    },
}


_WEAKNESS_RATIONALES: dict[str, str] = {
    "duty_listing": (
        "This reads like a job description, not an achievement. "
        "Rewrite to show what you specifically built, the technology used, and the measurable result."
    ),
    "generic_filler": (
        "This bullet adds no signal about your capabilities. "
        "Either replace it with a concrete achievement or remove it entirely."
    ),
    "passive_voice": (
        "Passive voice hides your contribution. "
        "Rewrite with you as the actor: 'I built...', 'Led...', 'Designed...'."
    ),
    "no_outcome": (
        "This has an action but no result. Add the 'so what?' — "
        "what was the measurable impact of this work?"
    ),
    "no_metric": (
        "Good framing, but missing quantification. "
        "Add specific numbers: team size, percentage improvement, response times, etc."
    ),
}


class PatchEngine(InsightEngine):
    """Generate improved CV section rewrites."""

    @property
    def _system_prompt(self) -> str:
        return _SYSTEM_PROMPT

    @property
    def _tool_definition(self) -> dict[str, Any]:
        return _TOOL_DEFINITION

    @staticmethod
    def _build_weakness_manifest(cv_structure: dict[str, Any]) -> str:
        """Pre-analyze CV bullets and build a structured weakness manifest.

        Uses bullet_framing.weakness_type when available (new CVs),
        falls back to regex detection for older CVs without it.
        """
        lines: list[str] = []
        for i, job in enumerate(cv_structure.get("experience", [])):
            title = job.get("job_title", "Unknown")
            company = job.get("company", "Unknown")
            descriptions = job.get("description", [])
            framings = job.get("bullet_framing") or []

            for j, bullet in enumerate(descriptions):
                # Try weakness_type from framing data first
                weakness = None
                if j < len(framings):
                    framing = framings[j]
                    if isinstance(framing, dict):
                        weakness = framing.get("weakness_type")

                # Fallback to regex detection
                if weakness is None:
                    weakness = _detect_weakness_type(bullet)

                if weakness:
                    lines.append(
                        f"Role {i} ({title} at {company}), bullet {j}: "
                        f'[{weakness}] "{bullet[:150]}"'
                    )

        if not lines:
            return ""

        return "WEAK BULLETS TO REWRITE (prioritize these):\n" + "\n".join(lines)

    def _build_user_prompt(self, context: dict[str, Any]) -> str:
        scores = context.get("scores", {})
        cv_structure = context.get("cv_structure", {})
        evidence = context.get("evidence", [])
        jd_summary = context.get("jd_summary", "")

        # Build CV sections from the structured data (top-level keys like skills, experience, etc.)
        # Condense to essential fields to keep prompt size manageable
        cv_sections: dict[str, Any] = {}

        if cv_structure.get("professional_summary"):
            cv_sections["professional_summary"] = cv_structure["professional_summary"]

        if cv_structure.get("skills"):
            cv_sections["skills"] = [
                s.get("name", "") for s in cv_structure["skills"] if s.get("name")
            ]

        if cv_structure.get("experience"):
            cv_sections["experience"] = []
            for i, job in enumerate(cv_structure["experience"]):
                entry: dict = {
                    "index": i,
                    "job_title": job.get("job_title", ""),
                    "company": job.get("company", ""),
                    "dates": job.get("dates", {}),
                    "description": job.get("description", []),
                }
                if job.get("bullet_framing"):
                    entry["bullet_framing"] = job["bullet_framing"]
                cv_sections["experience"].append(entry)

        if cv_structure.get("education"):
            cv_sections["education"] = cv_structure["education"]

        sections_text = json.dumps(cv_sections, indent=2)
        evidence_text = json.dumps(evidence[:10], indent=2)[:2000]

        parts = [f"Match scores: {json.dumps(scores)}"]

        cv_tone = cv_structure.get("cv_tone")
        if cv_tone:
            parts.append(f"CV tone: {cv_tone}")

        jd_text = jd_summary.strip() if jd_summary else ""
        if jd_text:
            parts.append(f"Job Description Summary:\n{jd_text[:2000]}")

        # Weakness manifest — gives the LLM explicit targets
        manifest = self._build_weakness_manifest(cv_structure)
        if manifest:
            parts.append(manifest)

        parts.append(f"CV sections:\n{sections_text}")
        parts.append(f"Evidence items:\n{evidence_text}")
        parts.append(
            "Suggest patches for the weakest sections. Focus on the WEAK BULLETS listed above. "
            "For experience sections, rewrite bullets to be concise and impactful — every bullet "
            "must show what was built, with what technology, and what the result was. "
            "Use [X] placeholders for metrics the candidate needs to fill in. "
            "Remove pure filler bullets entirely. "
            "Include role_index and weakness_type for each experience patch. "
            "Never fabricate experience."
        )

        return "\n\n".join(parts)

    def _parse_tool_result(self, arguments: dict[str, Any]) -> BaseModel:
        patches = [FixPatch(**p) for p in arguments.get("patches", [])]
        # Filter patches with fabrication markers
        filtered = []
        notes = list(arguments.get("guardrail_notes", []))
        for patch in patches:
            patched_lower = patch.patched.lower()
            if any(marker in patched_lower for marker in _FABRICATION_MARKERS):
                notes.append(f"Filtered patch for '{patch.section}': contained fabrication markers")
            else:
                filtered.append(patch)
        return FixPatchResult(patches=filtered, guardrail_notes=notes)

    def _rule_based_fallback(self, context: dict[str, Any]) -> BaseModel:
        scores = context.get("scores", {})
        cv_structure = context.get("cv_structure", {})
        patches: list[FixPatch] = []

        # --- Experience patches: per-bullet analysis ---
        exp_score = scores.get("experience", 50)
        if exp_score < 70:
            for i, job in enumerate(cv_structure.get("experience", [])):
                title = job.get("job_title", "Unknown Role")
                company = job.get("company", "Unknown")
                descriptions = job.get("description", [])
                framings = job.get("bullet_framing") or []

                for j, bullet in enumerate(descriptions):
                    weakness = None
                    if j < len(framings):
                        framing = framings[j]
                        if isinstance(framing, dict):
                            weakness = framing.get("weakness_type")
                    if weakness is None:
                        weakness = _detect_weakness_type(bullet)

                    if weakness:
                        rationale = _WEAKNESS_RATIONALES.get(
                            weakness,
                            "This bullet could be more impactful with specific achievements and metrics.",
                        )
                        patches.append(
                            FixPatch(
                                section="experience",
                                section_label=f"{title} at {company}",
                                original=bullet,
                                patched="",
                                rationale=rationale,
                                diff_summary="Weak bullet detected — rewrite needed.",
                                role_index=i,
                                weakness_type=weakness,
                            )
                        )

        # --- Skills patch: summarize gap ---
        skills_score = scores.get("skills", 50)
        if skills_score < 70:
            cv_skills = [s.get("name", "") for s in cv_structure.get("skills", []) if s.get("name")]
            if cv_skills:
                patches.append(
                    FixPatch(
                        section="skills",
                        section_label="Skills",
                        original=", ".join(cv_skills[:20]),
                        patched="",
                        rationale=f"Skills section scored {skills_score:.0f}%. "
                        "Consider adding specific technologies, frameworks, and tools "
                        "mentioned in the job description that you have experience with.",
                        diff_summary="Skills gap — review alignment with job description.",
                    )
                )

        return FixPatchResult(
            patches=patches,
            guardrail_notes=["Rule-based fallback: LLM unavailable"],
        )
