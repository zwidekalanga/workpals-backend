"""Experience, seniority, and industry matching."""

import logging
import re

from app.services.cv_structure.schemas import (
    ExperienceEntry,
    ParsedCV,
    SeniorityLevel,
)
from app.services.scoring.schemas import EvidenceItem

logger = logging.getLogger(__name__)

# Seniority levels ordered for comparison
_SENIORITY_ORDER: dict[str, int] = {
    SeniorityLevel.intern: 0,
    SeniorityLevel.junior: 1,
    SeniorityLevel.mid: 2,
    SeniorityLevel.senior: 3,
    SeniorityLevel.staff: 4,
    SeniorityLevel.principal: 5,
    SeniorityLevel.lead: 4,
    SeniorityLevel.manager: 4,
    SeniorityLevel.director: 5,
    SeniorityLevel.vp: 6,
    SeniorityLevel.executive: 7,
}

# Typical years-of-experience expectations per level
_LEVEL_YEARS: dict[str, tuple[int, int]] = {
    "intern": (0, 1),
    "junior": (0, 2),
    "mid": (2, 5),
    "senior": (5, 10),
    "staff": (8, 15),
    "principal": (10, 20),
    "lead": (5, 15),
    "manager": (5, 15),
    "director": (10, 20),
    "vp": (15, 25),
    "executive": (15, 30),
}


# Framing alignment weights: role_type → {framing_category → weight}
_FRAMING_ALIGNMENT: dict[str, dict[str, float]] = {
    "ic": {"impact": 1.0, "ownership": 0.8, "leadership": 0.3, "task_based": 0.1},
    "manager": {"leadership": 1.0, "impact": 0.7, "ownership": 0.5, "task_based": 0.1},
    "startup": {"ownership": 1.0, "impact": 0.9, "leadership": 0.5, "task_based": 0.1},
}

# Patterns for detecting role type from JD title/context
_MANAGER_PATTERNS = re.compile(
    r"\b(manager|director|head of|vp|vice president|lead\b.*team|team lead|"
    r"engineering manager|people manager)\b",
    re.IGNORECASE,
)
_STARTUP_PATTERNS = re.compile(
    r"\b(startup|early[- ]stage|founding|co-?founder|seed|series [ab]|"
    r"wear many hats|full[- ]stack generalist)\b",
    re.IGNORECASE,
)


def _detect_role_type(jd_title: str, jd_text: str = "") -> str:
    """Detect role type from JD title and text."""
    combined = f"{jd_title} {jd_text}"
    if _MANAGER_PATTERNS.search(combined):
        return "manager"
    if _STARTUP_PATTERNS.search(combined):
        return "startup"
    return "ic"


def _normalize_level(level: str) -> str:
    """Normalize seniority level strings from both JD and CV."""
    level = level.lower().strip()
    # Map common JD phrasing to enum values
    mapping = {
        "entry": "junior",
        "entry-level": "junior",
        "entry level": "junior",
        "mid-level": "mid",
        "mid level": "mid",
        "sr": "senior",
        "sr.": "senior",
        "principle": "principal",
    }
    return mapping.get(level, level)


class ExperienceMatchResult:
    def __init__(
        self,
        seniority_score: float,
        industry_score: float,
        evidence: list[EvidenceItem],
        framing_score: float | None = None,
    ):
        self.seniority_score = seniority_score
        self.industry_score = industry_score
        self.evidence = evidence
        self.framing_score = framing_score


class ExperienceMatcher:
    """Compare CV experience and seniority against JD requirements."""

    def match(
        self,
        cv: ParsedCV,
        jd_seniority_level: str,
        jd_detected_sections: list[dict],
        jd_title: str = "",
    ) -> ExperienceMatchResult:
        evidence: list[EvidenceItem] = []

        # --- Seniority comparison ---
        seniority_score = self._score_seniority(
            cv_level=cv.seniority.inferred_level.value,
            cv_years=cv.seniority.total_years_experience,
            jd_level=jd_seniority_level,
            evidence=evidence,
        )

        # --- Industry overlap ---
        industry_score = self._score_industry(
            cv_experience=cv.experience,
            jd_sections=jd_detected_sections,
            evidence=evidence,
        )

        # --- Framing alignment (Phase 4) ---
        jd_text = " ".join(s.get("content", "") for s in jd_detected_sections)
        framing_score = self._compute_framing_score(cv, jd_title, jd_text, evidence)

        return ExperienceMatchResult(
            seniority_score=seniority_score,
            industry_score=industry_score,
            evidence=evidence,
            framing_score=framing_score,
        )

    def _score_seniority(
        self,
        cv_level: str,
        cv_years: int | None,
        jd_level: str,
        evidence: list[EvidenceItem],
    ) -> float:
        """Score how well the CV seniority matches the JD level."""
        cv_norm = _normalize_level(cv_level)
        jd_norm = _normalize_level(jd_level)

        cv_rank = _SENIORITY_ORDER.get(cv_norm, 2)
        jd_rank = _SENIORITY_ORDER.get(jd_norm, 2)

        diff = cv_rank - jd_rank

        if diff == 0:
            score = 100.0
            strength = "strong"
            claim = f"Seniority match: CV ({cv_level}) matches JD ({jd_level})"
        elif diff == 1:
            score = 90.0
            strength = "strong"
            claim = f"Candidate slightly overqualified: CV ({cv_level}) vs JD ({jd_level})"
        elif diff == -1:
            score = 70.0
            strength = "moderate"
            claim = f"Candidate slightly under-leveled: CV ({cv_level}) vs JD ({jd_level})"
        elif diff >= 2:
            score = 60.0
            strength = "moderate"
            claim = f"Candidate overqualified: CV ({cv_level}) vs JD ({jd_level})"
        else:
            score = max(40.0, 100.0 + diff * 20)
            strength = "weak"
            claim = f"Seniority gap: CV ({cv_level}) vs JD ({jd_level})"

        # Adjust based on years of experience if available
        if cv_years is not None:
            expected = _LEVEL_YEARS.get(jd_norm, (2, 10))
            if expected[0] <= cv_years <= expected[1]:
                score = min(score + 10, 100.0)
                claim += f" with {cv_years} years experience (in range)"
            elif cv_years > expected[1]:
                score = min(score + 5, 100.0)
                claim += f" with {cv_years} years experience (above range)"
            elif cv_years < expected[0]:
                score = max(score - 10, 0.0)
                claim += f" with {cv_years} years experience (below range)"

        evidence.append(
            EvidenceItem(
                category="seniority",
                claim=claim,
                cv_excerpt=f"Level: {cv_level}"
                + (f", {cv_years} years experience" if cv_years else ""),
                jd_excerpt=f"Required level: {jd_level}",
                strength=strength,
                score_contribution=0.0,
            )
        )

        return score

    def _score_industry(
        self,
        cv_experience: list[ExperienceEntry],
        jd_sections: list[dict],
        evidence: list[EvidenceItem],
    ) -> float:
        """Score industry relevance by checking overlap between CV companies/roles and JD."""
        if not cv_experience:
            return 50.0  # Neutral score when no experience data

        # Extract industry keywords from JD (from "about us" or full text)
        jd_text = " ".join(s.get("content", "") for s in jd_sections).lower()

        # Collect CV context
        cv_titles = [e.job_title.lower() for e in cv_experience]
        cv_descriptions = []
        for exp in cv_experience:
            cv_descriptions.extend(d.lower() for d in exp.description)
        cv_techs = []
        for exp in cv_experience:
            cv_techs.extend(t.lower() for t in exp.technologies)

        cv_text = " ".join(cv_titles + cv_descriptions + cv_techs)

        # Simple keyword overlap scoring
        industry_keywords = _extract_industry_keywords(jd_text)
        if not industry_keywords:
            return 60.0  # Neutral when can't determine industry

        matched_keywords = [kw for kw in industry_keywords if kw in cv_text]
        overlap_ratio = len(matched_keywords) / len(industry_keywords) if industry_keywords else 0

        score = min(overlap_ratio * 100 * 1.5, 100.0)
        score = max(score, 20.0)  # Floor at 20 — no experience still gets some score

        if matched_keywords:
            strength = "strong" if overlap_ratio > 0.5 else "moderate"
            evidence.append(
                EvidenceItem(
                    category="industry",
                    claim=f"Industry keyword overlap: {len(matched_keywords)}/{len(industry_keywords)}",
                    cv_excerpt=f"Matching terms: {', '.join(matched_keywords[:5])}",
                    jd_excerpt=f"Industry keywords: {', '.join(industry_keywords[:5])}",
                    strength=strength,
                    score_contribution=0.0,
                )
            )
        else:
            evidence.append(
                EvidenceItem(
                    category="industry",
                    claim="Limited industry overlap detected",
                    cv_excerpt=f"CV roles: {', '.join(cv_titles[:3])}",
                    jd_excerpt=f"Industry keywords: {', '.join(industry_keywords[:5])}",
                    strength="weak",
                    score_contribution=0.0,
                )
            )

        return score

    def _compute_framing_score(
        self,
        cv: ParsedCV,
        jd_title: str,
        jd_text: str,
        evidence: list[EvidenceItem],
    ) -> float | None:
        """Score how well CV bullet framing aligns with the role type."""
        # Collect all framing categories across experience entries
        categories: list[str] = []
        for exp in cv.experience:
            if exp.bullet_framing:
                categories.extend(bf.category for bf in exp.bullet_framing)

        if not categories:
            return None  # No framing data — skip

        role_type = _detect_role_type(jd_title, jd_text)
        weights = _FRAMING_ALIGNMENT.get(role_type, _FRAMING_ALIGNMENT["ic"])

        total = 0.0
        for cat in categories:
            total += weights.get(cat, 0.1)
        avg = total / len(categories)

        score = round(min(avg * 100, 100.0), 2)

        # Add evidence
        dominant = max(set(categories), key=categories.count)
        strength = "strong" if score >= 70 else ("moderate" if score >= 40 else "weak")
        evidence.append(
            EvidenceItem(
                category="experience",
                claim=f"CV framing is {dominant}-focused "
                f"({'well aligned' if score >= 60 else 'misaligned'} with {role_type} role)",
                cv_excerpt=f"Dominant framing: {dominant} "
                f"({categories.count(dominant)}/{len(categories)} bullets)",
                jd_excerpt=f"Role type: {role_type}",
                strength=strength,
                score_contribution=0.0,
            )
        )

        return score


def _extract_industry_keywords(text: str) -> list[str]:
    """Extract industry-relevant keywords from JD text."""
    # Common industry domains
    domains = [
        "fintech",
        "finance",
        "banking",
        "healthcare",
        "health",
        "e-commerce",
        "ecommerce",
        "retail",
        "saas",
        "b2b",
        "b2c",
        "edtech",
        "education",
        "logistics",
        "supply chain",
        "cybersecurity",
        "security",
        "media",
        "entertainment",
        "gaming",
        "social",
        "travel",
        "hospitality",
        "insurance",
        "real estate",
        "proptech",
        "biotech",
        "pharma",
        "automotive",
        "manufacturing",
        "energy",
        "sustainability",
        "agriculture",
        "agritech",
        "telecommunications",
        "telecom",
        "government",
        "defense",
        "nonprofit",
        "legal",
        "legaltech",
        "construction",
        "food",
        "foodtech",
    ]

    return [d for d in domains if d in text]
