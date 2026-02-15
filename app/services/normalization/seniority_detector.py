import re
from typing import Any

# Seniority levels from intern to executive
SENIORITY_LEVELS = [
    "intern",
    "junior",
    "mid",
    "senior",
    "staff",
    "principal",
    "lead",
    "manager",
    "director",
    "vp",
    "executive",
]

# Title keywords → seniority level (3x weight)
TITLE_KEYWORDS: dict[str, list[str]] = {
    "intern": ["intern", "internship", "trainee", "apprentice", "co-op", "coop"],
    "junior": ["junior", "jr", "entry level", "entry-level", "associate", "graduate"],
    "mid": ["mid-level", "mid level", "intermediate"],
    "senior": ["senior", "sr", "experienced"],
    "staff": ["staff"],
    "principal": ["principal", "distinguished", "fellow"],
    "lead": ["lead", "tech lead", "team lead", "engineering lead"],
    "manager": ["manager", "engineering manager", "em"],
    "director": ["director", "senior director", "group director"],
    "vp": ["vp", "vice president", "vice-president", "svp", "evp"],
    "executive": ["cto", "ceo", "cio", "coo", "chief", "c-level", "c-suite", "head of"],
}

# Experience patterns → estimated level (2x weight)
EXPERIENCE_PATTERNS = [
    (re.compile(r"(\d+)\+?\s*(?:to\s*\d+\s*)?years?", re.IGNORECASE), None),
    (re.compile(r"(\d+)\s*-\s*(\d+)\s*years?", re.IGNORECASE), None),
    (re.compile(r"(?:over|more\s+than|at\s+least)\s+(\d+)\s*years?", re.IGNORECASE), None),
    (re.compile(r"minimum\s+(?:of\s+)?(\d+)\s*years?", re.IGNORECASE), None),
]

# Responsibility scope keywords → seniority (1x weight)
SCOPE_KEYWORDS: dict[str, list[str]] = {
    "intern": ["learn", "assist", "support", "shadow"],
    "junior": ["contribute", "participate", "collaborate with team"],
    "mid": ["own", "implement", "develop features", "work independently"],
    "senior": [
        "architect",
        "mentor",
        "design systems",
        "technical decisions",
        "code review",
        "cross-functional",
        "stakeholders",
    ],
    "staff": [
        "technical vision",
        "multiple teams",
        "organization-wide",
        "technical strategy",
        "influence direction",
    ],
    "principal": [
        "company-wide",
        "industry",
        "thought leadership",
        "technical roadmap",
        "define standards",
    ],
    "lead": ["lead a team", "manage engineers", "people management", "direct reports"],
    "manager": [
        "manage a team",
        "hiring",
        "performance reviews",
        "career development",
        "team building",
        "headcount",
    ],
    "director": [
        "multiple teams",
        "department",
        "org-level",
        "budget",
        "strategic direction",
        "executive stakeholders",
    ],
    "vp": [
        "division",
        "company strategy",
        "board",
        "p&l",
        "executive team",
    ],
    "executive": [
        "company vision",
        "investor",
        "board of directors",
        "company-wide strategy",
    ],
}


def _years_to_level(years: int) -> str:
    """Map years of experience to seniority level."""
    if years <= 0:
        return "intern"
    if years <= 2:
        return "junior"
    if years <= 4:
        return "mid"
    if years <= 7:
        return "senior"
    if years <= 10:
        return "staff"
    if years <= 15:
        return "principal"
    return "executive"


class SeniorityDetector:
    """Detect seniority level from JD text using title, experience, and scope signals."""

    def detect(self, text: str) -> tuple[str, float]:
        """Detect the seniority level and confidence.

        Returns:
            (level, confidence) where level is one of SENIORITY_LEVELS.
        """
        if not text or not text.strip():
            return "mid", 0.2  # default

        scores: dict[str, float] = dict.fromkeys(SENIORITY_LEVELS, 0.0)
        text_lower = text.lower()

        # Signal 1: Title keywords (3x weight)
        title_found = False
        for level, keywords in TITLE_KEYWORDS.items():
            for keyword in keywords:
                # Use word boundary matching
                pattern = re.compile(r"\b" + re.escape(keyword) + r"\b", re.IGNORECASE)
                matches = pattern.findall(text)
                if matches:
                    scores[level] += len(matches) * 3.0
                    title_found = True

        # Signal 2: Years of experience (2x weight)
        years_found = self._extract_years(text)
        if years_found is not None:
            level = _years_to_level(years_found)
            scores[level] += 2.0
            # Also boost adjacent levels slightly
            idx = SENIORITY_LEVELS.index(level)
            if idx > 0:
                scores[SENIORITY_LEVELS[idx - 1]] += 0.5
            if idx < len(SENIORITY_LEVELS) - 1:
                scores[SENIORITY_LEVELS[idx + 1]] += 0.5

        # Signal 3: Responsibility scope (1x weight)
        for level, keywords in SCOPE_KEYWORDS.items():
            for keyword in keywords:
                if keyword.lower() in text_lower:
                    scores[level] += 1.0

        # Determine best level
        total = sum(scores.values())
        if total == 0:
            return "mid", 0.2  # default

        best_level = max(scores, key=scores.get)  # type: ignore[arg-type]
        best_score = scores[best_level]

        # Confidence calculation
        confidence = min(best_score / max(total, 1), 1.0)
        # Scale to 0.25-0.95 range based on signal strength
        confidence = 0.25 + (confidence * 0.70)

        # Boost confidence if multiple signal types agree
        if title_found and years_found is not None:
            confidence = min(confidence + 0.10, 0.95)

        return best_level, round(confidence, 2)

    def _extract_years(self, text: str) -> int | None:
        """Extract the most prominent years-of-experience number from text."""
        years: list[int] = []

        for pattern, _ in EXPERIENCE_PATTERNS:
            for match in pattern.finditer(text):
                groups: tuple[Any, ...] = match.groups()
                if len(groups) >= 2 and groups[1] is not None:
                    # Range like "3-5 years" → take the lower bound
                    years.append(int(groups[0]))
                elif len(groups) >= 1 and groups[0] is not None:
                    years.append(int(groups[0]))

        if not years:
            return None

        # Return the maximum years mentioned (most restrictive requirement)
        return max(years)
