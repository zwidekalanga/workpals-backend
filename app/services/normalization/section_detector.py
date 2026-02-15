import re

from app.services.normalization.schemas import DetectedSection

# Canonical section types → keyword variants
SECTION_KEYWORDS: dict[str, list[str]] = {
    "responsibilities": [
        "responsibilities",
        "key responsibilities",
        "what you'll do",
        "what you will do",
        "your role",
        "the role",
        "role description",
        "job duties",
        "duties",
        "duties and responsibilities",
        "core responsibilities",
        "primary responsibilities",
        "day to day",
        "day-to-day",
        "your day-to-day",
        "what you'll be doing",
        "what will you do",
        "in this role you will",
        "you will be responsible for",
        "as a .+ you will",
        "your impact",
        "what you'll work on",
        "about the role",
        "the opportunity",
        "role overview",
        "key duties",
        "essential duties",
        "major responsibilities",
    ],
    "requirements": [
        "requirements",
        "qualifications",
        "what you'll need",
        "what you need",
        "what we're looking for",
        "what we are looking for",
        "minimum qualifications",
        "required qualifications",
        "basic qualifications",
        "must have",
        "must-have",
        "essential requirements",
        "who you are",
        "you have",
        "you should have",
        "your background",
        "required skills",
        "requirements of the role",
        "required experience",
        "essential skills",
        "key requirements",
        "prerequisites",
    ],
    "preferred": [
        "preferred qualifications",
        "nice to have",
        "nice-to-have",
        "bonus points",
        "preferred",
        "desired qualifications",
        "additional qualifications",
        "preferred skills",
        "it's a plus if",
        "extra credit",
        "bonus qualifications",
        "ideal candidate",
        "additionally",
        "preferred experience",
        "good to have",
        "good-to-have",
        "plus if you have",
    ],
    "benefits": [
        "benefits",
        "perks",
        "what we offer",
        "compensation",
        "compensation and benefits",
        "salary and benefits",
        "total rewards",
        "rewards",
        "our benefits",
        "perks and benefits",
        "why join us",
        "what's in it for you",
        "employee benefits",
        "how we take care of you",
        "benefits & perks",
    ],
    "about_company": [
        "about us",
        "about the company",
        "about",
        "who we are",
        "company overview",
        "our company",
        "company description",
        "about the team",
        "about our team",
        "our story",
        "our mission",
        "meet the team",
        "the company",
        "introduction",
    ],
    "culture": [
        "culture",
        "our culture",
        "company culture",
        "our values",
        "values",
        "work environment",
        "team culture",
        "life at",
        "working at",
        "what it's like to work here",
        "our philosophy",
        "diversity",
        "inclusion",
        "dei",
    ],
    "skills": [
        "skills",
        "technical skills",
        "required skills",
        "key skills",
        "skill requirements",
        "technologies",
        "tech stack",
        "tools",
        "tools and technologies",
        "tools & technologies",
        "technology stack",
        "what you'll use",
        "your toolkit",
    ],
    "education": [
        "education",
        "education requirements",
        "educational requirements",
        "degree requirements",
        "academic requirements",
        "education and experience",
        "academic background",
    ],
    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "relevant experience",
        "years of experience",
        "experience required",
        "industry experience",
    ],
}

# Header detection regex patterns
# NOTE: Use [ \t] instead of \s in character classes to avoid matching across newlines
HEADER_PATTERNS = [
    # ALL CAPS: "RESPONSIBILITIES"
    re.compile(r"^([A-Z][A-Z \t&/,]{2,})$", re.MULTILINE),
    # Title Case with colon: "Responsibilities:"
    re.compile(r"^([A-Z][a-zA-Z \t''\-&/,]+):[ \t]*$", re.MULTILINE),
    # Title Case standalone line (no colon)
    re.compile(r"^([A-Z][a-zA-Z \t''\-&/,]{2,})$", re.MULTILINE),
    # Bold markdown: "**Responsibilities**"
    re.compile(r"^\*\*(.+?)\*\*[ \t]*:?[ \t]*$", re.MULTILINE),
    # Numbered: "1. Responsibilities"
    re.compile(r"^\d+[\.\)]\s*(.+)$", re.MULTILINE),
    # Emoji-prefixed: "🎯 Responsibilities"
    re.compile(r"^[\U0001f300-\U0001f9ff\u2600-\u26ff\u2700-\u27bf]+\s*(.+)$", re.MULTILINE),
]

# Implicit section detection: phrases that imply a section without explicit headers
IMPLICIT_PATTERNS: dict[str, list[re.Pattern]] = {
    "responsibilities": [
        re.compile(
            r"(?:you\s+will|you'll)\s+(?:be\s+)?(?:responsible|working|building|developing|leading|managing|designing|creating)",
            re.IGNORECASE,
        ),
        re.compile(r"(?:in\s+this\s+role|as\s+(?:a|an)\s+\w+),?\s+you", re.IGNORECASE),
    ],
    "requirements": [
        re.compile(r"(?:you\s+have|you'll\s+need|you\s+should\s+have|you\s+bring)", re.IGNORECASE),
        re.compile(r"(?:must\s+have|required|minimum)\s+\d+\+?\s+years?", re.IGNORECASE),
    ],
}


class SectionDetector:
    """Detect sections in JD text using keyword matching and structural patterns."""

    def detect(self, text: str) -> list[DetectedSection]:
        """Detect sections in the given text.

        Uses a three-pass approach:
        1. Exact header match (confidence 0.90-0.95)
        2. Substring/fuzzy header match (confidence 0.50-0.85)
        3. Implicit detection from content patterns (confidence 0.30-0.40)
        """
        if not text or not text.strip():
            return []

        sections: list[DetectedSection] = []

        # Pass 1 & 2: Header-based detection
        header_sections = self._detect_by_headers(text)
        for section in header_sections:
            sections.append(section)

        # Pass 3: Implicit detection (only for sections not already found)
        found_names = {s.name for s in sections}
        implicit_sections = self._detect_implicit(text, found_names)
        sections.extend(implicit_sections)

        return sections

    def _detect_by_headers(self, text: str) -> list[DetectedSection]:
        """Detect sections by matching header lines against keyword variants."""
        # Find all header candidates using regex patterns
        header_matches: list[tuple[str, int, int]] = []

        for pattern in HEADER_PATTERNS:
            for match in pattern.finditer(text):
                header_text = match.group(1).strip()
                start = match.start()
                end = match.end()
                header_matches.append((header_text, start, end))

        # Sort by position in text
        header_matches.sort(key=lambda x: x[1])

        # Deduplicate: if two matches overlap (same start position ± 5 chars), keep the first
        deduped: list[tuple[str, int, int]] = []
        for match in header_matches:
            if deduped and abs(match[1] - deduped[-1][1]) < 5:
                continue
            deduped.append(match)
        header_matches = deduped

        # First pass: match headers to canonical section names, keeping only recognized ones
        matched: list[tuple[str, float, int, int]] = []  # (section_name, confidence, start, end)
        for header_text, start, end in header_matches:
            section_name, confidence = self._match_header(header_text)
            if section_name:
                matched.append((section_name, confidence, start, end))

        # Second pass: calculate content ranges using only matched section headers
        sections: list[DetectedSection] = []
        for i, (section_name, confidence, _start, end) in enumerate(matched):
            content_start = end
            content_end = matched[i + 1][2] if i + 1 < len(matched) else len(text)

            content = text[content_start:content_end].strip()
            if not content:
                continue

            sections.append(
                DetectedSection(
                    name=section_name,
                    content=content,
                    confidence=confidence,
                    detection_method="rule_based",
                )
            )

        return sections

    def _match_header(self, header_text: str) -> tuple[str | None, float]:
        """Match a header string to a canonical section name.

        Returns (section_name, confidence) or (None, 0.0).
        """
        normalized = header_text.lower().strip().rstrip(":")

        # Pass 1: Exact match
        for section_name, keywords in SECTION_KEYWORDS.items():
            for keyword in keywords:
                if normalized == keyword.lower():
                    return section_name, 0.95

        # Pass 2: Substring match
        for section_name, keywords in SECTION_KEYWORDS.items():
            for keyword in keywords:
                kw_lower = keyword.lower()
                if kw_lower in normalized or normalized in kw_lower:
                    # Confidence based on how close the match is
                    ratio = min(len(normalized), len(kw_lower)) / max(
                        len(normalized), len(kw_lower)
                    )
                    confidence = 0.50 + (ratio * 0.35)  # 0.50-0.85 range
                    return section_name, confidence

        return None, 0.0

    def _detect_implicit(self, text: str, already_found: set[str]) -> list[DetectedSection]:
        """Detect sections from content patterns when no explicit headers exist."""
        sections: list[DetectedSection] = []

        for section_name, patterns in IMPLICIT_PATTERNS.items():
            if section_name in already_found:
                continue

            for pattern in patterns:
                match = pattern.search(text)
                if match:
                    # Extract surrounding context (the paragraph containing the match)
                    para_start = text.rfind("\n\n", 0, match.start())
                    para_start = para_start + 2 if para_start != -1 else 0
                    para_end = text.find("\n\n", match.end())
                    para_end = para_end if para_end != -1 else len(text)

                    content = text[para_start:para_end].strip()
                    if content:
                        sections.append(
                            DetectedSection(
                                name=section_name,
                                content=content,
                                confidence=0.35,
                                detection_method="rule_based",
                            )
                        )
                    break  # One match per section type is enough

        return sections
