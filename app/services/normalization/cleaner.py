import html
import re
import unicodedata
from typing import ClassVar


class JDCleaner:
    """Clean raw JD text: HTML entities, unicode, whitespace, boilerplate."""

    # Patterns for boilerplate removal
    _EEO_PATTERNS: ClassVar[list[re.Pattern[str]]] = [
        re.compile(
            r"(?:equal\s+opportunity|eeo|affirmative\s+action|"
            r"we\s+(?:are|\'re)\s+(?:an?\s+)?equal|"
            r"does\s+not\s+discriminate|"
            r"without\s+regard\s+to\s+race|"
            r"all\s+qualified\s+(?:applicants|candidates)\s+will\s+receive)"
            r".*?(?:\n\n|\Z)",
            re.IGNORECASE | re.DOTALL,
        ),
    ]

    _LEGAL_PATTERNS: ClassVar[list[re.Pattern[str]]] = [
        re.compile(
            r"(?:disclaimer|legal\s+notice|privacy\s+(?:policy|notice)|"
            r"terms\s+(?:of|and)\s+(?:use|service)|"
            r"cookie\s+(?:policy|notice))"
            r".*?(?:\n\n|\Z)",
            re.IGNORECASE | re.DOTALL,
        ),
    ]

    _HOW_TO_APPLY_PATTERNS: ClassVar[list[re.Pattern[str]]] = [
        re.compile(
            r"(?:how\s+to\s+apply|to\s+apply|apply\s+(?:now|here|today|online)|"
            r"submit\s+your\s+(?:application|resume|cv)|"
            r"click\s+(?:here|below)\s+to\s+apply)"
            r".*?(?:\n\n|\Z)",
            re.IGNORECASE | re.DOTALL,
        ),
    ]

    _PLATFORM_NOISE_PATTERNS: ClassVar[list[re.Pattern[str]]] = [
        # LinkedIn artifacts
        re.compile(
            r"(?:show\s+more|show\s+less|see\s+more|see\s+less)\s*$", re.IGNORECASE | re.MULTILINE
        ),
        re.compile(
            r"(?:seniority\s+level|employment\s+type|job\s+function|industries)\s*:\s*.*$",
            re.IGNORECASE | re.MULTILINE,
        ),
        re.compile(r"(?:posted|reposted)\s+\d+\s+(?:day|week|month|hour)s?\s+ago", re.IGNORECASE),
        # Indeed artifacts
        re.compile(r"(?:report\s+job|save\s+this\s+job|not\s+interested)", re.IGNORECASE),
        re.compile(r"(?:urgently?\s+hiring|responsive\s+employer|easily\s+apply)", re.IGNORECASE),
        # Generic job board noise
        re.compile(r"(?:share\s+this\s+job|email\s+this\s+job|print\s+this\s+job)", re.IGNORECASE),
    ]

    # Smart quote and typographic character replacements
    _TYPOGRAPHIC_MAP: ClassVar[dict[str, str]] = {
        "\u2018": "'",  # left single quote
        "\u2019": "'",  # right single quote
        "\u201c": '"',  # left double quote
        "\u201d": '"',  # right double quote
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2026": "...",  # ellipsis
        "\u00a0": " ",  # non-breaking space
        "\u200b": "",  # zero-width space
        "\u200c": "",  # zero-width non-joiner
        "\u200d": "",  # zero-width joiner
        "\ufeff": "",  # byte order mark
    }

    def clean(self, text: str) -> str:
        """Clean raw JD text for normalization."""
        if not text or not text.strip():
            return ""

        result = text

        # 1. HTML entity decoding (double-unescape for nested entities)
        result = html.unescape(html.unescape(result))

        # 2. Strip HTML tags if present
        result = re.sub(r"<[^>]+>", " ", result)

        # 3. Unicode normalization (NFKC)
        result = unicodedata.normalize("NFKC", result)

        # 4. Smart quote / typographic character replacement
        for char, replacement in self._TYPOGRAPHIC_MAP.items():
            result = result.replace(char, replacement)

        # 5. Platform-specific noise removal
        for pattern in self._PLATFORM_NOISE_PATTERNS:
            result = pattern.sub("", result)

        # 6. Boilerplate removal
        for pattern in self._EEO_PATTERNS:
            result = pattern.sub("", result)
        for pattern in self._LEGAL_PATTERNS:
            result = pattern.sub("", result)
        for pattern in self._HOW_TO_APPLY_PATTERNS:
            result = pattern.sub("", result)

        # 7. Whitespace normalization (preserve paragraph breaks)
        # Normalize line endings
        result = result.replace("\r\n", "\n").replace("\r", "\n")
        # Collapse multiple spaces within lines
        result = re.sub(r"[ \t]+", " ", result)
        # Normalize paragraph breaks: 3+ newlines → 2
        result = re.sub(r"\n{3,}", "\n\n", result)
        # Strip leading/trailing whitespace per line
        result = "\n".join(line.strip() for line in result.split("\n"))
        # Strip leading/trailing whitespace overall
        return result.strip()
