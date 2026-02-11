import re
from dataclasses import dataclass

from app.services.parsing.models import ParseResult

# Common English words for readability check
_COMMON_WORDS = frozenset(
    [
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "have",
        "are",
        "was",
        "been",
        "will",
        "can",
        "has",
        "not",
        "but",
        "all",
        "were",
        "they",
        "their",
        "which",
        "would",
        "there",
        "about",
        "also",
        "into",
        "more",
        "other",
        "than",
        "some",
    ]
)

# Pattern that suggests garbled/corrupted text
_GARBLED_PATTERN = re.compile(r"[^\x20-\x7E\n\r\t]")

# Section heading patterns common in CVs/JDs
_SECTION_PATTERNS = re.compile(
    r"(?:experience|education|skills|summary|objective|responsibilities|"
    r"requirements|qualifications|about|contact|references|work history)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QualityScore:
    overall: float
    completeness: float
    readability: float
    structure: float


class ParseQualityScorer:
    """Scores the quality of parsed text from a document."""

    def score(self, result: ParseResult) -> QualityScore:
        completeness = self._score_completeness(result)
        readability = self._score_readability(result)
        structure = self._score_structure(result)

        overall = (completeness * 0.45) + (readability * 0.35) + (structure * 0.20)
        overall = round(min(max(overall, 0.0), 1.0), 4)

        return QualityScore(
            overall=overall,
            completeness=round(completeness, 4),
            readability=round(readability, 4),
            structure=round(structure, 4),
        )

    def _score_completeness(self, result: ParseResult) -> float:
        """Score based on word count — more content is generally better for CVs/JDs."""
        if result.word_count == 0:
            return 0.0
        if result.word_count < 20:
            return 0.2
        if result.word_count < 50:
            return 0.4
        if result.word_count < 100:
            return 0.6
        if result.word_count < 200:
            return 0.8
        return 1.0

    def _score_readability(self, result: ParseResult) -> float:
        """Score based on presence of common English words and absence of garbled text."""
        if result.word_count == 0:
            return 0.0

        words = result.text.lower().split()
        common_count = sum(1 for w in words if w in _COMMON_WORDS)
        common_ratio = common_count / len(words) if words else 0.0

        # Penalize garbled characters
        garbled_chars = len(_GARBLED_PATTERN.findall(result.text))
        garbled_ratio = garbled_chars / result.char_count if result.char_count else 0.0
        garbled_penalty = min(garbled_ratio * 5, 1.0)

        # Common words should make up ~10-25% of well-written English text
        readability = min(common_ratio / 0.10, 1.0)
        return max(readability - garbled_penalty, 0.0)

    def _score_structure(self, result: ParseResult) -> float:
        """Score based on section headings and paragraph structure."""
        if result.word_count == 0:
            return 0.0

        # Check for section headings
        headings_found = len(_SECTION_PATTERNS.findall(result.text))
        heading_score = min(headings_found / 3, 1.0)

        # Check for paragraph breaks (well-structured docs have multiple paragraphs)
        paragraphs = [p.strip() for p in result.text.split("\n\n") if p.strip()]
        paragraph_score = min(len(paragraphs) / 5, 1.0)

        return (heading_score * 0.6) + (paragraph_score * 0.4)
