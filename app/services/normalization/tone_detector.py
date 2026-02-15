import re

# Signal dictionaries for each tone dimension
TONE_SIGNALS: dict[str, dict] = {
    "formal": {
        "keywords": [
            "shall",
            "hereby",
            "pursuant",
            "thereof",
            "herein",
            "requisite",
            "aforementioned",
            "commensurate",
            "incumbent",
            "duly",
            "furnish",
            "expeditious",
            "henceforth",
            "notwithstanding",
            "cognizant",
        ],
        "patterns": [
            re.compile(
                r"\b(?:the\s+successful\s+candidate|the\s+ideal\s+candidate)\b", re.IGNORECASE
            ),
            re.compile(r"\b(?:applicants?\s+(?:must|shall|should))\b", re.IGNORECASE),
            re.compile(r"\b(?:duties\s+(?:include|encompass))\b", re.IGNORECASE),
        ],
    },
    "friendly": {
        "keywords": [
            "awesome",
            "amazing",
            "excited",
            "love",
            "passion",
            "fun",
            "cool",
            "vibe",
            "tribe",
            "family",
            "rockstar",
            "ninja",
            "guru",
            "wizard",
            "unicorn",
            "stoked",
            "pumped",
            "thrilled",
        ],
        "patterns": [
            re.compile(r"!", re.MULTILINE),  # Exclamation marks
            re.compile(r"\b(?:you'll\s+love|we'd\s+love)\b", re.IGNORECASE),
            re.compile(r"\b(?:come\s+join|join\s+us|hop\s+on)\b", re.IGNORECASE),
            re.compile(r"\b(?:we're\s+(?:looking|searching|hunting))\b", re.IGNORECASE),
        ],
    },
    "technical": {
        "keywords": [
            "architecture",
            "scalable",
            "microservices",
            "distributed",
            "latency",
            "throughput",
            "ci/cd",
            "pipeline",
            "containerization",
            "orchestration",
            "observability",
            "idempotent",
            "asynchronous",
            "concurrency",
            "sharding",
            "replication",
            "consensus",
            "eventual consistency",
            "infrastructure",
            "terraform",
            "kubernetes",
            "docker",
        ],
        "patterns": [
            re.compile(r"\b(?:\d+[KkMm]\+?\s+(?:rps|qps|requests?|users?|records?))\b"),
            re.compile(r"\b(?:(?:REST|gRPC|GraphQL)\s+API)\b", re.IGNORECASE),
            re.compile(r"\b(?:system\s+design|technical\s+design)\b", re.IGNORECASE),
        ],
    },
    "startup_casual": {
        "keywords": [
            "startup",
            "hustle",
            "scrappy",
            "fast-paced",
            "fast paced",
            "wearing many hats",
            "wear many hats",
            "greenfield",
            "ground up",
            "from scratch",
            "iterate",
            "ship",
            "move fast",
            "break things",
            "hack",
            "disrupt",
            "moonshot",
            "ambiguous",
            "zero to one",
            "0 to 1",
        ],
        "patterns": [
            re.compile(r"\b(?:series\s+[a-f]|seed\s+(?:stage|round|funded))\b", re.IGNORECASE),
            re.compile(
                r"\b(?:we're\s+(?:a\s+)?(?:small|early|young)\s+(?:team|company|startup))\b",
                re.IGNORECASE,
            ),
            re.compile(r"\b(?:equity|stock\s+options|esop)\b", re.IGNORECASE),
        ],
    },
}


class ToneDetector:
    """Detect the tone of a JD based on keyword signals and structural patterns."""

    def detect(self, text: str) -> tuple[str, float]:
        """Detect the dominant tone and confidence.

        Returns:
            (tone, confidence) where tone is one of:
            'formal', 'friendly', 'technical', 'startup_casual'
        """
        if not text or not text.strip():
            return "formal", 0.3  # default

        scores: dict[str, float] = {}

        for tone, signals in TONE_SIGNALS.items():
            score = 0.0

            # Keyword signals
            text_lower = text.lower()
            keyword_hits = sum(1 for kw in signals["keywords"] if kw.lower() in text_lower)
            score += keyword_hits * 1.0

            # Pattern signals
            for pattern in signals["patterns"]:
                matches = pattern.findall(text)
                score += len(matches) * 0.8

            scores[tone] = score

        # Structural adjustments
        scores = self._apply_structural_adjustments(text, scores)

        # Find the dominant tone
        total = sum(scores.values())
        if total == 0:
            return "formal", 0.3  # default when no signals detected

        best_tone = max(scores, key=scores.get)  # type: ignore[arg-type]
        best_score = scores[best_tone]

        # Confidence: how dominant the winning tone is
        confidence = min(best_score / max(total, 1), 1.0)
        # Scale to 0.3-0.95 range
        confidence = 0.3 + (confidence * 0.65)

        return best_tone, round(confidence, 2)

    def _apply_structural_adjustments(
        self, text: str, scores: dict[str, float]
    ) -> dict[str, float]:
        """Adjust scores based on structural text features."""
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]

        if sentences:
            # Passive voice density → formal
            passive_count = sum(
                1
                for s in sentences
                if re.search(r"\b(?:is|are|was|were|be|been|being)\s+\w+ed\b", s, re.IGNORECASE)
            )
            passive_ratio = passive_count / len(sentences)
            scores["formal"] += passive_ratio * 2.0

            # Contraction density → friendly or startup_casual
            contraction_count = sum(1 for s in sentences if re.search(r"\b\w+'\w+\b", s))
            contraction_ratio = contraction_count / len(sentences)
            scores["friendly"] += contraction_ratio * 1.5
            scores["startup_casual"] += contraction_ratio * 1.0

            # Exclamation marks → friendly
            exclamation_count = text.count("!")
            scores["friendly"] += min(exclamation_count * 0.5, 3.0)

            # Average sentence length: long sentences → formal
            avg_words = sum(len(s.split()) for s in sentences) / len(sentences)
            if avg_words > 25:
                scores["formal"] += 1.5
            elif avg_words < 12:
                scores["startup_casual"] += 0.5

        return scores
