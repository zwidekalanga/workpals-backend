import pytest

from app.services.normalization.tone_detector import ToneDetector


@pytest.fixture
def detector():
    return ToneDetector()


FORMAL_JD = """
The successful candidate will be responsible for the design and implementation
of enterprise-grade software solutions. Applicants must possess a minimum of
5 years of relevant experience. The incumbent shall work closely with
cross-functional stakeholders to deliver requisite functionality.
Duties include architectural design, code review, and technical documentation.
"""

FRIENDLY_JD = """
We're super excited to find our next amazing team member! 🎉
You'll love working with us — we're a fun, passionate team that
builds awesome products. Come join us! We'd love to hear from you!
If you're stoked about building cool things, this is the role for you!
"""

TECHNICAL_JD = """
Design and implement scalable microservices architecture handling 10K+ RPS.
Build distributed systems with eventual consistency and sharding strategies.
Develop CI/CD pipelines using Kubernetes, Docker, and Terraform.
Optimize latency and throughput for our GraphQL API and gRPC services.
Implement observability using Prometheus, Grafana, and distributed tracing.
"""

STARTUP_JD = """
We're an early-stage startup (Series A) looking for a scrappy engineer
who can wear many hats. You'll be building from scratch — greenfield
development where you ship fast and iterate quickly. We move fast,
break things, and disrupt the industry. Equity and stock options included.
"""


class TestToneDetection:
    def test_formal_jd(self, detector):
        tone, confidence = detector.detect(FORMAL_JD)
        assert tone == "formal"
        assert confidence >= 0.3

    def test_friendly_jd(self, detector):
        tone, confidence = detector.detect(FRIENDLY_JD)
        assert tone == "friendly"
        assert confidence >= 0.3

    def test_technical_jd(self, detector):
        tone, confidence = detector.detect(TECHNICAL_JD)
        assert tone == "technical"
        assert confidence >= 0.3

    def test_startup_jd(self, detector):
        tone, confidence = detector.detect(STARTUP_JD)
        assert tone == "startup_casual"
        assert confidence >= 0.3


class TestConfidence:
    def test_confidence_in_valid_range(self, detector):
        for text in [FORMAL_JD, FRIENDLY_JD, TECHNICAL_JD, STARTUP_JD]:
            _, confidence = detector.detect(text)
            assert 0.0 <= confidence <= 1.0

    def test_strong_signal_has_higher_confidence(self, detector):
        _, strong_confidence = detector.detect(TECHNICAL_JD)
        _, weak_confidence = detector.detect("A short generic job posting.")
        assert strong_confidence >= weak_confidence


class TestEdgeCases:
    def test_empty_text(self, detector):
        tone, confidence = detector.detect("")
        assert tone == "formal"
        assert confidence == 0.3

    def test_returns_valid_tone(self, detector):
        tone, _ = detector.detect("Some text about a job")
        assert tone in ("formal", "friendly", "technical", "startup_casual")
