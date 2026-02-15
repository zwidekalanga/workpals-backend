import pytest

from app.services.normalization.section_detector import SectionDetector


@pytest.fixture
def detector():
    return SectionDetector()


STANDARD_JD = """Software Engineer

About Us
We build great software for financial institutions.

Responsibilities
- Design and implement backend services
- Write clean, maintainable code
- Participate in code reviews

Requirements
- 3+ years of experience with Python
- Strong understanding of REST APIs
- Experience with PostgreSQL

Preferred Qualifications
- Experience with Docker and Kubernetes
- Knowledge of CI/CD pipelines

Benefits
- Competitive salary
- Health insurance
- Remote work options
"""

NONSTANDARD_JD = """Senior Backend Developer

Who We Are
A fast-growing fintech startup.

What You'll Do
You will be responsible for building microservices and scaling our platform.
Lead technical design discussions.

What You'll Need
5+ years of experience with backend development.
Strong experience with Python and Go.

Nice to Have
Experience with Kafka and event-driven architecture.
"""

IMPLICIT_JD = """Backend Developer at TechCorp

Join our team to build the next generation platform.

You will be responsible for designing APIs, building microservices,
and mentoring junior developers.

You should have 3+ years of experience with Python,
strong problem-solving skills, and experience with cloud platforms.

We offer competitive salary and great benefits.
"""


class TestStandardHeaders:
    def test_detects_responsibilities(self, detector):
        sections = detector.detect(STANDARD_JD)
        names = [s.name for s in sections]
        assert "responsibilities" in names

    def test_detects_requirements(self, detector):
        sections = detector.detect(STANDARD_JD)
        names = [s.name for s in sections]
        assert "requirements" in names

    def test_detects_preferred(self, detector):
        sections = detector.detect(STANDARD_JD)
        names = [s.name for s in sections]
        assert "preferred" in names

    def test_detects_benefits(self, detector):
        sections = detector.detect(STANDARD_JD)
        names = [s.name for s in sections]
        assert "benefits" in names

    def test_detects_about_company(self, detector):
        sections = detector.detect(STANDARD_JD)
        names = [s.name for s in sections]
        assert "about_company" in names

    def test_high_confidence_for_exact_match(self, detector):
        sections = detector.detect(STANDARD_JD)
        responsibilities = next(s for s in sections if s.name == "responsibilities")
        assert responsibilities.confidence >= 0.90

    def test_sections_have_content(self, detector):
        sections = detector.detect(STANDARD_JD)
        for section in sections:
            assert len(section.content) > 0

    def test_detection_method_is_rule_based(self, detector):
        sections = detector.detect(STANDARD_JD)
        for section in sections:
            assert section.detection_method == "rule_based"


class TestNonStandardHeaders:
    def test_detects_what_youll_do_as_responsibilities(self, detector):
        sections = detector.detect(NONSTANDARD_JD)
        names = [s.name for s in sections]
        assert "responsibilities" in names

    def test_detects_what_youll_need_as_requirements(self, detector):
        sections = detector.detect(NONSTANDARD_JD)
        names = [s.name for s in sections]
        assert "requirements" in names

    def test_detects_nice_to_have_as_preferred(self, detector):
        sections = detector.detect(NONSTANDARD_JD)
        names = [s.name for s in sections]
        assert "preferred" in names


class TestImplicitSections:
    def test_detects_implicit_responsibilities(self, detector):
        sections = detector.detect(IMPLICIT_JD)
        names = [s.name for s in sections]
        assert "responsibilities" in names

    def test_detects_implicit_requirements(self, detector):
        sections = detector.detect(IMPLICIT_JD)
        names = [s.name for s in sections]
        assert "requirements" in names

    def test_implicit_has_lower_confidence(self, detector):
        sections = detector.detect(IMPLICIT_JD)
        implicit = [s for s in sections if s.confidence < 0.5]
        assert len(implicit) > 0


class TestEdgeCases:
    def test_empty_text(self, detector):
        assert detector.detect("") == []

    def test_no_sections_found(self, detector):
        result = detector.detect("Just some random text without any structure")
        # May find implicit sections or none
        assert isinstance(result, list)

    def test_all_caps_headers(self, detector):
        text = "RESPONSIBILITIES\n- Do things\n\nREQUIREMENTS\n- Know things"
        sections = detector.detect(text)
        names = [s.name for s in sections]
        assert "responsibilities" in names
        assert "requirements" in names

    def test_colon_headers(self, detector):
        text = "Responsibilities:\nBuild software\n\nRequirements:\n3 years experience"
        sections = detector.detect(text)
        names = [s.name for s in sections]
        assert "responsibilities" in names
        assert "requirements" in names
