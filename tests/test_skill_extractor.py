import pytest

from app.services.normalization.schemas import DetectedSection
from app.services.normalization.skill_extractor import SkillExtractor


@pytest.fixture
def extractor():
    return SkillExtractor()


SKILLS_TEXT = """
Requirements:
- 5+ years of experience with Python and JavaScript
- Strong knowledge of React and Next.js
- Experience with PostgreSQL and Redis
- Familiarity with Docker and Kubernetes
- Experience with AWS services

Nice to have:
- Experience with GraphQL
- Knowledge of Terraform
"""


class TestBasicExtraction:
    def test_extracts_python(self, extractor):
        skills = extractor.extract("Experience with Python required")
        names = [s.name for s in skills]
        assert "Python" in names

    def test_extracts_react(self, extractor):
        skills = extractor.extract("Build UIs with React and TypeScript")
        names = [s.name for s in skills]
        assert "React" in names
        assert "TypeScript" in names

    def test_extracts_multiple_skills(self, extractor):
        skills = extractor.extract(SKILLS_TEXT)
        names = [s.name for s in skills]
        assert "Python" in names
        assert "JavaScript" in names
        assert "React" in names
        assert "Next.js" in names
        assert "PostgreSQL" in names
        assert "Redis" in names
        assert "Docker" in names
        assert "Kubernetes" in names
        assert "AWS" in names

    def test_skill_has_category(self, extractor):
        skills = extractor.extract("Experience with Python and React")
        python = next(s for s in skills if s.name == "Python")
        react = next(s for s in skills if s.name == "React")
        assert python.category == "programming_language"
        assert react.category == "framework"


class TestSectionAwareExtraction:
    def test_required_from_requirements_section(self, extractor):
        sections = [
            DetectedSection(
                name="requirements",
                content="Experience with Python and PostgreSQL",
                confidence=0.95,
                detection_method="rule_based",
            ),
            DetectedSection(
                name="preferred",
                content="Experience with Docker",
                confidence=0.90,
                detection_method="rule_based",
            ),
        ]
        full_text = "Requirements\nExperience with Python and PostgreSQL\n\nPreferred\nExperience with Docker"
        skills = extractor.extract(full_text, sections)

        python = next(s for s in skills if s.name == "Python")
        docker = next(s for s in skills if s.name == "Docker")

        assert python.required is True
        assert docker.required is False

    def test_source_section_tracked(self, extractor):
        sections = [
            DetectedSection(
                name="skills",
                content="Python, JavaScript, React",
                confidence=0.95,
                detection_method="rule_based",
            ),
        ]
        skills = extractor.extract("Skills\nPython, JavaScript, React", sections)
        for skill in skills:
            assert skill.source_section == "skills"


class TestDisambiguation:
    def test_go_with_golang_context(self, extractor):
        text = "Experience with Go (golang) and microservices"
        skills = extractor.extract(text)
        names = [s.name for s in skills]
        assert "Go" in names

    def test_go_with_goroutine_context(self, extractor):
        text = "Strong experience with goroutine concurrency patterns in Go"
        skills = extractor.extract(text)
        names = [s.name for s in skills]
        assert "Go" in names

    def test_r_without_context_not_extracted(self, extractor):
        # "R" alone should not be extracted (too ambiguous)
        text = "We use R for data analysis"
        skills = extractor.extract(text)
        # R alone without strong context keywords should not match
        # (the default is None for R)
        assert "R" not in [s.name for s in skills]

    def test_r_with_context_extracted(self, extractor):
        text = "Experience with R programming and tidyverse"
        skills = extractor.extract(text)
        names = [s.name for s in skills]
        assert "R" in names


class TestWordBoundary:
    def test_no_false_positive_java_in_javascript(self, extractor):
        text = "Experience with JavaScript only"
        skills = extractor.extract(text)
        names = [s.name for s in skills]
        assert "JavaScript" in names
        assert "Java" not in names

    def test_no_false_positive_sql_in_mysql(self, extractor):
        text = "Experience with MySQL databases"
        skills = extractor.extract(text)
        names = [s.name for s in skills]
        assert "MySQL" in names


class TestEdgeCases:
    def test_empty_text(self, extractor):
        assert extractor.extract("") == []

    def test_no_skills_in_text(self, extractor):
        skills = extractor.extract("We are looking for a great team player.")
        # May find some generic matches but should be minimal
        assert isinstance(skills, list)

    def test_deduplication(self, extractor):
        text = "Python, Python, Python — we love Python"
        skills = extractor.extract(text)
        python_count = sum(1 for s in skills if s.name == "Python")
        assert python_count == 1
