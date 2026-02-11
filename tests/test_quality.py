from app.services.parsing.models import ParseResult
from app.services.parsing.quality import ParseQualityScorer


class TestParseQualityScorer:
    def setup_method(self):
        self.scorer = ParseQualityScorer()

    def test_good_cv_scores_high(self):
        result = ParseResult(
            text=(
                "John Doe\n\n"
                "Experience\n"
                "Software Engineer at Acme Corp for 3 years. "
                "Built backend services with Python and FastAPI. "
                "Collaborated with the team on API design and implementation. "
                "Managed deployments to AWS and maintained CI/CD pipelines.\n\n"
                "Education\n"
                "BS Computer Science from Stanford University.\n\n"
                "Skills\n"
                "Python, FastAPI, SQL, Docker, AWS, Redis, PostgreSQL. "
                "Strong experience with distributed systems and microservices."
            ),
            page_count=1,
            metadata={},
            file_type="pdf",
        )
        score = self.scorer.score(result)
        assert score.overall >= 0.5
        assert score.completeness >= 0.6
        assert score.readability >= 0.3

    def test_empty_text_scores_zero(self):
        result = ParseResult(
            text="",
            page_count=0,
            metadata={},
            file_type="txt",
        )
        score = self.scorer.score(result)
        assert score.overall == 0.0

    def test_short_text_scores_low(self):
        result = ParseResult(
            text="Hello world",
            page_count=1,
            metadata={},
            file_type="txt",
        )
        score = self.scorer.score(result)
        assert score.overall < 0.5

    def test_score_range(self):
        result = ParseResult(
            text="Some text with words that should produce a valid score range.",
            page_count=1,
            metadata={},
            file_type="txt",
        )
        score = self.scorer.score(result)
        assert 0.0 <= score.overall <= 1.0
        assert 0.0 <= score.completeness <= 1.0
        assert 0.0 <= score.readability <= 1.0
        assert 0.0 <= score.structure <= 1.0
