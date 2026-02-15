import pytest

from app.services.normalization.cleaner import JDCleaner


@pytest.fixture
def cleaner():
    return JDCleaner()


class TestHTMLCleaning:
    def test_strips_html_entities(self, cleaner):
        result = cleaner.clean("We&#39;re looking for a &amp; developer")
        assert "We're looking for a & developer" in result

    def test_double_unescapes_nested_entities(self, cleaner):
        result = cleaner.clean("Design &amp;amp; Build")
        assert "Design & Build" in result

    def test_strips_html_tags(self, cleaner):
        result = cleaner.clean("<p>Senior <strong>Engineer</strong></p>")
        assert "<p>" not in result
        assert "<strong>" not in result
        assert "Senior" in result
        assert "Engineer" in result


class TestUnicode:
    def test_normalizes_unicode_nfkc(self, cleaner):
        # ﬁ (fi ligature) should be normalized to "fi"
        result = cleaner.clean("proﬁcient in Python")
        assert "proficient" in result

    def test_replaces_smart_quotes(self, cleaner):
        result = cleaner.clean("\u201cHello\u201d and \u2018world\u2019")
        assert '"Hello"' in result
        assert "'world'" in result

    def test_replaces_em_dash(self, cleaner):
        result = cleaner.clean("Python \u2014 a great language")
        assert "Python - a great language" in result

    def test_removes_zero_width_chars(self, cleaner):
        result = cleaner.clean("Hello\u200bWorld")
        assert "HelloWorld" in result


class TestBoilerplateRemoval:
    def test_removes_eeo_statement(self, cleaner):
        text = (
            "Requirements:\nPython experience\n\n"
            "We are an equal opportunity employer. All qualified applicants will receive "
            "consideration for employment without regard to race, color, religion."
        )
        result = cleaner.clean(text)
        assert "Python experience" in result
        assert "equal opportunity" not in result

    def test_removes_how_to_apply(self, cleaner):
        text = "Skills:\nJava, Python\n\nHow to apply: Submit your resume through our portal."
        result = cleaner.clean(text)
        assert "Java, Python" in result
        assert "How to apply" not in result


class TestPlatformNoise:
    def test_removes_linkedin_artifacts(self, cleaner):
        text = "Great role\n\nshow more\nSeniority Level: Mid-Senior"
        result = cleaner.clean(text)
        assert "show more" not in result

    def test_removes_indeed_artifacts(self, cleaner):
        text = "Job Description\n\nUrgently Hiring\nBuild great software"
        result = cleaner.clean(text)
        assert "Urgently Hiring" not in result.replace("urgently hiring", "")


class TestWhitespace:
    def test_preserves_paragraph_breaks(self, cleaner):
        text = "First paragraph\n\nSecond paragraph"
        result = cleaner.clean(text)
        assert "\n\n" in result

    def test_collapses_excessive_newlines(self, cleaner):
        text = "First\n\n\n\n\nSecond"
        result = cleaner.clean(text)
        assert "\n\n\n" not in result
        assert result == "First\n\nSecond"

    def test_collapses_multiple_spaces(self, cleaner):
        text = "Python    and    JavaScript"
        result = cleaner.clean(text)
        assert "Python and JavaScript" in result

    def test_strips_leading_trailing_whitespace(self, cleaner):
        text = "  \n\n  Hello World  \n\n  "
        result = cleaner.clean(text)
        assert result == "Hello World"


class TestEdgeCases:
    def test_empty_string(self, cleaner):
        assert cleaner.clean("") == ""

    def test_whitespace_only(self, cleaner):
        assert cleaner.clean("   \n\n  ") == ""

    def test_preserves_normal_text(self, cleaner):
        text = "We are looking for a Senior Python Developer."
        result = cleaner.clean(text)
        assert result == text
