import pytest

from app.services.parsing.docx_parser import DocxParser
from app.services.parsing.exceptions import CorruptedFileError, EmptyFileError


class TestDocxParser:
    def setup_method(self):
        self.parser = DocxParser()

    def test_supported_extensions(self):
        assert self.parser.supported_extensions == [".docx"]

    def test_parse_valid_docx(self, sample_docx_bytes):
        result = self.parser.parse(sample_docx_bytes)
        assert result.file_type == "docx"
        assert result.word_count > 0
        assert result.page_count == 1  # DOCX always 1
        assert "Jane Smith" in result.text

    def test_parse_extracts_sections(self, sample_docx_bytes):
        result = self.parser.parse(sample_docx_bytes)
        assert "Experience" in result.text
        assert "Education" in result.text

    def test_parse_with_table(self):
        """Test DOCX with a table."""
        from io import BytesIO

        import docx

        doc = docx.Document()
        doc.add_paragraph("Skills Summary")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Skill"
        table.cell(0, 1).text = "Level"
        table.cell(1, 0).text = "Python"
        table.cell(1, 1).text = "Expert"
        buf = BytesIO()
        doc.save(buf)

        result = self.parser.parse(buf.getvalue())
        assert "Python" in result.text
        assert "Expert" in result.text

    def test_parse_empty_bytes_raises(self, empty_bytes):
        with pytest.raises(EmptyFileError):
            self.parser.parse(empty_bytes)

    def test_parse_corrupted_raises(self):
        with pytest.raises(CorruptedFileError):
            self.parser.parse(b"not a valid docx file")
