import pytest

from app.services.parsing.exceptions import (
    CorruptedFileError,
    EmptyFileError,
)
from app.services.parsing.pdf_parser import PdfParser


class TestPdfParser:
    def setup_method(self):
        self.parser = PdfParser()

    def test_supported_extensions(self):
        assert self.parser.supported_extensions == [".pdf"]

    def test_parse_valid_pdf(self, sample_pdf_bytes):
        result = self.parser.parse(sample_pdf_bytes)
        assert result.file_type == "pdf"
        assert result.word_count > 0
        assert result.page_count >= 1
        assert "John Doe" in result.text

    def test_parse_extracts_sections(self, sample_pdf_bytes):
        result = self.parser.parse(sample_pdf_bytes)
        assert "Experience" in result.text
        assert "Education" in result.text
        assert "Skills" in result.text

    def test_parse_empty_bytes_raises(self, empty_bytes):
        with pytest.raises(EmptyFileError):
            self.parser.parse(empty_bytes)

    def test_parse_corrupted_raises(self):
        with pytest.raises(CorruptedFileError):
            self.parser.parse(b"not a valid pdf file content")

    def test_parse_empty_pdf_raises(self):
        """A valid PDF with no text content."""
        from io import BytesIO

        import pymupdf

        doc = pymupdf.Document()
        doc.new_page()  # Empty page
        buf = BytesIO()
        doc.save(buf)
        doc.close()

        with pytest.raises(EmptyFileError):
            self.parser.parse(buf.getvalue())
