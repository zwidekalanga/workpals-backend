import pytest

from app.services.parsing.docx_parser import DocxParser
from app.services.parsing.exceptions import UnsupportedFileTypeError
from app.services.parsing.factory import get_parser
from app.services.parsing.pdf_parser import PdfParser
from app.services.parsing.txt_parser import TxtParser


class TestParserFactory:
    def test_get_pdf_parser(self):
        parser = get_parser("resume.pdf")
        assert isinstance(parser, PdfParser)

    def test_get_docx_parser(self):
        parser = get_parser("resume.docx")
        assert isinstance(parser, DocxParser)

    def test_get_txt_parser(self):
        parser = get_parser("resume.txt")
        assert isinstance(parser, TxtParser)

    def test_case_insensitive(self):
        parser = get_parser("Resume.PDF")
        assert isinstance(parser, PdfParser)

    def test_unsupported_extension_raises(self):
        with pytest.raises(UnsupportedFileTypeError):
            get_parser("image.png")

    def test_no_extension_raises(self):
        with pytest.raises(UnsupportedFileTypeError):
            get_parser("noextension")
