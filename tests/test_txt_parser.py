import pytest

from app.services.parsing.exceptions import EmptyFileError
from app.services.parsing.txt_parser import TxtParser


class TestTxtParser:
    def setup_method(self):
        self.parser = TxtParser()

    def test_supported_extensions(self):
        assert self.parser.supported_extensions == [".txt"]

    def test_parse_utf8(self, sample_txt_bytes):
        result = self.parser.parse(sample_txt_bytes)
        assert result.file_type == "txt"
        assert result.word_count > 0
        assert "John Doe" in result.text

    def test_parse_latin1(self):
        text = "R\xe9sum\xe9 of Jean-Fran\xe7ois"
        latin_bytes = text.encode("latin-1")
        result = self.parser.parse(latin_bytes)
        assert result.word_count > 0

    def test_parse_normalizes_line_endings(self):
        text_crlf = b"Line 1\r\nLine 2\r\nLine 3"
        result = self.parser.parse(text_crlf)
        assert "\r" not in result.text
        assert "Line 1\nLine 2\nLine 3" == result.text

    def test_parse_empty_bytes_raises(self, empty_bytes):
        with pytest.raises(EmptyFileError):
            self.parser.parse(empty_bytes)

    def test_parse_whitespace_only_raises(self):
        with pytest.raises(EmptyFileError):
            self.parser.parse(b"   \n\n  \t  ")
