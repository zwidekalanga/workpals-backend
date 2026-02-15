from pathlib import Path

from app.services.parsing.base import FileParser
from app.services.parsing.docx_parser import DocxParser
from app.services.parsing.exceptions import UnsupportedFileTypeError
from app.services.parsing.pdf_parser import PdfParser
from app.services.parsing.txt_parser import TxtParser

_PARSERS: dict[str, FileParser] = {}


def _register_defaults() -> None:
    for parser in [PdfParser(), DocxParser(), TxtParser()]:
        for ext in parser.supported_extensions:
            _PARSERS[ext] = parser


_register_defaults()


def get_parser(filename: str) -> FileParser:
    """Return the appropriate parser for the given filename."""
    ext = Path(filename.lower()).suffix
    if ext not in _PARSERS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type: '{ext}'. Supported: {list(_PARSERS.keys())}"
        )
    return _PARSERS[ext]
