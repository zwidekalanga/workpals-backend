from io import BytesIO

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.services.parsing.exceptions import CorruptedFileError, EmptyFileError
from app.services.parsing.models import ParseResult


class DocxParser:
    @property
    def supported_extensions(self) -> list[str]:
        return [".docx"]

    def parse(self, file_bytes: bytes) -> ParseResult:
        if not file_bytes:
            raise EmptyFileError("File is empty")

        try:
            document = docx.Document(BytesIO(file_bytes))
        except Exception as e:
            raise CorruptedFileError(f"Cannot open DOCX: {e}") from e

        parts: list[str] = []
        for element in document.iter_inner_content():
            if isinstance(element, Paragraph):
                text = element.text.strip()
                if text:
                    parts.append(text)
            elif isinstance(element, Table):
                for row in element.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    row_text = " | ".join(cells)
                    if row_text.strip(" |"):
                        parts.append(row_text)

        full_text = "\n\n".join(parts)
        if not full_text.strip():
            raise EmptyFileError("DOCX contains no extractable text")

        metadata: dict[str, str] = {}
        core = document.core_properties
        if core.author:
            metadata["author"] = core.author
        if core.title:
            metadata["title"] = core.title

        return ParseResult(
            text=full_text,
            page_count=1,  # DOCX has no reliable page count
            metadata=metadata,
            file_type="docx",
        )
