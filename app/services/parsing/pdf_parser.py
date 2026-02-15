import pymupdf

from app.services.parsing.exceptions import (
    CorruptedFileError,
    EmptyFileError,
    PasswordProtectedError,
)
from app.services.parsing.models import ParseResult


class PdfParser:
    @property
    def supported_extensions(self) -> list[str]:
        return [".pdf"]

    def parse(self, file_bytes: bytes) -> ParseResult:
        if not file_bytes:
            raise EmptyFileError("File is empty")

        doc = None
        try:
            doc = pymupdf.Document(stream=file_bytes, filetype="pdf")
        except Exception as e:
            raise CorruptedFileError(f"Cannot open PDF: {e}") from e

        try:
            if doc.needs_pass and not doc.authenticate(""):
                raise PasswordProtectedError("PDF is password-protected")

            pages: list[str] = []
            for page in doc:
                raw = page.get_text(sort=True)
                text = raw if isinstance(raw, str) else str(raw)
                if text.strip():
                    pages.append(text.strip())

            full_text = "\n\n".join(pages)
            if not full_text.strip():
                raise EmptyFileError("PDF contains no extractable text")

            metadata: dict[str, str] = {}
            if doc.metadata:
                for key, value in doc.metadata.items():
                    if value:
                        metadata[key] = str(value)

            return ParseResult(
                text=full_text,
                page_count=len(doc),
                metadata=metadata,
                file_type="pdf",
            )
        finally:
            doc.close()
