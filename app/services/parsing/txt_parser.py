from charset_normalizer import from_bytes

from app.services.parsing.exceptions import CorruptedFileError, EmptyFileError
from app.services.parsing.models import ParseResult


class TxtParser:
    @property
    def supported_extensions(self) -> list[str]:
        return [".txt"]

    def parse(self, file_bytes: bytes) -> ParseResult:
        if not file_bytes:
            raise EmptyFileError("File is empty")

        text = self._decode(file_bytes)

        # Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        if not text.strip():
            raise EmptyFileError("TXT file contains no text")

        return ParseResult(
            text=text.strip(),
            page_count=1,
            metadata={},
            file_type="txt",
        )

    def _decode(self, file_bytes: bytes) -> str:
        # Try UTF-8 first
        try:
            return file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            pass

        # Fallback to charset-normalizer detection
        result = from_bytes(file_bytes).best()
        if result is not None:
            return str(result)

        # Last resort: latin-1 (never fails)
        try:
            return file_bytes.decode("latin-1")
        except Exception as e:
            raise CorruptedFileError(f"Cannot decode text file: {e}") from e
