from typing import Protocol, runtime_checkable

from app.services.parsing.models import ParseResult


@runtime_checkable
class FileParser(Protocol):
    @property
    def supported_extensions(self) -> list[str]: ...

    def parse(self, file_bytes: bytes) -> ParseResult: ...
