import asyncio
import time
from dataclasses import dataclass

from supabase._async.client import AsyncClient as AsyncSupabaseClient

from app.services.parsing.factory import get_parser
from app.services.parsing.models import ParseResult
from app.services.parsing.quality import ParseQualityScorer, QualityScore


@dataclass
class ParseOutput:
    result: ParseResult
    quality: QualityScore
    duration_ms: int


class ParsingService:
    def __init__(self, supabase: AsyncSupabaseClient) -> None:
        self._supabase = supabase
        self._scorer = ParseQualityScorer()

    async def parse_file(self, storage_path: str, file_name: str) -> ParseOutput:
        """Download a file from Storage, parse it, and score quality."""
        # Download file from Supabase Storage
        file_bytes = await self._supabase.storage.from_("documents").download(
            storage_path
        )

        # Get parser for the file type
        parser = get_parser(file_name)

        # Run sync parser in thread executor to avoid blocking
        loop = asyncio.get_running_loop()
        start = time.monotonic()
        result = await loop.run_in_executor(None, parser.parse, file_bytes)
        duration_ms = int((time.monotonic() - start) * 1000)

        # Score quality
        quality = self._scorer.score(result)

        return ParseOutput(
            result=result,
            quality=quality,
            duration_ms=duration_ms,
        )
