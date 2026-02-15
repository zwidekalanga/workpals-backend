"""CV Structure Detection service.

Uses Gemini Flash 2.5 with function calling to extract structured CV data.
"""

import logging
from typing import Any

from pydantic import ValidationError

from app.core.exceptions import LLMError
from app.core.llm import LLMClient, Models
from app.services.cv_structure.prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from app.services.cv_structure.schemas import ParsedCV, pydantic_to_openrouter_tool

logger = logging.getLogger(__name__)


class CVStructureService:
    """Extract CV structure via Gemini Flash 2.5 function calling."""

    def __init__(self, supabase: Any, llm_client: LLMClient):
        self._supabase = supabase
        self._llm_client = llm_client

    async def detect_structure(
        self, parsed_document_id: str, pipeline_run_id: str | None = None
    ) -> ParsedCV:
        """Extract CV structure from a parsed document.

        1. Fetch extracted text
        2. Call LLM with ParsedCV tool schema
        3. Validate response
        4. Retry once on validation failure with error feedback
        5. Store result in cv_structures table
        """
        # 1. Fetch extracted text
        response = (
            await self._supabase.table("parsed_documents")
            .select("extracted_text")
            .eq("id", parsed_document_id)
            .execute()
        )
        if not response.data:
            raise ValueError(f"Parsed document {parsed_document_id} not found")

        cv_text = response.data[0]["extracted_text"]

        # 2. Build tool definition
        tool = pydantic_to_openrouter_tool(ParsedCV)

        # 3. First attempt
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(cv_text=cv_text)},
        ]

        result = await self._llm_client.call_with_tools(
            messages=messages,
            tools=[tool],
            model=Models.FLASH,
            tool_choice={"type": "function", "function": {"name": "extract_cv_structure"}},
            temperature=0,
        )

        # 4. Validate response
        try:
            parsed_cv = ParsedCV(**result["arguments"])
        except ValidationError as e:
            logger.warning(
                "CV extraction validation failed, retrying with error feedback: %s",
                e.error_count(),
            )
            # Retry with error feedback
            parsed_cv = await self._retry_with_feedback(messages, tool, result, e)

        token_usage = result.get("usage")

        # 5. Store result
        await self._store_result(
            parsed_cv,
            parsed_document_id,
            pipeline_run_id,
            model_used=Models.FLASH,
            token_usage=token_usage,
        )

        return parsed_cv

    async def _retry_with_feedback(
        self,
        original_messages: list[dict],
        tool: dict,
        first_result: dict,
        validation_error: ValidationError,
    ) -> ParsedCV:
        """Retry extraction with validation errors appended to messages."""
        error_details = "\n".join(
            f"- {err['loc']}: {err['msg']}" for err in validation_error.errors()
        )

        retry_messages = [
            *original_messages,
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "retry-call",
                        "type": "function",
                        "function": {
                            "name": "extract_cv_structure",
                            "arguments": str(first_result["arguments"]),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "retry-call",
                "content": f"Validation failed with the following errors:\n{error_details}\n\nPlease fix these issues and try again.",
            },
        ]

        result = await self._llm_client.call_with_tools(
            messages=retry_messages,
            tools=[tool],
            model=Models.FLASH,
            tool_choice={"type": "function", "function": {"name": "extract_cv_structure"}},
            temperature=0,
        )

        try:
            return ParsedCV(**result["arguments"])
        except ValidationError as e:
            raise LLMError(
                f"CV extraction failed validation after retry: {e.error_count()} errors"
            ) from e

    async def _store_result(
        self,
        parsed_cv: ParsedCV,
        parsed_document_id: str,
        pipeline_run_id: str | None,
        model_used: str,
        token_usage: dict | None = None,
    ) -> None:
        """Store the extraction result in cv_structures table."""
        row = {
            "parsed_document_id": parsed_document_id,
            "parsed_data": parsed_cv.model_dump(mode="json"),
            "model_used": model_used,
            "extraction_version": "1.0",
        }
        if pipeline_run_id:
            row["pipeline_run_id"] = pipeline_run_id
        if token_usage:
            row["token_usage"] = token_usage

        await self._supabase.table("cv_structures").insert(row).execute()
