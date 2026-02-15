"""Abstract base class for insight engines."""

import logging
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from app.core.llm import LLMClient, Models

logger = logging.getLogger(__name__)


class InsightEngine(ABC):
    """Base class for LLM-powered insight engines with rule-based fallback."""

    def __init__(self, llm_client: LLMClient):
        self._llm_client = llm_client

    async def generate(self, context: dict[str, Any]) -> dict[str, Any]:
        """Generate insight using LLM, falling back to rules on failure."""
        try:
            result = await self._llm_generate(context)
            return result.model_dump(mode="json")
        except Exception:
            logger.warning(
                "%s: LLM failed, using rule-based fallback",
                self.__class__.__name__,
                exc_info=True,
            )
            result = self._rule_based_fallback(context)
            return result.model_dump(mode="json")

    async def _llm_generate(self, context: dict[str, Any]) -> BaseModel:
        """Call LLM with tool calling and parse result."""
        user_prompt = self._build_user_prompt(context)
        result = await self._llm_client.call_with_tools(
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tools=[self._tool_definition],
            model=Models.FLASH,
            tool_choice={
                "type": "function",
                "function": {"name": self._tool_definition["function"]["name"]},
            },
        )
        return self._parse_tool_result(result["arguments"])

    @property
    @abstractmethod
    def _system_prompt(self) -> str: ...

    @property
    @abstractmethod
    def _tool_definition(self) -> dict[str, Any]: ...

    @abstractmethod
    def _build_user_prompt(self, context: dict[str, Any]) -> str: ...

    @abstractmethod
    def _parse_tool_result(self, arguments: dict[str, Any]) -> BaseModel: ...

    @abstractmethod
    def _rule_based_fallback(self, context: dict[str, Any]) -> BaseModel: ...
