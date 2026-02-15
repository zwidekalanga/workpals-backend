import json
import logging
import re
from typing import TYPE_CHECKING, Any, cast

from openai import APIStatusError, AsyncOpenAI, RateLimitError
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
)

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

from app.core.exceptions import LLMError, LLMRateLimitError

logger = logging.getLogger(__name__)


class Models:
    """OpenRouter model identifiers."""

    DEFAULT = "google/gemini-2.5-pro"
    FLASH = "google/gemini-2.5-flash"
    LITE = "google/gemini-2.5-flash-lite"
    EMBEDDING = "openai/text-embedding-3-small"


class LLMClient:
    """OpenRouter API client with function calling support.

    Uses the OpenAI Python SDK with a custom base_url pointing to OpenRouter.
    """

    def __init__(self, api_key: str, timeout: float = 60.0):
        self.client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=timeout,
            default_headers={
                "HTTP-Referer": "https://workpals.app",
                "X-Title": "Workpals",
            },
        )

    async def call_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str = Models.DEFAULT,
        tool_choice: dict[str, Any] | str = "auto",
        temperature: float = 0,
        max_tokens: int = 8192,
    ) -> dict[str, Any]:
        """Call OpenRouter with function calling, return parsed tool call arguments.

        If the model returns text instead of a tool call, retries once with a
        nudge message. If still no tool call, attempts to parse the text as JSON.

        Raises:
            LLMRateLimitError: On 429 rate limit responses.
            LLMError: On other API errors or missing tool calls.
        """
        try:
            response = await self.client.chat.completions.create(
                model=model,
                messages=cast("list[ChatCompletionMessageParam]", messages),
                tools=cast("list[ChatCompletionToolParam]", tools),
                tool_choice=cast("Any", tool_choice),
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except RateLimitError as e:
            raise LLMRateLimitError(str(e)) from e
        except APIStatusError as e:
            raise LLMError(str(e), status_code=e.status_code) from e

        choice = response.choices[0]

        # Retry once if the model returned text instead of a tool call
        if not choice.message.tool_calls:
            text_content = choice.message.content or ""
            logger.warning(
                "LLM returned text instead of tool call (model=%s, content_len=%d), retrying",
                model,
                len(text_content),
            )

            # Try to parse the text response as tool call JSON directly
            parsed = self._try_parse_tool_json(text_content, tools)
            if parsed is not None:
                logger.info("Recovered tool call from text response (model=%s)", model)
                return parsed

            # Retry with a nudge
            retry_messages = [
                *messages,
                {"role": "assistant", "content": text_content},
                {
                    "role": "user",
                    "content": "You must respond by calling the provided tool/function. "
                    "Do not respond with text. Use the tool now.",
                },
            ]
            try:
                response = await self.client.chat.completions.create(
                    model=model,
                    messages=cast("list[ChatCompletionMessageParam]", retry_messages),
                    tools=cast("list[ChatCompletionToolParam]", tools),
                    tool_choice=cast("Any", tool_choice),
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except RateLimitError as e:
                raise LLMRateLimitError(str(e)) from e
            except APIStatusError as e:
                raise LLMError(str(e), status_code=e.status_code) from e

            choice = response.choices[0]
            if not choice.message.tool_calls:
                raise LLMError("Model did not return any tool calls after retry")

        tool_call = choice.message.tool_calls[0]
        if not isinstance(tool_call, ChatCompletionMessageFunctionToolCall):
            raise LLMError("Expected function tool call, got custom tool call")
        arguments = json.loads(tool_call.function.arguments)

        logger.info(
            "LLM tool call: model=%s, tool=%s, usage=%s",
            model,
            tool_call.function.name,
            response.usage,
        )

        return {
            "arguments": arguments,
            "tool_name": tool_call.function.name,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                "total_tokens": response.usage.total_tokens if response.usage else 0,
            },
        }

    @staticmethod
    def _try_parse_tool_json(text: str, tools: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Try to extract tool call arguments from a text response.

        Some models return the JSON payload as text instead of a proper tool call.
        """
        if not text.strip():
            return None

        # Extract JSON from markdown code blocks or raw text
        json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        candidate = json_match.group(1).strip() if json_match else text.strip()

        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            return None

        if not isinstance(parsed, dict):
            return None

        # Determine tool name from tools list
        tool_name = ""
        if tools and "function" in tools[0]:
            tool_name = tools[0]["function"].get("name", "")

        # Check if the parsed JSON has the expected top-level keys from the tool schema
        if tools and "function" in tools[0]:
            params = tools[0]["function"].get("parameters", {})
            required = set(params.get("required", []))
            if required and not required.intersection(parsed.keys()):
                return None

        return {
            "arguments": parsed,
            "tool_name": tool_name,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str = Models.DEFAULT,
        temperature: float = 0,
        max_tokens: int = 4096,
    ) -> str:
        """Simple text generation without function calling.

        Raises:
            LLMRateLimitError: On 429 rate limit responses.
            LLMError: On other API errors or empty responses.
        """
        try:
            response = await self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except RateLimitError as e:
            raise LLMRateLimitError(str(e)) from e
        except APIStatusError as e:
            raise LLMError(str(e), status_code=e.status_code) from e

        content = response.choices[0].message.content
        if not content:
            raise LLMError("Model returned empty content")

        logger.info("LLM generate: model=%s, usage=%s", model, response.usage)

        return content
