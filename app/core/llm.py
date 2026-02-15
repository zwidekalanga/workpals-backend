import json
import logging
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
        if not choice.message.tool_calls:
            raise LLMError("Model did not return any tool calls")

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
