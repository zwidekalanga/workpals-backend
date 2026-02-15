import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.exceptions import LLMError, LLMRateLimitError
from app.core.llm import LLMClient, Models


@pytest.fixture
def llm_client():
    with patch("app.core.llm.AsyncOpenAI") as mock_cls:
        client = LLMClient(api_key="test-key")
        client._mock_openai = mock_cls.return_value
        yield client


def _make_tool_response(arguments: dict, tool_name: str = "extract_data"):
    """Build a mock chat completion response with a tool call."""
    from openai.types.chat.chat_completion_message_function_tool_call import (
        ChatCompletionMessageFunctionToolCall,
    )

    func_mock = MagicMock()
    func_mock.name = tool_name
    func_mock.arguments = json.dumps(arguments)

    tool_call = MagicMock(spec=ChatCompletionMessageFunctionToolCall)
    tool_call.function = func_mock

    choice = MagicMock()
    choice.message.tool_calls = [tool_call]

    usage = MagicMock()
    usage.prompt_tokens = 100
    usage.completion_tokens = 50
    usage.total_tokens = 150

    response = MagicMock()
    response.choices = [choice]
    response.usage = usage
    return response


def _make_text_response(content: str):
    """Build a mock chat completion response with text content."""
    choice = MagicMock()
    choice.message.content = content
    choice.message.tool_calls = None

    usage = MagicMock()
    usage.prompt_tokens = 80
    usage.completion_tokens = 40
    usage.total_tokens = 120

    response = MagicMock()
    response.choices = [choice]
    response.usage = usage
    return response


class TestModels:
    def test_model_constants(self):
        assert Models.DEFAULT == "google/gemini-2.5-pro"
        assert Models.FLASH == "google/gemini-2.5-flash"
        assert Models.LITE == "google/gemini-2.5-flash-lite"
        assert Models.EMBEDDING == "openai/text-embedding-3-small"


class TestLLMClientInit:
    def test_creates_openai_client_with_openrouter_base_url(self):
        with patch("app.core.llm.AsyncOpenAI") as mock_cls:
            LLMClient(api_key="sk-test-123")
            mock_cls.assert_called_once_with(
                base_url="https://openrouter.ai/api/v1",
                api_key="sk-test-123",
                timeout=60.0,
                default_headers={
                    "HTTP-Referer": "https://workpals.app",
                    "X-Title": "Workpals",
                },
            )


class TestCallWithTools:
    async def test_sends_correct_parameters(self, llm_client):
        mock_create = AsyncMock(return_value=_make_tool_response({"name": "Python"}))
        llm_client._mock_openai.chat.completions.create = mock_create

        messages = [{"role": "user", "content": "Extract skills"}]
        tools = [{"type": "function", "function": {"name": "extract", "parameters": {}}}]

        await llm_client.call_with_tools(
            messages=messages,
            tools=tools,
            model=Models.FLASH,
            tool_choice="required",
            temperature=0.1,
            max_tokens=4096,
        )

        mock_create.assert_called_once_with(
            model=Models.FLASH,
            messages=messages,
            tools=tools,
            tool_choice="required",
            temperature=0.1,
            max_tokens=4096,
        )

    async def test_extracts_tool_call_arguments(self, llm_client):
        arguments = {"skills": ["Python", "FastAPI"], "seniority": "senior"}
        mock_create = AsyncMock(return_value=_make_tool_response(arguments, "extract_skills"))
        llm_client._mock_openai.chat.completions.create = mock_create

        result = await llm_client.call_with_tools(
            messages=[{"role": "user", "content": "test"}],
            tools=[{"type": "function", "function": {"name": "extract_skills", "parameters": {}}}],
        )

        assert result["arguments"] == arguments
        assert result["tool_name"] == "extract_skills"
        assert result["usage"]["prompt_tokens"] == 100
        assert result["usage"]["completion_tokens"] == 50
        assert result["usage"]["total_tokens"] == 150

    async def test_raises_llm_error_when_no_tool_calls(self, llm_client):
        response = _make_text_response("I can't use tools right now")
        response.choices[0].message.tool_calls = None
        mock_create = AsyncMock(return_value=response)
        llm_client._mock_openai.chat.completions.create = mock_create

        with pytest.raises(LLMError, match="Model did not return any tool calls"):
            await llm_client.call_with_tools(
                messages=[{"role": "user", "content": "test"}],
                tools=[],
            )

    async def test_raises_llm_error_when_empty_tool_calls(self, llm_client):
        response = _make_text_response("no tools")
        response.choices[0].message.tool_calls = []
        mock_create = AsyncMock(return_value=response)
        llm_client._mock_openai.chat.completions.create = mock_create

        with pytest.raises(LLMError, match="Model did not return any tool calls"):
            await llm_client.call_with_tools(
                messages=[{"role": "user", "content": "test"}],
                tools=[],
            )

    async def test_raises_rate_limit_error_on_429(self, llm_client):
        from openai import RateLimitError

        error = RateLimitError(
            message="Rate limit exceeded",
            response=MagicMock(status_code=429, headers={}),
            body=None,
        )
        mock_create = AsyncMock(side_effect=error)
        llm_client._mock_openai.chat.completions.create = mock_create

        with pytest.raises(LLMRateLimitError):
            await llm_client.call_with_tools(
                messages=[{"role": "user", "content": "test"}],
                tools=[],
            )

    async def test_raises_llm_error_on_api_error(self, llm_client):
        from openai import APIStatusError

        error = APIStatusError(
            message="Internal server error",
            response=MagicMock(status_code=500, headers={}),
            body=None,
        )
        mock_create = AsyncMock(side_effect=error)
        llm_client._mock_openai.chat.completions.create = mock_create

        with pytest.raises(LLMError) as exc_info:
            await llm_client.call_with_tools(
                messages=[{"role": "user", "content": "test"}],
                tools=[],
            )
        assert exc_info.value.status_code == 500

    async def test_uses_default_model(self, llm_client):
        mock_create = AsyncMock(return_value=_make_tool_response({"result": "ok"}))
        llm_client._mock_openai.chat.completions.create = mock_create

        await llm_client.call_with_tools(
            messages=[{"role": "user", "content": "test"}],
            tools=[{"type": "function", "function": {"name": "test", "parameters": {}}}],
        )

        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs["model"] == Models.DEFAULT
        assert call_kwargs["temperature"] == 0
        assert call_kwargs["max_tokens"] == 8192


class TestGenerate:
    async def test_returns_text_content(self, llm_client):
        mock_create = AsyncMock(return_value=_make_text_response("Hello, world!"))
        llm_client._mock_openai.chat.completions.create = mock_create

        result = await llm_client.generate(
            system_prompt="You are helpful.",
            user_prompt="Say hello",
        )

        assert result == "Hello, world!"

    async def test_sends_correct_messages(self, llm_client):
        mock_create = AsyncMock(return_value=_make_text_response("response"))
        llm_client._mock_openai.chat.completions.create = mock_create

        await llm_client.generate(
            system_prompt="Be concise.",
            user_prompt="What is Python?",
            model=Models.LITE,
            temperature=0.5,
            max_tokens=2048,
        )

        mock_create.assert_called_once_with(
            model=Models.LITE,
            messages=[
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "What is Python?"},
            ],
            temperature=0.5,
            max_tokens=2048,
        )

    async def test_raises_llm_error_on_empty_content(self, llm_client):
        response = _make_text_response("")
        response.choices[0].message.content = None
        mock_create = AsyncMock(return_value=response)
        llm_client._mock_openai.chat.completions.create = mock_create

        with pytest.raises(LLMError, match="Model returned empty content"):
            await llm_client.generate(
                system_prompt="test",
                user_prompt="test",
            )

    async def test_raises_rate_limit_error_on_429(self, llm_client):
        from openai import RateLimitError

        error = RateLimitError(
            message="Rate limit exceeded",
            response=MagicMock(status_code=429, headers={}),
            body=None,
        )
        mock_create = AsyncMock(side_effect=error)
        llm_client._mock_openai.chat.completions.create = mock_create

        with pytest.raises(LLMRateLimitError):
            await llm_client.generate(
                system_prompt="test",
                user_prompt="test",
            )

    async def test_raises_llm_error_on_api_error(self, llm_client):
        from openai import APIStatusError

        error = APIStatusError(
            message="Bad gateway",
            response=MagicMock(status_code=502, headers={}),
            body=None,
        )
        mock_create = AsyncMock(side_effect=error)
        llm_client._mock_openai.chat.completions.create = mock_create

        with pytest.raises(LLMError) as exc_info:
            await llm_client.generate(
                system_prompt="test",
                user_prompt="test",
            )
        assert exc_info.value.status_code == 502

    async def test_uses_default_model(self, llm_client):
        mock_create = AsyncMock(return_value=_make_text_response("hi"))
        llm_client._mock_openai.chat.completions.create = mock_create

        await llm_client.generate(system_prompt="test", user_prompt="test")

        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs["model"] == Models.DEFAULT
