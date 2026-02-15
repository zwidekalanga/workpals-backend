from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.normalization.llm_fallback import (
    llm_detect_sections,
    llm_detect_seniority,
    llm_extract_skills,
    llm_generate_summary,
)
from app.services.normalization.schemas import DetectedSection


@pytest.fixture
def mock_llm_client():
    client = MagicMock()
    client.call_with_tools = AsyncMock()
    client.generate = AsyncMock()
    return client


class TestLLMDetectSections:
    async def test_returns_detected_sections(self, mock_llm_client):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "sections": [
                    {"name": "responsibilities", "content": "Build software"},
                    {"name": "requirements", "content": "5 years Python"},
                ]
            },
            "tool_name": "extract_jd_sections",
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        }

        sections = await llm_detect_sections("some jd text", mock_llm_client)

        assert len(sections) == 2
        assert sections[0].name == "responsibilities"
        assert sections[0].content == "Build software"
        assert sections[0].detection_method == "llm"
        assert sections[0].confidence == 0.80
        assert sections[1].name == "requirements"

    async def test_uses_lite_model(self, mock_llm_client):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {"sections": []},
            "tool_name": "extract_jd_sections",
            "usage": {},
        }

        await llm_detect_sections("text", mock_llm_client)

        call_kwargs = mock_llm_client.call_with_tools.call_args.kwargs
        assert call_kwargs["model"] == "google/gemini-2.5-flash-lite"

    async def test_handles_empty_sections(self, mock_llm_client):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {"sections": []},
            "tool_name": "extract_jd_sections",
            "usage": {},
        }

        sections = await llm_detect_sections("text", mock_llm_client)
        assert sections == []


class TestLLMExtractSkills:
    async def test_returns_skill_entries(self, mock_llm_client):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "skills": [
                    {"name": "Python", "category": "programming_language", "required": True},
                    {"name": "Docker", "category": "devops", "required": False},
                ]
            },
            "tool_name": "extract_skills",
            "usage": {},
        }

        skills = await llm_extract_skills("jd text", mock_llm_client)

        assert len(skills) == 2
        assert skills[0].name == "Python"
        assert skills[0].category == "programming_language"
        assert skills[0].required is True
        assert skills[0].source_section == "llm"
        assert skills[1].name == "Docker"
        assert skills[1].required is False

    async def test_uses_lite_model(self, mock_llm_client):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {"skills": []},
            "tool_name": "extract_skills",
            "usage": {},
        }

        await llm_extract_skills("text", mock_llm_client)

        call_kwargs = mock_llm_client.call_with_tools.call_args.kwargs
        assert call_kwargs["model"] == "google/gemini-2.5-flash-lite"


class TestLLMDetectSeniority:
    async def test_returns_level_and_confidence(self, mock_llm_client):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "level": "senior",
                "confidence": 0.85,
                "reasoning": "5+ years experience required",
            },
            "tool_name": "detect_seniority",
            "usage": {},
        }

        level, confidence = await llm_detect_seniority("jd text", mock_llm_client)

        assert level == "senior"
        assert confidence == 0.85

    async def test_uses_lite_model(self, mock_llm_client):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {"level": "mid", "confidence": 0.7, "reasoning": "generic"},
            "tool_name": "detect_seniority",
            "usage": {},
        }

        await llm_detect_seniority("text", mock_llm_client)

        call_kwargs = mock_llm_client.call_with_tools.call_args.kwargs
        assert call_kwargs["model"] == "google/gemini-2.5-flash-lite"


class TestLLMGenerateSummary:
    async def test_returns_summary_text(self, mock_llm_client):
        mock_llm_client.generate.return_value = "A senior Python role focused on building APIs."

        sections = [
            DetectedSection(
                name="responsibilities",
                content="Build APIs",
                confidence=0.9,
                detection_method="rule_based",
            ),
        ]

        summary = await llm_generate_summary("full jd text", sections, mock_llm_client)

        assert summary == "A senior Python role focused on building APIs."

    async def test_uses_default_model(self, mock_llm_client):
        mock_llm_client.generate.return_value = "Summary"

        await llm_generate_summary("text", [], mock_llm_client)

        call_kwargs = mock_llm_client.generate.call_args.kwargs
        assert call_kwargs["model"] == "google/gemini-2.5-pro"

    async def test_limits_text_length(self, mock_llm_client):
        mock_llm_client.generate.return_value = "Summary"
        long_text = "x" * 5000

        await llm_generate_summary(long_text, [], mock_llm_client)

        call_kwargs = mock_llm_client.generate.call_args.kwargs
        # User prompt should contain truncated text
        assert len(call_kwargs["user_prompt"]) < 5000
