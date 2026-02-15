from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.insights.explanation_engine import ExplanationEngine


@pytest.fixture
def mock_llm_client():
    client = MagicMock()
    client.call_with_tools = AsyncMock()
    return client


@pytest.fixture
def sample_context():
    return {
        "scores": {
            "overall": 72,
            "skills": 80,
            "experience": 65,
            "seniority": 70,
            "industry": 55,
        },
        "evidence": [
            {"category": "skills", "claim": "Strong Python skills", "strength": "strong"},
            {"category": "experience", "claim": "3 years relevant", "strength": "moderate"},
        ],
        "jd_summary": "Backend Python developer at fintech startup",
    }


class TestExplanationEngineLLM:
    async def test_generates_explanations(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "explanations": [
                    {
                        "category": "skills",
                        "score": 80,
                        "narrative": "Your Python skills align well with the requirements.",
                        "highlights": ["Python proficiency", "Backend experience"],
                        "improvement_hint": "Consider adding cloud platform experience.",
                    },
                    {
                        "category": "experience",
                        "score": 65,
                        "narrative": "You have relevant experience but could benefit from more.",
                        "highlights": ["3 years in similar role"],
                        "improvement_hint": "Quantify your achievements with metrics.",
                    },
                ],
                "overall_narrative": "Good overall match with room for growth.",
            },
            "tool_name": "explain_scores",
            "usage": {},
        }

        engine = ExplanationEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        assert len(result["explanations"]) == 2
        assert result["explanations"][0]["category"] == "skills"
        assert result["overall_narrative"] == "Good overall match with room for growth."

    async def test_handles_empty_explanations(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "explanations": [],
                "overall_narrative": "No specific insights available.",
            },
            "tool_name": "explain_scores",
            "usage": {},
        }

        engine = ExplanationEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        assert result["explanations"] == []
        assert result["overall_narrative"] == "No specific insights available."


class TestExplanationEngineFallback:
    async def test_fallback_generates_all_categories(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.side_effect = Exception("LLM error")

        engine = ExplanationEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        categories = [e["category"] for e in result["explanations"]]
        assert set(categories) == {"skills", "experience", "seniority", "industry"}

    async def test_fallback_uses_correct_tone(self, mock_llm_client):
        context = {
            "scores": {
                "overall": 85,
                "skills": 90,
                "experience": 85,
                "seniority": 80,
                "industry": 75,
            },
            "evidence": [],
            "jd_summary": "Senior role",
        }
        mock_llm_client.call_with_tools.side_effect = Exception("LLM error")

        engine = ExplanationEngine(mock_llm_client)
        result = await engine.generate(context)

        # High scores should get "strong alignment" language
        for exp in result["explanations"]:
            assert "strong alignment" in exp["narrative"] or "good alignment" in exp["narrative"]
