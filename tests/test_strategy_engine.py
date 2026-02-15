from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.insights.strategy_engine import StrategyEngine


@pytest.fixture
def mock_llm_client():
    client = MagicMock()
    client.call_with_tools = AsyncMock()
    return client


@pytest.fixture
def sample_context():
    return {
        "scores": {
            "overall": 55,
            "skills": 45,
            "experience": 60,
            "seniority": 50,
            "industry": 40,
        },
        "evidence": [
            {"category": "skills", "claim": "Partial Python match", "strength": "moderate"},
        ],
        "jd_summary": "Senior backend developer role",
        "readiness_summary": {
            "readiness": {"level": "needs_work", "confidence": 0.7},
            "gaps": ["Limited cloud experience", "No leadership examples"],
        },
    }


class TestStrategyEngineLLM:
    async def test_generates_strategy(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "quick_wins": [
                    {
                        "action": "Add cloud certifications to CV",
                        "impact": "high",
                        "effort": "low",
                        "category": "skills",
                        "rationale": "Cloud skills are specifically required",
                        "timeline": "1 week",
                    },
                ],
                "long_term": [
                    {
                        "action": "Take on a team lead project",
                        "impact": "high",
                        "effort": "high",
                        "category": "seniority",
                        "rationale": "Role requires leadership experience",
                        "timeline": "3-6 months",
                    },
                ],
                "guardrail_notes": [],
            },
            "tool_name": "build_strategy",
            "usage": {},
        }

        engine = StrategyEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        assert len(result["quick_wins"]) == 1
        assert len(result["long_term"]) == 1
        assert result["quick_wins"][0]["category"] == "skills"

    async def test_filters_guarantee_language(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "quick_wins": [
                    {
                        "action": "This will definitely get you the job",
                        "impact": "high",
                        "effort": "low",
                        "category": "general",
                        "rationale": "You are guaranteed to succeed",
                        "timeline": "1 day",
                    },
                    {
                        "action": "Update your LinkedIn profile",
                        "impact": "medium",
                        "effort": "low",
                        "category": "general",
                        "rationale": "Increases visibility to recruiters",
                        "timeline": "1 day",
                    },
                ],
                "long_term": [],
                "guardrail_notes": [],
            },
            "tool_name": "build_strategy",
            "usage": {},
        }

        engine = StrategyEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        # Guarantee item should be filtered
        assert len(result["quick_wins"]) == 1
        assert result["quick_wins"][0]["action"] == "Update your LinkedIn profile"
        assert any("guarantee" in n.lower() for n in result["guardrail_notes"])


class TestStrategyEngineFallback:
    async def test_fallback_produces_strategies(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.side_effect = Exception("LLM error")

        engine = StrategyEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        assert len(result["quick_wins"]) > 0
        assert any("Rule-based" in n for n in result["guardrail_notes"])

    async def test_fallback_targets_weak_areas(self, mock_llm_client):
        context = {
            "scores": {
                "overall": 40,
                "skills": 30,
                "experience": 35,
                "seniority": 45,
                "industry": 40,
            },
            "evidence": [],
            "jd_summary": "Role",
            "readiness_summary": {},
        }
        mock_llm_client.call_with_tools.side_effect = Exception("LLM error")

        engine = StrategyEngine(mock_llm_client)
        result = await engine.generate(context)

        categories = [s["category"] for s in result["quick_wins"]]
        # Should target skills since it's the lowest
        assert "skills" in categories
