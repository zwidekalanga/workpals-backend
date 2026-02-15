from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.insights.readiness_engine import ReadinessEngine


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
            {"category": "skills", "claim": "Python skills match", "strength": "strong"},
        ],
        "cv_structure": {"skills": [{"name": "Python"}, {"name": "SQL"}]},
        "jd_summary": "Backend developer role",
    }


class TestReadinessEngineLLM:
    async def test_generates_readiness_summary(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "readiness": {"level": "almost_ready", "confidence": 0.8},
                "overall_narrative": "You are close to being ready for this role.",
                "strengths": ["Strong Python skills", "Relevant backend experience"],
                "gaps": ["Limited fintech domain knowledge"],
                "estimated_preparation_time": "2-3 weeks",
            },
            "tool_name": "assess_readiness",
            "usage": {},
        }

        engine = ReadinessEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        assert result["readiness"]["level"] == "almost_ready"
        assert result["readiness"]["confidence"] == 0.8
        assert len(result["strengths"]) == 2
        assert len(result["gaps"]) == 1

    async def test_ready_level(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "readiness": {"level": "ready", "confidence": 0.9},
                "overall_narrative": "Excellent match.",
                "strengths": ["Comprehensive skill set"],
                "gaps": [],
                "estimated_preparation_time": "Ready now",
            },
            "tool_name": "assess_readiness",
            "usage": {},
        }

        engine = ReadinessEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        assert result["readiness"]["level"] == "ready"


class TestReadinessEngineFallback:
    async def test_high_score_means_ready(self, mock_llm_client):
        context = {
            "scores": {
                "overall": 85,
                "skills": 90,
                "experience": 80,
                "seniority": 85,
                "industry": 80,
            },
            "evidence": [],
            "cv_structure": {"skills": []},
            "jd_summary": "Role",
        }
        mock_llm_client.call_with_tools.side_effect = Exception("LLM error")

        engine = ReadinessEngine(mock_llm_client)
        result = await engine.generate(context)

        assert result["readiness"]["level"] == "ready"
        assert "Ready to apply now" in result["estimated_preparation_time"]

    async def test_low_score_means_needs_work(self, mock_llm_client):
        context = {
            "scores": {
                "overall": 35,
                "skills": 30,
                "experience": 40,
                "seniority": 30,
                "industry": 35,
            },
            "evidence": [],
            "cv_structure": {"skills": []},
            "jd_summary": "Role",
        }
        mock_llm_client.call_with_tools.side_effect = Exception("LLM error")

        engine = ReadinessEngine(mock_llm_client)
        result = await engine.generate(context)

        assert result["readiness"]["level"] == "needs_work"
        assert len(result["gaps"]) > 0

    async def test_medium_score_means_almost_ready(self, mock_llm_client):
        context = {
            "scores": {
                "overall": 65,
                "skills": 75,
                "experience": 60,
                "seniority": 65,
                "industry": 55,
            },
            "evidence": [],
            "cv_structure": {"skills": []},
            "jd_summary": "Role",
        }
        mock_llm_client.call_with_tools.side_effect = Exception("LLM error")

        engine = ReadinessEngine(mock_llm_client)
        result = await engine.generate(context)

        assert result["readiness"]["level"] == "almost_ready"
