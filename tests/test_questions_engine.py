from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.insights.questions_engine import QuestionsEngine


@pytest.fixture
def mock_llm_client():
    client = MagicMock()
    client.call_with_tools = AsyncMock()
    return client


@pytest.fixture
def sample_context():
    return {
        "scores": {
            "overall": 60,
            "skills": 55,
            "experience": 65,
            "seniority": 50,
            "industry": 45,
        },
        "evidence": [
            {"category": "skills", "claim": "Python match", "strength": "moderate"},
        ],
        "cv_structure": {"skills": [{"name": "Python"}, {"name": "SQL"}]},
        "jd_summary": "Backend developer at healthcare company",
        "readiness_summary": {
            "readiness": {"level": "almost_ready"},
            "gaps": ["Limited healthcare domain knowledge"],
        },
    }


class TestQuestionsEngineLLM:
    async def test_generates_questions(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {
                "questions": [
                    {
                        "question": "How would you ensure HIPAA compliance in your APIs?",
                        "category": "industry_knowledge",
                        "why_asked": "Healthcare domain requires compliance awareness",
                        "preparation_notes": "Research HIPAA basics and API security best practices",
                        "sample_answer_outline": "Describe encryption, access controls, audit logging",
                    },
                    {
                        "question": "Tell me about a time you led a technical project.",
                        "category": "leadership",
                        "why_asked": "Seniority gap detected in analysis",
                        "preparation_notes": "Use STAR method with a concrete example",
                        "sample_answer_outline": "Situation, task, your actions, measurable results",
                    },
                ],
            },
            "tool_name": "predict_questions",
            "usage": {},
        }

        engine = QuestionsEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        assert len(result["questions"]) == 2
        assert result["questions"][0]["category"] == "industry_knowledge"
        assert "HIPAA" in result["questions"][0]["question"]

    async def test_handles_empty_questions(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.return_value = {
            "arguments": {"questions": []},
            "tool_name": "predict_questions",
            "usage": {},
        }

        engine = QuestionsEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        assert result["questions"] == []


class TestQuestionsEngineFallback:
    async def test_fallback_generates_questions(self, mock_llm_client, sample_context):
        mock_llm_client.call_with_tools.side_effect = Exception("LLM error")

        engine = QuestionsEngine(mock_llm_client)
        result = await engine.generate(sample_context)

        assert len(result["questions"]) >= 3
        categories = [q["category"] for q in result["questions"]]
        assert "behavioral" in categories
        assert "motivation" in categories

    async def test_fallback_targets_gaps(self, mock_llm_client):
        context = {
            "scores": {
                "overall": 40,
                "skills": 30,
                "experience": 35,
                "seniority": 45,
                "industry": 40,
            },
            "evidence": [],
            "cv_structure": {"skills": []},
            "jd_summary": "Senior role at tech company",
            "readiness_summary": {"gaps": ["Missing leadership experience"]},
        }
        mock_llm_client.call_with_tools.side_effect = Exception("LLM error")

        engine = QuestionsEngine(mock_llm_client)
        result = await engine.generate(context)

        categories = [q["category"] for q in result["questions"]]
        assert "skills_gap" in categories
        assert "experience_gap" in categories

    async def test_fallback_always_includes_motivation(self, mock_llm_client):
        context = {
            "scores": {
                "overall": 90,
                "skills": 95,
                "experience": 90,
                "seniority": 85,
                "industry": 90,
            },
            "evidence": [],
            "cv_structure": {"skills": []},
            "jd_summary": "Role",
            "readiness_summary": {},
        }
        mock_llm_client.call_with_tools.side_effect = Exception("LLM error")

        engine = QuestionsEngine(mock_llm_client)
        result = await engine.generate(context)

        categories = [q["category"] for q in result["questions"]]
        assert "motivation" in categories
