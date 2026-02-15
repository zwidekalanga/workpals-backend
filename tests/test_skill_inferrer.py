"""Tests for LLM-driven skill inference."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.scoring.skill_inferrer import SkillInferrer


def _make_llm_client(inferences=None, raise_error=False):
    client = MagicMock()
    if raise_error:
        client.call_with_tools = AsyncMock(side_effect=Exception("LLM failed"))
    else:
        client.call_with_tools = AsyncMock(
            return_value={
                "arguments": {
                    "inferences": inferences or [],
                },
                "tool_name": "report_inferences",
                "usage": {},
            }
        )
    return client


class TestSkillInferrer:
    async def test_infer_returns_skill_inferences(self):
        llm = _make_llm_client(
            inferences=[
                {
                    "missing_skill": "SQL",
                    "inferred_from": "MySQL",
                    "confidence": 0.95,
                    "reasoning": "MySQL is a SQL database",
                },
            ]
        )
        inferrer = SkillInferrer(llm)
        result = await inferrer.infer(
            jd_title="Backend Engineer",
            missing_skills=["SQL"],
            cv_skills=["MySQL", "Python"],
            cv_experience_summary="Backend Engineer at Acme",
        )

        assert len(result) == 1
        assert result[0].missing_skill == "SQL"
        assert result[0].inferred_from == "MySQL"
        assert 0.0 <= result[0].confidence <= 1.0

    async def test_infer_fallback_on_llm_error(self):
        llm = _make_llm_client(raise_error=True)
        inferrer = SkillInferrer(llm)
        result = await inferrer.infer(
            jd_title="Backend Engineer",
            missing_skills=["SQL"],
            cv_skills=["MySQL"],
            cv_experience_summary="Backend Engineer at Acme",
        )

        assert result == []

    async def test_infer_uses_lite_model(self):
        from app.core.llm import Models

        llm = _make_llm_client(inferences=[])
        inferrer = SkillInferrer(llm)
        await inferrer.infer(
            jd_title="Backend Engineer",
            missing_skills=["SQL"],
            cv_skills=["MySQL"],
            cv_experience_summary="",
        )

        call_kwargs = llm.call_with_tools.call_args
        assert (
            call_kwargs.kwargs.get("model") == Models.LITE
            or call_kwargs[1].get("model") == Models.LITE
        )

    async def test_infer_empty_missing_skips_call(self):
        llm = _make_llm_client()
        inferrer = SkillInferrer(llm)
        result = await inferrer.infer(
            jd_title="Backend Engineer",
            missing_skills=[],
            cv_skills=["Python"],
            cv_experience_summary="",
        )

        assert result == []
        llm.call_with_tools.assert_not_called()

    async def test_infer_empty_cv_skills_skips_call(self):
        llm = _make_llm_client()
        inferrer = SkillInferrer(llm)
        result = await inferrer.infer(
            jd_title="Backend Engineer",
            missing_skills=["SQL"],
            cv_skills=[],
            cv_experience_summary="",
        )

        assert result == []
        llm.call_with_tools.assert_not_called()

    async def test_infer_clamps_confidence(self):
        llm = _make_llm_client(
            inferences=[
                {
                    "missing_skill": "SQL",
                    "inferred_from": "MySQL",
                    "confidence": 1.5,  # Out of range
                    "reasoning": "test",
                },
            ]
        )
        inferrer = SkillInferrer(llm)
        result = await inferrer.infer(
            jd_title="Test",
            missing_skills=["SQL"],
            cv_skills=["MySQL"],
            cv_experience_summary="",
        )

        assert result[0].confidence == 1.0

    async def test_infer_teaching_skills(self):
        """Cross-profession: teaching domain inference."""
        llm = _make_llm_client(
            inferences=[
                {
                    "missing_skill": "Student Assessment",
                    "inferred_from": "Grading",
                    "confidence": 0.85,
                    "reasoning": "Grading involves student assessment",
                },
            ]
        )
        inferrer = SkillInferrer(llm)
        result = await inferrer.infer(
            jd_title="Head of Mathematics",
            missing_skills=["Student Assessment"],
            cv_skills=["Grading", "Report Cards"],
            cv_experience_summary="Math Teacher at Springfield HS",
        )

        assert len(result) == 1
        assert result[0].missing_skill == "Student Assessment"

    async def test_infer_accounting_skills(self):
        """Cross-profession: accounting domain inference."""
        llm = _make_llm_client(
            inferences=[
                {
                    "missing_skill": "Financial Reporting",
                    "inferred_from": "GAAP",
                    "confidence": 0.9,
                    "reasoning": "GAAP knowledge implies financial reporting",
                },
            ]
        )
        inferrer = SkillInferrer(llm)
        result = await inferrer.infer(
            jd_title="Tax Accountant",
            missing_skills=["Financial Reporting"],
            cv_skills=["GAAP", "Balance Sheets"],
            cv_experience_summary="Accountant at Deloitte",
        )

        assert len(result) == 1
        assert result[0].inferred_from == "GAAP"
