"""Questions Engine: predicts interview questions from gaps and provides prep notes."""

import json
import logging
from typing import Any

from pydantic import BaseModel

from app.services.insights.base import InsightEngine
from app.services.insights.schemas import HiringQuestion, HiringQuestionsResult

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a hiring manager preparing interview questions. Given the match analysis \
between a candidate's CV and a job description, predict the most likely interview \
questions a hiring manager would ask.

Focus on:
- Questions targeting identified gaps
- Behavioral questions about relevant experience
- Technical questions for skill verification
- Culture fit questions based on the role

For each question, explain why it would be asked and provide preparation notes \
with a sample answer outline."""

_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "predict_questions",
        "description": "Predict interview questions with preparation guidance",
        "parameters": {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "category": {"type": "string"},
                            "why_asked": {"type": "string"},
                            "preparation_notes": {"type": "string"},
                            "sample_answer_outline": {"type": "string"},
                        },
                        "required": [
                            "question",
                            "category",
                            "why_asked",
                            "preparation_notes",
                            "sample_answer_outline",
                        ],
                    },
                },
            },
            "required": ["questions"],
        },
    },
}


class QuestionsEngine(InsightEngine):
    """Predict interview questions with preparation guidance."""

    @property
    def _system_prompt(self) -> str:
        return _SYSTEM_PROMPT

    @property
    def _tool_definition(self) -> dict[str, Any]:
        return _TOOL_DEFINITION

    def _build_user_prompt(self, context: dict[str, Any]) -> str:
        scores = context.get("scores", {})
        evidence = context.get("evidence", [])
        jd_summary = context.get("jd_summary", "")
        cv_structure = context.get("cv_structure", {})
        readiness = context.get("readiness_summary", {})

        evidence_text = json.dumps(evidence[:10], indent=2)[:2000]
        cv_skills = json.dumps(cv_structure.get("skills", []), indent=2)[:1000]
        gaps = json.dumps(readiness.get("gaps", []), indent=2)[:500]

        return (
            f"Match scores: {json.dumps(scores)}\n\n"
            f"Job summary: {jd_summary[:500]}\n\n"
            f"Evidence:\n{evidence_text}\n\n"
            f"CV skills: {cv_skills}\n\n"
            f"Identified gaps: {gaps}\n\n"
            "Predict 5-8 likely interview questions with preparation notes."
        )

    def _parse_tool_result(self, arguments: dict[str, Any]) -> BaseModel:
        questions = [HiringQuestion(**q) for q in arguments.get("questions", [])]
        return HiringQuestionsResult(questions=questions)

    def _rule_based_fallback(self, context: dict[str, Any]) -> BaseModel:
        scores = context.get("scores", {})
        jd_summary = context.get("jd_summary", "")
        questions = []

        # Generic behavioral question
        questions.append(
            HiringQuestion(
                question="Tell me about a challenging project you've worked on recently.",
                category="behavioral",
                why_asked="Assesses problem-solving ability and communication skills.",
                preparation_notes="Use the STAR method. Pick a project relevant to this role.",
                sample_answer_outline="Situation → Task → Action → Result with metrics.",
            )
        )

        if scores.get("skills", 50) < 70:
            questions.append(
                HiringQuestion(
                    question="How do you approach learning new technologies quickly?",
                    category="skills_gap",
                    why_asked="Skills gap detected — interviewer will probe adaptability.",
                    preparation_notes="Prepare examples of technologies you learned on the job.",
                    sample_answer_outline="Describe your learning process with a specific example.",
                )
            )

        if scores.get("experience", 50) < 70:
            questions.append(
                HiringQuestion(
                    question="What experience do you have in a similar role or domain?",
                    category="experience_gap",
                    why_asked="Experience gap detected — interviewer will assess transferability.",
                    preparation_notes="Identify transferable experiences from your background.",
                    sample_answer_outline="Map your experience to the role's requirements.",
                )
            )

        if scores.get("seniority", 50) < 60:
            questions.append(
                HiringQuestion(
                    question="Describe a time you led a team or mentored a colleague.",
                    category="leadership",
                    why_asked="Seniority gap — interviewer assessing leadership potential.",
                    preparation_notes="Even informal leadership counts: code reviews, onboarding.",
                    sample_answer_outline="Describe the situation, your role, and the outcome.",
                )
            )

        if scores.get("industry", 50) < 60:
            questions.append(
                HiringQuestion(
                    question="What do you know about our industry and its challenges?",
                    category="industry_knowledge",
                    why_asked="Industry gap — interviewer probing domain awareness.",
                    preparation_notes=f"Research the company and industry. "
                    f"Job focus: {jd_summary[:100]}",
                    sample_answer_outline="Show understanding of trends and how you'd contribute.",
                )
            )

        # Always include a motivation question
        questions.append(
            HiringQuestion(
                question="Why are you interested in this role?",
                category="motivation",
                why_asked="Standard question to assess genuine interest and culture fit.",
                preparation_notes="Connect your career goals to the role's opportunities.",
                sample_answer_outline="Link your skills and interests to the role's impact.",
            )
        )

        return HiringQuestionsResult(questions=questions)
