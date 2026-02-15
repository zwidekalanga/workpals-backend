"""LLM fallback functions for JD normalization.

Called when rule-based detection has low confidence on specific components.
Uses function calling / tool use for structured output.
"""

import logging

from app.core.llm import LLMClient, Models
from app.services.normalization.schemas import DetectedSection, SkillEntry

logger = logging.getLogger(__name__)

# Tool schemas for function calling

SECTION_DETECTION_TOOL = {
    "type": "function",
    "function": {
        "name": "extract_jd_sections",
        "description": "Extract and classify sections from a job description text.",
        "parameters": {
            "type": "object",
            "properties": {
                "sections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "enum": [
                                    "responsibilities",
                                    "requirements",
                                    "preferred",
                                    "benefits",
                                    "about_company",
                                    "culture",
                                    "skills",
                                    "education",
                                    "experience",
                                ],
                            },
                            "content": {"type": "string"},
                        },
                        "required": ["name", "content"],
                    },
                },
            },
            "required": ["sections"],
        },
    },
}

SKILL_EXTRACTION_TOOL = {
    "type": "function",
    "function": {
        "name": "extract_skills",
        "description": "Extract technical and professional skills from a job description.",
        "parameters": {
            "type": "object",
            "properties": {
                "skills": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "category": {
                                "type": "string",
                                "enum": [
                                    "programming_language",
                                    "framework",
                                    "database",
                                    "cloud",
                                    "devops",
                                    "data",
                                    "testing",
                                    "methodology",
                                    "tools",
                                    "soft_skill",
                                ],
                            },
                            "required": {"type": "boolean"},
                            "tier": {
                                "type": "string",
                                "enum": ["primary", "core", "supporting", "tooling"],
                                "description": (
                                    "Classify skill importance: "
                                    "primary = the skill the role is fundamentally about (1-2 per role); "
                                    "core = closely related skills commonly paired with the primary; "
                                    "supporting = general professional skills expected at this level; "
                                    "tooling = specific tools/systems learnable in weeks."
                                ),
                            },
                        },
                        "required": ["name", "category", "required", "tier"],
                    },
                },
            },
            "required": ["skills"],
        },
    },
}

SENIORITY_DETECTION_TOOL = {
    "type": "function",
    "function": {
        "name": "detect_seniority",
        "description": "Detect the seniority level expected for a job description.",
        "parameters": {
            "type": "object",
            "properties": {
                "level": {
                    "type": "string",
                    "enum": [
                        "intern",
                        "junior",
                        "mid",
                        "senior",
                        "staff",
                        "principal",
                        "lead",
                        "manager",
                        "director",
                        "vp",
                        "executive",
                    ],
                },
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "reasoning": {"type": "string"},
            },
            "required": ["level", "confidence", "reasoning"],
        },
    },
}


async def llm_detect_sections(text: str, llm_client: LLMClient) -> list[DetectedSection]:
    """Detect JD sections via LLM function calling."""
    result = await llm_client.call_with_tools(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a job description analyzer. Extract and classify "
                    "all sections from the given job description text. "
                    "Identify the canonical section type and extract the full content."
                ),
            },
            {"role": "user", "content": text},
        ],
        tools=[SECTION_DETECTION_TOOL],
        model=Models.LITE,
        tool_choice={"type": "function", "function": {"name": "extract_jd_sections"}},
    )

    sections = []
    for item in result["arguments"].get("sections", []):
        sections.append(
            DetectedSection(
                name=item["name"],
                content=item["content"],
                confidence=0.80,
                detection_method="llm",
            )
        )

    return sections


async def llm_extract_skills(text: str, llm_client: LLMClient) -> list[SkillEntry]:
    """Extract skills via LLM function calling, including tier classification."""
    result = await llm_client.call_with_tools(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a technical skills extractor. Extract all technical "
                    "and professional skills mentioned in the job description. "
                    "Classify each as required or nice-to-have. "
                    "Use canonical skill names (e.g., 'PostgreSQL' not 'Postgres').\n\n"
                    "For each skill, classify its importance tier based on the role title and context:\n"
                    "- primary: The skill the role is fundamentally about. Usually 1-2 skills per role.\n"
                    "- core: Closely related skills commonly paired with the primary in this profession.\n"
                    "- supporting: General professional skills expected at this level in the industry.\n"
                    "- tooling: Specific tools/systems that vary by employer, learnable in weeks."
                ),
            },
            {"role": "user", "content": text},
        ],
        tools=[SKILL_EXTRACTION_TOOL],
        model=Models.LITE,
        tool_choice={"type": "function", "function": {"name": "extract_skills"}},
    )

    skills = []
    for item in result["arguments"].get("skills", []):
        tier = item.get("tier", "supporting")
        if tier not in ("primary", "core", "supporting", "tooling"):
            tier = "supporting"
        skills.append(
            SkillEntry(
                name=item["name"],
                category=item["category"],
                required=item.get("required", True),
                source_section="llm",
                tier=tier,
            )
        )

    return skills


async def llm_detect_seniority(text: str, llm_client: LLMClient) -> tuple[str, float]:
    """Detect seniority level via LLM function calling."""
    result = await llm_client.call_with_tools(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a job level classifier. Determine the seniority level "
                    "expected for this job description based on title, required experience, "
                    "responsibilities, and scope of impact."
                ),
            },
            {"role": "user", "content": text},
        ],
        tools=[SENIORITY_DETECTION_TOOL],
        model=Models.LITE,
        tool_choice={"type": "function", "function": {"name": "detect_seniority"}},
    )

    args = result["arguments"]
    return args["level"], args.get("confidence", 0.75)


async def llm_generate_summary(
    text: str,
    sections: list[DetectedSection],
    llm_client: LLMClient,
) -> str:
    """Generate an AI summary of the job description using the best model."""
    section_context = "\n".join(f"[{s.name}]: {s.content[:500]}" for s in sections[:5])

    return await llm_client.generate(
        system_prompt=(
            "You are a career advisor. Write a concise 2-3 sentence summary "
            "of this job description. Focus on the core role, key technologies, "
            "and what makes this position unique. Be specific and avoid generic phrases."
        ),
        user_prompt=f"Job Description:\n{text[:3000]}\n\nDetected Sections:\n{section_context}",
        model=Models.DEFAULT,
        max_tokens=300,
    )
