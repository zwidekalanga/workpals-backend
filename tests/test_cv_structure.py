from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from app.services.cv_structure.schemas import (
    ParsedCV,
    pydantic_to_openrouter_tool,
)
from app.services.cv_structure.service import CVStructureService

VALID_CV_DATA = {
    "contact": {"name": "John Doe", "email": "john@example.com", "phone": "+1234567890"},
    "professional_summary": "Experienced software engineer.",
    "experience": [
        {
            "job_title": "Senior Engineer",
            "company": "Acme Corp",
            "dates": {"start_date": "2020-01", "end_date": "present", "is_current": True},
            "description": ["Built microservices", "Led team of 3"],
            "technologies": ["Python", "FastAPI", "PostgreSQL"],
        },
    ],
    "education": [
        {
            "institution": "MIT",
            "degree": "Bachelor of Science",
            "field_of_study": "Computer Science",
            "level": "bachelor",
            "dates": {"start_date": "2014", "end_date": "2018"},
        },
    ],
    "skills": [
        {"name": "Python", "category": "programming_language", "proficiency": "expert"},
        {"name": "React", "category": "framework", "proficiency": "advanced"},
    ],
    "certifications": [],
    "projects": [],
    "publications": [],
    "languages": [{"language": "English", "proficiency": "native"}],
    "volunteer_experience": [],
    "awards": [],
    "interests": ["open source"],
    "seniority": {
        "inferred_level": "senior",
        "confidence": 0.85,
        "total_years_experience": 5,
        "reasoning": "5 years of experience with senior title",
    },
    "cv_language": "en",
    "cv_type": "standard",
    "raw_section_headers": ["Experience", "Education", "Skills"],
    "extraction_notes": [],
}


class TestParsedCVSchema:
    def test_validates_correct_data(self):
        cv = ParsedCV(**VALID_CV_DATA)
        assert cv.contact.name == "John Doe"
        assert len(cv.experience) == 1
        assert cv.seniority.inferred_level.value == "senior"

    def test_rejects_invalid_seniority_confidence(self):
        data = {
            **VALID_CV_DATA,
            "seniority": {
                "inferred_level": "senior",
                "confidence": 1.5,  # > 1.0
            },
        }
        with pytest.raises(ValidationError):
            ParsedCV(**data)

    def test_rejects_invalid_skill_category(self):
        data = {
            **VALID_CV_DATA,
            "skills": [
                {"name": "Python", "category": "invalid_category"},
            ],
        }
        with pytest.raises(ValidationError):
            ParsedCV(**data)

    def test_contact_name_required(self):
        data = {**VALID_CV_DATA, "contact": {"email": "test@test.com"}}
        with pytest.raises(ValidationError):
            ParsedCV(**data)

    def test_optional_fields_default_to_empty(self):
        minimal = {
            "contact": {"name": "Jane"},
            "seniority": {"inferred_level": "mid", "confidence": 0.5},
        }
        cv = ParsedCV(**minimal)
        assert cv.experience == []
        assert cv.education == []
        assert cv.skills == []
        assert cv.cv_language == "en"


class TestPydanticToTool:
    def test_produces_valid_tool_definition(self):
        tool = pydantic_to_openrouter_tool()
        assert tool["type"] == "function"
        assert tool["function"]["name"] == "extract_cv_structure"
        assert "parameters" in tool["function"]
        assert tool["function"]["parameters"]["type"] == "object"

    def test_includes_required_properties(self):
        tool = pydantic_to_openrouter_tool()
        props = tool["function"]["parameters"]["properties"]
        assert "contact" in props
        assert "experience" in props
        assert "skills" in props
        assert "seniority" in props


class TestCVStructureService:
    @pytest.fixture
    def mock_supabase(self):
        client = MagicMock()

        parsed_chain = MagicMock()
        parsed_chain.execute = AsyncMock(
            return_value=MagicMock(data=[{"extracted_text": "John Doe\nSenior Engineer..."}])
        )
        parsed_chain.eq = MagicMock(return_value=parsed_chain)
        parsed_chain.select = MagicMock(return_value=parsed_chain)

        insert_chain = MagicMock()
        insert_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
        insert_chain.insert = MagicMock(return_value=insert_chain)

        def table_router(name):
            if name == "parsed_documents":
                return parsed_chain
            if name == "cv_structures":
                return insert_chain
            return MagicMock()

        client.table = MagicMock(side_effect=table_router)
        return client

    @pytest.fixture
    def mock_llm_client(self):
        client = MagicMock()
        client.call_with_tools = AsyncMock(
            return_value={
                "arguments": VALID_CV_DATA,
                "tool_name": "extract_cv_structure",
                "usage": {"prompt_tokens": 500, "completion_tokens": 300, "total_tokens": 800},
            }
        )
        return client

    async def test_extracts_cv_structure(self, mock_supabase, mock_llm_client):
        service = CVStructureService(supabase=mock_supabase, llm_client=mock_llm_client)
        result = await service.detect_structure("parsed-doc-123", "run-456")

        assert isinstance(result, ParsedCV)
        assert result.contact.name == "John Doe"
        assert result.seniority.inferred_level.value == "senior"

    async def test_uses_flash_model(self, mock_supabase, mock_llm_client):
        service = CVStructureService(supabase=mock_supabase, llm_client=mock_llm_client)
        await service.detect_structure("parsed-doc-123")

        call_kwargs = mock_llm_client.call_with_tools.call_args.kwargs
        assert call_kwargs["model"] == "google/gemini-2.5-flash"
        assert call_kwargs["temperature"] == 0

    async def test_stores_result_in_db(self, mock_supabase, mock_llm_client):
        service = CVStructureService(supabase=mock_supabase, llm_client=mock_llm_client)
        await service.detect_structure("parsed-doc-123", "run-456")

        insert_chain = mock_supabase.table("cv_structures")
        insert_chain.insert.assert_called_once()
        row = insert_chain.insert.call_args[0][0]
        assert row["parsed_document_id"] == "parsed-doc-123"
        assert row["pipeline_run_id"] == "run-456"
        assert row["model_used"] == "google/gemini-2.5-flash"
        assert row["extraction_version"] == "1.0"

    async def test_retries_on_validation_failure(self, mock_supabase, mock_llm_client):
        # First call returns invalid data, second returns valid
        invalid_data = {
            **VALID_CV_DATA,
            "seniority": {"inferred_level": "invalid", "confidence": 0.5},
        }
        mock_llm_client.call_with_tools = AsyncMock(
            side_effect=[
                {
                    "arguments": invalid_data,
                    "tool_name": "extract_cv_structure",
                    "usage": {},
                },
                {
                    "arguments": VALID_CV_DATA,
                    "tool_name": "extract_cv_structure",
                    "usage": {},
                },
            ]
        )

        service = CVStructureService(supabase=mock_supabase, llm_client=mock_llm_client)
        result = await service.detect_structure("parsed-doc-123")

        assert mock_llm_client.call_with_tools.call_count == 2
        assert result.contact.name == "John Doe"

    async def test_raises_on_missing_document(self, mock_supabase, mock_llm_client):
        parsed_chain = MagicMock()
        parsed_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
        parsed_chain.eq = MagicMock(return_value=parsed_chain)
        parsed_chain.select = MagicMock(return_value=parsed_chain)
        mock_supabase.table = MagicMock(return_value=parsed_chain)

        service = CVStructureService(supabase=mock_supabase, llm_client=mock_llm_client)

        with pytest.raises(ValueError, match="not found"):
            await service.detect_structure("nonexistent-id")
