"""ParsedCV Pydantic schema — single source of truth for tool definition, validation, and JSONB shape."""

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class EmploymentType(StrEnum):
    full_time = "full_time"
    part_time = "part_time"
    contract = "contract"
    freelance = "freelance"
    internship = "internship"
    volunteer = "volunteer"
    other = "other"


class SkillCategory(StrEnum):
    programming_language = "programming_language"
    framework = "framework"
    database = "database"
    cloud = "cloud"
    devops = "devops"
    data = "data"
    testing = "testing"
    methodology = "methodology"
    tools = "tools"
    soft_skill = "soft_skill"
    domain = "domain"
    other = "other"


class ProficiencyLevel(StrEnum):
    beginner = "beginner"
    intermediate = "intermediate"
    advanced = "advanced"
    expert = "expert"


class SeniorityLevel(StrEnum):
    intern = "intern"
    junior = "junior"
    mid = "mid"
    senior = "senior"
    staff = "staff"
    principal = "principal"
    lead = "lead"
    manager = "manager"
    director = "director"
    vp = "vp"
    executive = "executive"


class EducationLevel(StrEnum):
    high_school = "high_school"
    associate = "associate"
    bachelor = "bachelor"
    master = "master"
    doctorate = "doctorate"
    professional = "professional"
    certificate = "certificate"
    bootcamp = "bootcamp"
    other = "other"


class CVTone(StrEnum):
    technical_impact = "technical_impact"
    leadership_narrative = "leadership_narrative"
    startup_scrappy = "startup_scrappy"
    academic_formal = "academic_formal"
    generic_passive = "generic_passive"


class BulletFraming(BaseModel):
    category: str  # "impact", "leadership", "ownership", "task_based"
    has_metric: bool = False
    metric_value: str | None = None  # "60%", "$2M"
    weakness_type: str | None = (
        None  # "duty_listing", "generic_filler", "passive_voice", "no_outcome", "no_metric"
    )


class ContactInfo(BaseModel):
    name: str
    email: str | None = None
    phone: str | None = None
    location: str | None = None
    linkedin_url: str | None = None
    github_url: str | None = None
    portfolio_url: str | None = None


class DateRange(BaseModel):
    start_date: str | None = None  # ISO format: YYYY-MM or YYYY
    end_date: str | None = None  # ISO format or "present"
    is_current: bool = False


class ExperienceEntry(BaseModel):
    job_title: str
    company: str
    dates: DateRange | None = None
    location: str | None = None
    employment_type: EmploymentType | None = None
    description: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)
    bullet_framing: list[BulletFraming] | None = None


class EducationEntry(BaseModel):
    institution: str
    degree: str | None = None
    field_of_study: str | None = None
    level: EducationLevel | None = None
    dates: DateRange | None = None
    gpa: str | None = None
    honors: list[str] = Field(default_factory=list)


class CertificationEntry(BaseModel):
    name: str
    issuer: str | None = None
    date_obtained: str | None = None
    expiry_date: str | None = None
    credential_id: str | None = None


class ProjectEntry(BaseModel):
    name: str
    description: str | None = None
    technologies: list[str] = Field(default_factory=list)
    url: str | None = None
    dates: DateRange | None = None


class PublicationEntry(BaseModel):
    title: str
    venue: str | None = None
    date: str | None = None
    url: str | None = None


class LanguageEntry(BaseModel):
    language: str
    proficiency: str | None = None


class ExtractedSkill(BaseModel):
    name: str
    category: SkillCategory
    proficiency: ProficiencyLevel | None = None
    years_of_experience: int | None = None
    source: str | None = None  # Where in the CV this skill was mentioned


class SenioritySignals(BaseModel):
    inferred_level: SeniorityLevel
    confidence: float = Field(ge=0.0, le=1.0)
    total_years_experience: int | None = None
    reasoning: str | None = None


class ParsedCV(BaseModel):
    """Master CV structure model — single source of truth for tool definition, validation, and JSONB."""

    contact: ContactInfo
    professional_summary: str | None = None
    experience: list[ExperienceEntry] = Field(default_factory=list)
    education: list[EducationEntry] = Field(default_factory=list)
    skills: list[ExtractedSkill] = Field(default_factory=list)
    certifications: list[CertificationEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    publications: list[PublicationEntry] = Field(default_factory=list)
    languages: list[LanguageEntry] = Field(default_factory=list)
    volunteer_experience: list[ExperienceEntry] = Field(default_factory=list)
    awards: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    seniority: SenioritySignals
    cv_tone: CVTone | None = None
    cv_language: str = "en"
    cv_type: str = "standard"  # standard, academic, creative, executive
    raw_section_headers: list[str] = Field(default_factory=list)
    extraction_notes: list[str] = Field(default_factory=list)

    @field_validator("contact", mode="before")
    @classmethod
    def coerce_contact(cls, v):
        """LLMs sometimes return contact as a plain string."""
        if isinstance(v, str):
            return {"name": v.split("\n")[0].strip()}
        return v

    @field_validator("experience", mode="before")
    @classmethod
    def coerce_experience(cls, v: list) -> list:
        """LLMs sometimes return experience entries as plain strings."""
        result = []
        for item in v:
            if isinstance(item, str):
                lines = item.strip().split("\n")
                company = lines[0] if lines else "Unknown"
                result.append({"job_title": "Unknown", "company": company})
            else:
                result.append(item)
        return result

    @field_validator("education", mode="before")
    @classmethod
    def coerce_education(cls, v: list) -> list:
        """LLMs sometimes return education entries as plain strings."""
        result = []
        for item in v:
            if isinstance(item, str):
                result.append({"institution": item.split("\n")[0].strip()})
            else:
                result.append(item)
        return result

    @field_validator("skills", mode="before")
    @classmethod
    def coerce_skills(cls, v: list) -> list:
        """LLMs sometimes return skills as plain strings instead of ExtractedSkill dicts."""
        result = []
        for item in v:
            if isinstance(item, str):
                result.append({"name": item, "category": "other"})
            elif isinstance(item, dict) and "category" not in item:
                item["category"] = "other"
                result.append(item)
            else:
                result.append(item)
        return result

    @field_validator("certifications", mode="before")
    @classmethod
    def coerce_certifications(cls, v: list) -> list:
        """LLMs sometimes return certifications as plain strings."""
        result = []
        for item in v:
            if isinstance(item, str):
                result.append({"name": item})
            else:
                result.append(item)
        return result

    @field_validator("seniority", mode="before")
    @classmethod
    def coerce_seniority(cls, v):
        """LLMs sometimes return seniority as a plain string instead of SenioritySignals dict."""
        if isinstance(v, str):
            return {"inferred_level": v, "confidence": 0.7}
        if isinstance(v, dict) and "inferred_level" not in v:
            level = v.get("level") or v.get("seniority_level") or "mid"
            return {
                "inferred_level": level,
                "confidence": v.get("confidence", 0.7),
                "total_years_experience": v.get("total_years_experience"),
                "reasoning": v.get("reasoning"),
            }
        return v

    @field_validator("languages", mode="before")
    @classmethod
    def coerce_languages(cls, v: list) -> list:
        """LLMs sometimes return languages as plain strings."""
        result = []
        for item in v:
            if isinstance(item, str):
                result.append({"language": item})
            else:
                result.append(item)
        return result

    @field_validator("projects", mode="before")
    @classmethod
    def coerce_projects(cls, v: list) -> list:
        """LLMs sometimes return projects as plain strings."""
        result = []
        for item in v:
            if isinstance(item, str):
                result.append({"name": item})
            else:
                result.append(item)
        return result


def _resolve_refs(schema: dict, defs: dict) -> dict:
    """Recursively resolve $ref pointers by inlining definitions."""
    if isinstance(schema, dict):
        if "$ref" in schema:
            ref_name = schema["$ref"].split("/")[-1]
            if ref_name in defs:
                resolved = defs[ref_name].copy()
                # Merge any extra keys (like description, title)
                for k, v in schema.items():
                    if k != "$ref":
                        resolved[k] = v
                return _resolve_refs(resolved, defs)
            return schema

        result = {}
        for key, value in schema.items():
            if key == "$defs":
                continue  # Skip $defs at any level
            result[key] = _resolve_refs(value, defs)
        return result
    if isinstance(schema, list):
        return [_resolve_refs(item, defs) for item in schema]
    return schema


def pydantic_to_openrouter_tool(model: type[BaseModel] = ParsedCV) -> dict:
    """Convert a Pydantic model to an OpenAI-compatible tool definition with inlined $defs."""
    schema = model.model_json_schema()

    # Extract $defs and resolve all $ref pointers
    defs = schema.pop("$defs", {})
    # Resolve refs within defs themselves (nested refs)
    for name in defs:
        defs[name] = _resolve_refs(defs[name], defs)
    # Resolve refs in the main schema
    inlined = _resolve_refs(schema, defs)

    return {
        "type": "function",
        "function": {
            "name": "extract_cv_structure",
            "description": "Extract structured information from a CV/resume document.",
            "parameters": inlined,
        },
    }
