"""Build a clean, professional PDF from structured CV data with applied fix patches.

Uses reportlab for PDF generation (no system-level dependencies like weasyprint).
"""

import io
import logging
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

logger = logging.getLogger(__name__)

# ── Colours ──────────────────────────────────────────────────────────────────

_BLACK = colors.HexColor("#111111")
_GREY = colors.HexColor("#444444")
_LIGHT_GREY = colors.HexColor("#888888")
_RULE = colors.HexColor("#CCCCCC")

# ── Styles ───────────────────────────────────────────────────────────────────

_FONT = "Helvetica"
_FONT_BOLD = "Helvetica-Bold"


def _styles() -> dict[str, ParagraphStyle]:
    """Build the full set of paragraph styles used in the CV."""
    return {
        "name": ParagraphStyle(
            "Name",
            fontName=_FONT_BOLD,
            fontSize=18,
            leading=22,
            textColor=_BLACK,
            spaceAfter=2,
            alignment=1,  # centre
        ),
        "contact": ParagraphStyle(
            "Contact",
            fontName=_FONT,
            fontSize=9,
            leading=12,
            textColor=_GREY,
            spaceAfter=10,
            alignment=1,
        ),
        "section_heading": ParagraphStyle(
            "SectionHeading",
            fontName=_FONT_BOLD,
            fontSize=11,
            leading=14,
            textColor=_BLACK,
            spaceBefore=14,
            spaceAfter=4,
        ),
        "company": ParagraphStyle(
            "Company",
            fontName=_FONT_BOLD,
            fontSize=10,
            leading=13,
            textColor=_BLACK,
            spaceBefore=8,
            spaceAfter=0,
        ),
        "role_line": ParagraphStyle(
            "RoleLine",
            fontName=_FONT,
            fontSize=9.5,
            leading=12,
            textColor=_GREY,
            spaceAfter=3,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            fontName=_FONT,
            fontSize=9.5,
            leading=13,
            textColor=_GREY,
            leftIndent=12,
            spaceAfter=1,
        ),
        "body": ParagraphStyle(
            "Body",
            fontName=_FONT,
            fontSize=9.5,
            leading=13,
            textColor=_GREY,
            spaceAfter=2,
        ),
        "skills": ParagraphStyle(
            "Skills",
            fontName=_FONT,
            fontSize=9.5,
            leading=13,
            textColor=_GREY,
            spaceAfter=2,
        ),
    }


# ── Helpers ──────────────────────────────────────────────────────────────────


def _esc(text: str) -> str:
    """Escape HTML special characters for reportlab Paragraph."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _format_date(d: str | None) -> str:
    """Turn '2023-07' into 'Jul 2023', or return as-is."""
    if not d:
        return ""
    months = [
        "",
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    parts = d.split("-")
    if len(parts) == 2:
        year, month = parts
        m = int(month) if month.isdigit() else 0
        if 1 <= m <= 12:
            return f"{months[m]} {year}"
        return year
    return d


def _date_range(dates: dict[str, Any] | None) -> str:
    """Build 'Jan 2021 - Present' from a dates dict."""
    if not dates:
        return ""
    start = _format_date(dates.get("start_date"))
    if dates.get("is_current"):
        end = "Present"
    else:
        end = _format_date(dates.get("end_date"))
    if start and end:
        return f"{start} - {end}"
    return start or end


def _section_rule() -> HRFlowable:
    return HRFlowable(
        width="100%",
        thickness=0.5,
        color=_RULE,
        spaceBefore=1,
        spaceAfter=4,
    )


def _apply_structured_patches(
    structured: dict[str, Any],
    fix_patches: dict[str, Any],
    applied_patches: list[int],
) -> dict[str, Any]:
    """Apply patches to structured CV data before rendering.

    Delegates to the shared patch_applicator module.
    """
    from app.services.export.patch_applicator import apply_structured_patches

    return apply_structured_patches(structured, fix_patches, applied_patches)


# ── Section Renderers ────────────────────────────────────────────────────────


def _render_header(
    elements: list[Any],
    contact: dict[str, Any],
    styles: dict[str, ParagraphStyle],
) -> None:
    """Render the name and contact info header."""
    name = contact.get("name", "")
    if name:
        elements.append(Paragraph(_esc(name), styles["name"]))

    parts: list[str] = []
    if contact.get("email"):
        parts.append(contact["email"])
    if contact.get("linkedin_url"):
        parts.append(contact["linkedin_url"])
    if contact.get("portfolio_url"):
        parts.append(contact["portfolio_url"])
    if contact.get("phone"):
        parts.append(contact["phone"])
    if contact.get("location"):
        parts.append(contact["location"])

    if parts:
        elements.append(Paragraph(_esc(" | ".join(parts)), styles["contact"]))

    elements.append(Spacer(1, 4))


def _render_summary(
    elements: list[Any],
    summary: str,
    styles: dict[str, ParagraphStyle],
) -> None:
    """Render the professional summary if present."""
    if not summary:
        return
    elements.append(Paragraph(_esc(summary), styles["body"]))
    elements.append(Spacer(1, 4))


def _render_experience(
    elements: list[Any],
    experience: list[dict[str, Any]],
    styles: dict[str, ParagraphStyle],
) -> None:
    """Render work experience section."""
    if not experience:
        return

    elements.append(Paragraph("WORK EXPERIENCE", styles["section_heading"]))
    elements.append(_section_rule())

    for job in experience:
        company = job.get("company", "")
        location = job.get("location", "")
        title = job.get("job_title", "")
        dates = _date_range(job.get("dates"))

        # Company + location line
        if location:
            company_line = (
                f"<b>{_esc(company)}</b>  <font color='#888888'>| {_esc(location)}</font>"
            )
        else:
            company_line = f"<b>{_esc(company)}</b>"
        elements.append(Paragraph(company_line, styles["company"]))

        # Title + dates line
        if title and dates:
            role_line = f"{_esc(title)}  <font color='#888888'>| {_esc(dates)}</font>"
        elif title:
            role_line = _esc(title)
        else:
            role_line = _esc(dates)
        elements.append(Paragraph(role_line, styles["role_line"]))

        # Bullet points
        description = job.get("description", [])
        if isinstance(description, list):
            for bullet in description:
                elements.append(Paragraph(f"-  {_esc(str(bullet))}", styles["bullet"]))
        elif isinstance(description, str) and description:
            for line in description.split("\n"):
                line = line.strip()
                if line:
                    elements.append(Paragraph(f"-  {_esc(line)}", styles["bullet"]))

        elements.append(Spacer(1, 2))


def _render_education(
    elements: list[Any],
    education: list[dict[str, Any]],
    styles: dict[str, ParagraphStyle],
) -> None:
    """Render education section."""
    if not education:
        return

    elements.append(Paragraph("EDUCATION", styles["section_heading"]))
    elements.append(_section_rule())

    for edu in education:
        institution = edu.get("institution", "")
        location = edu.get("location", "")
        degree = edu.get("degree", "")
        field = edu.get("field_of_study", "")
        dates = edu.get("dates", {})

        # Institution + location
        if location:
            inst_line = (
                f"<b>{_esc(institution)}</b>  <font color='#888888'>| {_esc(location)}</font>"
            )
        else:
            inst_line = f"<b>{_esc(institution)}</b>"
        elements.append(Paragraph(inst_line, styles["company"]))

        # Degree + field + date
        degree_parts: list[str] = []
        if degree and field:
            degree_parts.append(f"{degree} in {field}")
        elif degree:
            degree_parts.append(degree)
        elif field:
            degree_parts.append(field)

        grad_date = _format_date(dates.get("end_date")) if dates else ""
        if degree_parts and grad_date:
            deg_line = f"{_esc(degree_parts[0])}  <font color='#888888'>| {_esc(grad_date)}</font>"
        elif degree_parts:
            deg_line = _esc(degree_parts[0])
        else:
            deg_line = _esc(grad_date)

        if deg_line:
            elements.append(Paragraph(deg_line, styles["role_line"]))

        elements.append(Spacer(1, 2))


def _render_skills_and_interests(
    elements: list[Any],
    skills: list[dict[str, Any]],
    interests: list[Any],
    styles: dict[str, ParagraphStyle],
) -> None:
    """Render skills and interests as a combined section."""
    if not skills and not interests:
        return

    elements.append(Paragraph("SKILLS & INTERESTS", styles["section_heading"]))
    elements.append(_section_rule())

    skill_names = [s.get("name", "") for s in skills if s.get("name")]
    if skill_names:
        skills_text = ", ".join(skill_names)
        elements.append(
            Paragraph(
                f"<b>Technical Skills:</b> {_esc(skills_text)}",
                styles["skills"],
            )
        )

    if interests:
        interest_names = [
            str(i) if isinstance(i, str) else i.get("name", str(i)) for i in interests
        ]
        interest_names = [n for n in interest_names if n]
        if interest_names:
            elements.append(
                Paragraph(
                    f"<b>Interests:</b> {_esc(', '.join(interest_names))}",
                    styles["skills"],
                )
            )


def _render_certifications(
    elements: list[Any],
    certifications: list[dict[str, Any]],
    styles: dict[str, ParagraphStyle],
) -> None:
    """Render certifications section if present."""
    if not certifications:
        return

    elements.append(Paragraph("CERTIFICATIONS", styles["section_heading"]))
    elements.append(_section_rule())

    for cert in certifications:
        name = cert.get("name", "")
        issuer = cert.get("issuer", "")
        date = cert.get("date", "")
        parts = [_esc(name)]
        if issuer:
            parts.append(f"<font color='#888888'>| {_esc(issuer)}</font>")
        if date:
            parts.append(f"<font color='#888888'>| {_esc(date)}</font>")
        elements.append(Paragraph("  ".join(parts), styles["body"]))


def _render_projects(
    elements: list[Any],
    projects: list[dict[str, Any]],
    styles: dict[str, ParagraphStyle],
) -> None:
    """Render projects section if present."""
    if not projects:
        return

    elements.append(Paragraph("PROJECTS", styles["section_heading"]))
    elements.append(_section_rule())

    for proj in projects:
        name = proj.get("name", "")
        description = proj.get("description", "")
        if name:
            elements.append(Paragraph(f"<b>{_esc(name)}</b>", styles["company"]))
        if description:
            elements.append(Paragraph(_esc(description), styles["body"]))


# ── Fallback: plain text ─────────────────────────────────────────────────────


def _render_plain_text(
    elements: list[Any],
    cv_text: str,
    styles: dict[str, ParagraphStyle],
) -> None:
    """Fallback: render raw CV text with basic formatting."""
    for para in cv_text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        first = lines[0].strip()
        if len(first) < 60 and (first.isupper() or first.istitle()):
            elements.append(Paragraph(_esc(first), styles["section_heading"]))
            for line in lines[1:]:
                line = line.strip()
                if line:
                    elements.append(Paragraph(_esc(line), styles["body"]))
        else:
            for line in lines:
                line = line.strip()
                if line:
                    elements.append(Paragraph(_esc(line), styles["body"]))
        elements.append(Spacer(1, 4))


# ── Public API ───────────────────────────────────────────────────────────────


_A4_USABLE_HEIGHT = A4[1] - 3.0 * cm  # total minus top+bottom margins
_MAX_PAGES = 3
_TOTAL_BUDGET = _A4_USABLE_HEIGHT * _MAX_PAGES

# Approximate heights (points) for budget estimation
_HEADER_HEIGHT = 80
_SECTION_HEADING_HEIGHT = 30
_EXPERIENCE_ENTRY_BASE = 40  # company + title lines
_BULLET_HEIGHT = 15
_EDUCATION_ENTRY_HEIGHT = 40
_SKILLS_LINE_HEIGHT = 30


def _estimate_experience_height(experience: list[dict[str, Any]]) -> float:
    """Estimate the total height of the experience section."""
    total = _SECTION_HEADING_HEIGHT
    for job in experience:
        desc = job.get("description", [])
        bullet_count = len(desc) if isinstance(desc, list) else len(desc.split("\n")) if desc else 0
        total += _EXPERIENCE_ENTRY_BASE + bullet_count * _BULLET_HEIGHT
    return total


def _truncate_for_budget(
    data: dict[str, Any],
    budget_remaining: float,
) -> dict[str, Any]:
    """Progressively truncate CV content to fit within page budget.

    Truncation priority (least impactful first):
    1. Reduce old role bullets (>5 years) to 1-2
    2. Limit skills to top 15
    3. Reduce all roles to max 3 bullets
    """
    import copy
    from datetime import datetime

    data = copy.deepcopy(data)
    experience = data.get("experience", [])
    current_year = datetime.now().year

    # Pass 1: Reduce old roles to 1-2 bullets
    for job in experience:
        dates = job.get("dates", {})
        start = dates.get("start_date", "")
        try:
            start_year = int(start.split("-")[0]) if start else current_year
        except (ValueError, IndexError):
            start_year = current_year

        if current_year - start_year > 5:
            desc = job.get("description", [])
            if isinstance(desc, list) and len(desc) > 2:
                job["description"] = desc[:2]

    est = _estimate_experience_height(experience)
    edu_height = len(data.get("education", [])) * _EDUCATION_ENTRY_HEIGHT + _SECTION_HEADING_HEIGHT
    skills_height = _SKILLS_LINE_HEIGHT * 2  # skills + interests lines
    total_est = _HEADER_HEIGHT + est + edu_height + skills_height

    if total_est <= budget_remaining:
        return data

    # Pass 2: Limit skills to top 15
    skills = data.get("skills", [])
    if len(skills) > 15:
        data["skills"] = skills[:15]

    # Pass 3: Reduce all roles to max 3 bullets
    for job in experience:
        desc = job.get("description", [])
        if isinstance(desc, list) and len(desc) > 3:
            job["description"] = desc[:3]

    return data


def _get_section_order(scores: dict[str, Any] | None) -> list[str]:
    """Determine section rendering order based on match scores.

    Higher-scoring sections appear first. Contact header is always first
    and is not part of this ordering.
    """
    section_score_map = {
        "experience": scores.get("experience", 50) if scores else 50,
        "education": 40,  # education doesn't have a direct score, default mid
        "skills_and_interests": scores.get("skills", 50) if scores else 50,
    }

    return sorted(section_score_map, key=lambda k: section_score_map[k], reverse=True)


def build_cv_pdf(
    cv_text: str,
    structured_content: dict[str, Any] | None,
    fix_patches: dict[str, Any],
    applied_patches: list[int],
    scores: dict[str, Any] | None = None,
) -> bytes:
    """Generate a clean, professional PDF from structured CV data.

    Renders only 3 sections: WORK EXPERIENCE, EDUCATION, SKILLS & INTERESTS.
    Sections are ordered by match score (highest first).
    Content is truncated to fit within a 3-page budget.
    Falls back to plain-text rendering if structured data is unavailable.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    s = _styles()
    elements: list[Any] = []

    # Prefer structured content
    if structured_content and isinstance(structured_content, dict):
        # Apply patches to structured data before rendering
        data = _apply_structured_patches(structured_content, fix_patches, applied_patches)

        # Truncate to fit page budget
        data = _truncate_for_budget(data, _TOTAL_BUDGET)

        # Always render contact header first
        contact = data.get("contact", {})
        if contact:
            _render_header(elements, contact, s)

        # Render sections ordered by score
        section_order = _get_section_order(scores)

        section_renderers = {
            "experience": lambda: _render_experience(elements, data.get("experience", []), s),
            "education": lambda: _render_education(elements, data.get("education", []), s),
            "skills_and_interests": lambda: _render_skills_and_interests(
                elements,
                data.get("skills", []),
                data.get("interests", []),
                s,
            ),
        }

        for section_key in section_order:
            renderer = section_renderers.get(section_key)
            if renderer:
                renderer()

    # Fallback to raw text if structured rendering produced nothing
    if not elements:
        _render_plain_text(elements, cv_text, s)

    if not elements:
        elements.append(Paragraph("No CV content available.", s["body"]))

    doc.build(elements)
    return buffer.getvalue()
