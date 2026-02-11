from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
async def mock_arq_pool():
    pool = AsyncMock()
    pool.enqueue_job = AsyncMock(return_value=MagicMock(job_id="test-job-id"))
    return pool


@pytest.fixture
async def client(mock_arq_pool):
    # Patch the lifespan to avoid needing real Redis
    app.state.arq_pool = mock_arq_pool
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        yield ac


@pytest.fixture
def sample_pdf_bytes():
    """Generate a minimal valid PDF with text."""
    import pymupdf

    doc = pymupdf.Document()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "John Doe\n\nExperience\nSoftware Engineer at Acme Corp\n\n"
        "Education\nBS Computer Science\n\nSkills\nPython, FastAPI, SQL",
    )
    buf = BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


@pytest.fixture
def sample_docx_bytes():
    """Generate a minimal valid DOCX with text."""
    import docx

    doc = docx.Document()
    doc.add_heading("Jane Smith", level=1)
    doc.add_paragraph("Experience")
    doc.add_paragraph("Software Engineer at Acme Corp for 3 years.")
    doc.add_paragraph("Education")
    doc.add_paragraph("BS Computer Science from MIT")
    doc.add_paragraph("Skills")
    doc.add_paragraph("Python, JavaScript, SQL, Docker")
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture
def sample_txt_bytes():
    """Generate sample text content."""
    text = (
        "John Doe\n\n"
        "Experience\n"
        "Software Engineer at Acme Corp\n"
        "Worked on backend services for 3 years.\n\n"
        "Education\n"
        "BS Computer Science from Stanford\n\n"
        "Skills\n"
        "Python, FastAPI, SQL, Docker, AWS"
    )
    return text.encode("utf-8")


@pytest.fixture
def empty_bytes():
    return b""


@pytest.fixture
def mock_user():
    user = MagicMock()
    user.id = "test-user-uuid"
    user.email = "test@example.com"
    return user


@pytest.fixture
def mock_supabase():
    """Create a mock async Supabase client."""
    client = AsyncMock()
    client.table = MagicMock(return_value=client)
    client.select = MagicMock(return_value=client)
    client.insert = MagicMock(return_value=client)
    client.update = MagicMock(return_value=client)
    client.delete = MagicMock(return_value=client)
    client.eq = MagicMock(return_value=client)
    client.order = MagicMock(return_value=client)
    client.execute = AsyncMock()
    return client
