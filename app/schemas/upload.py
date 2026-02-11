from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class UploadNotification(BaseModel):
    storage_path: str
    file_name: str
    file_type: Literal["pdf", "docx", "txt"]
    file_size: int = Field(gt=0, le=10485760)
    upload_type: Literal["cv", "jd"]


class UploadResponse(BaseModel):
    upload_id: str
    status: str
    storage_path: str


class UploadStatusResponse(BaseModel):
    upload_id: str
    status: str
    word_count: int | None = None
    page_count: int | None = None
    quality_score: float | None = None
    error: str | None = None


class UploadListItem(BaseModel):
    id: str
    file_name: str
    file_type: str
    upload_type: str
    status: str
    created_at: datetime


class UploadListResponse(BaseModel):
    uploads: list[UploadListItem]
