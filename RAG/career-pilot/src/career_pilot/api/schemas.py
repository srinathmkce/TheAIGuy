from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    provider: str | None = None  # "openai" | "gemini"


class FeedbackRequest(BaseModel):
    trace_id: str
    positive: bool
    comment: str | None = None
