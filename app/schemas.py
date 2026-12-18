from pydantic import BaseModel, Field


class DocumentIn(BaseModel):
    doc_id: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=200_000)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


class Source(BaseModel):
    doc_id: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    mode: str  # "llm" or "extractive"
    sources: list[Source]
