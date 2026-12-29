"""Shapes of the data that the API receives and returns."""

from pydantic import BaseModel


class UploadResponse(BaseModel):
    """Returned after a document is uploaded."""

    doc_id: str
    filename: str
    chunks: int


class QuestionRequest(BaseModel):
    """Sent by the user to ask a question about a document."""

    doc_id: str
    question: str


class Source(BaseModel):
    """A part of the document that was used in the answer."""

    number: int
    location: str
    text: str


class AnswerResponse(BaseModel):
    """Returned with the answer to a question."""

    question: str
    answer: str
    sources: list[Source]
    searches: list[str]  # From the Planner
    supported: bool  # From the Validator
    reason: str  # From the Validator
