"""FastAPI backend: upload a document and ask questions about it."""

import logging
import uuid

from fastapi import FastAPI, HTTPException, UploadFile
from langchain_core.exceptions import ModelAPIError, ModelRateLimitError

from app.agents.workflow import answer_question
from app.config import ALLOWED_EXTENSIONS, MAX_FILE_MB, UPLOAD_DIR
from app.schemas import AnswerResponse, QuestionRequest, UploadResponse
from app.services.document_loader import get_extension, load_chunks
from app.services.vector_store import add_chunks, document_exists

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Document Analysis API")


@app.get("/health-check")
def health_check() -> dict:
    """Confirm that the API is running."""
    return {"status": "ok"}


@app.post("/upload-document")
def upload_document(file: UploadFile) -> UploadResponse:
    """Save the file, split it into chunks and store them in ChromaDB."""
    extension = get_extension(file.filename or "")
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Only PDF, DOCX, TXT, MD, CSV and XLSX files are allowed.")
    if file.size > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {MAX_FILE_MB} MB.")

    doc_id = str(uuid.uuid4())
    path = UPLOAD_DIR / f"{doc_id}.{extension}"

    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(file.file.read())
        chunks = load_chunks(path)
        if chunks:
            add_chunks(doc_id, chunks)
    except Exception as error:
        logger.exception("Upload failed")
        path.unlink(missing_ok=True)
        raise HTTPException(500, f"Could not process the document: {error}") from error

    if not chunks:
        path.unlink()
        raise HTTPException(400, "No text was found in the document.")

    logger.info("Uploaded %r as %s (%d chunks)", file.filename, doc_id, len(chunks))
    return UploadResponse(doc_id=doc_id, filename=file.filename, chunks=len(chunks))


@app.post("/ask-questions")
def ask_questions(request: QuestionRequest) -> AnswerResponse:
    """Answer a question about an uploaded document."""
    question = request.question.strip()
    if not question:
        raise HTTPException(400, "Please enter a question.")
    if not document_exists(request.doc_id):
        raise HTTPException(404, "Please upload a document first.")

    try:
        result = answer_question(request.doc_id, question)
    except (ModelAPIError, ModelRateLimitError) as error:
        logger.exception("Gemini is not available")
        message = "Gemini is busy or its free limit is reached. Please try again in a minute."
        raise HTTPException(503, message) from error
    except Exception as error:
        logger.exception("Question failed")
        raise HTTPException(500, f"Could not answer the question: {error}") from error

    logger.info("Answered %r (supported: %s)", question, result["supported"])
    return AnswerResponse(**result)
