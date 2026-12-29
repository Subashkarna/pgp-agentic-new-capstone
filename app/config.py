"""Settings used by the whole application."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent  # The project folder
load_dotenv(BASE_DIR / ".env")

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY is not set. Add it to the .env file.")

# Gemini models
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
BACKUP_MODEL = os.getenv("BACKUP_MODEL", "gemini-3.5-flash-lite")  # Used if the first fails

# Hugging Face model that turns text into numbers for searching
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Folders
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
CHROMA_DIR = BASE_DIR / "data" / "chroma"

# Documents
ALLOWED_EXTENSIONS = {"txt", "md", "pdf", "docx", "csv", "xlsx"}
MAX_FILE_MB = 20
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
