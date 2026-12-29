"""Reads a document, cleans its text and splits it into small chunks."""

import re
from pathlib import Path

import pandas as pd
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_OVERLAP, CHUNK_SIZE

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
)


def get_extension(filename: str) -> str:
    """Return the file extension in lower case, for example 'pdf'."""
    return Path(filename).suffix.lower().lstrip(".")


def clean_text(text: str) -> str:
    """Remove extra spaces and blank lines, and use one style of bullet."""
    text = re.sub(r"[\u2022\uf0b7]", "- ", text)  # Bullet symbols become dashes
    text = re.sub(r"[ \t\u00a0]+", " ", text)  # Many spaces become one
    text = re.sub(r" ?\r?\n ?", "\n", text)  # No spaces around line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)  # At most one blank line
    return text.strip()


def load_table(path: Path, extension: str) -> list[Document]:
    """Read a CSV or Excel file. Each row becomes text such as 'Pose: Tree Pose'."""
    options = {"dtype": str, "keep_default_na": False}
    if extension == "csv":
        sheets = {"CSV": pd.read_csv(path, **options)}
    else:
        sheets = pd.read_excel(path, sheet_name=None, **options)  # All sheets

    documents = []
    for sheet_name, table in sheets.items():
        for row_number, row in enumerate(table.to_dict("records"), start=2):  # Row 1 = headers
            text = "\n".join(f"{column}: {value}" for column, value in row.items() if value)
            documents.append(
                Document(page_content=text, metadata={"sheet": sheet_name, "row": row_number})
            )
    return documents


def load_document(path: Path) -> list[Document]:
    """Read a file with the reader that matches its type."""
    extension = get_extension(path.name)
    if extension in {"csv", "xlsx"}:
        return load_table(path, extension)
    if extension == "pdf":
        return PyPDFLoader(str(path)).load()
    if extension == "docx":
        return Docx2txtLoader(str(path)).load()
    return TextLoader(str(path), encoding="utf-8-sig").load()  # txt and md


def load_chunks(path: Path) -> list[Document]:
    """Read a file, clean its text and split it into chunks."""
    documents = load_document(path)
    for document in documents:
        document.page_content = clean_text(document.page_content)
    return text_splitter.split_documents(documents)
