"""Stores document chunks in ChromaDB and searches them by meaning."""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import CHROMA_DIR, EMBEDDING_MODEL

BATCH_SIZE = 1000

# Runs on this computer. The model is downloaded once, on the first start.
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

# Saved on disk, so documents are still there after a restart
vector_store = Chroma(
    collection_name="document_chunks",
    embedding_function=embeddings,
    persist_directory=str(CHROMA_DIR),
    collection_configuration={"hnsw": {"space": "cosine"}},  # Cosine similarity
)


def add_chunks(doc_id: str, chunks: list[Document]) -> None:
    """Save the chunks with the ID of their document and their position in it."""
    for position, chunk in enumerate(chunks):
        chunk.metadata["doc_id"] = doc_id
        chunk.metadata["position"] = position
    ids = [f"{doc_id}-{position}" for position in range(len(chunks))]

    # ChromaDB limits how many chunks can be saved at once
    for start in range(0, len(chunks), BATCH_SIZE):
        end = start + BATCH_SIZE
        vector_store.add_documents(chunks[start:end], ids=ids[start:end])


def document_exists(doc_id: str) -> bool:
    """Check whether a document has been uploaded."""
    result = vector_store.get(where={"doc_id": doc_id}, limit=1)
    return len(result["ids"]) > 0


def search(doc_id: str, searches: list[str]) -> list[Document]:
    """Find the 4 closest chunks for each search, and add the chunk before and after each one.

    The neighbours keep a list together with its heading when the text
    was split between them.
    """
    positions = set()  # A set, so the same chunk is never added twice
    for text in searches:
        for match in vector_store.similarity_search(text, k=4, filter={"doc_id": doc_id}):
            position = match.metadata["position"]
            positions.update([position - 1, position, position + 1])

    # Positions that do not exist, such as -1, are ignored by ChromaDB
    chunks = vector_store.get_by_ids([f"{doc_id}-{position}" for position in positions])
    return sorted(chunks, key=lambda chunk: chunk.metadata["position"])
