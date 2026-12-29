"""Streamlit page to upload a document and chat with it."""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
FILE_TYPES = ["pdf", "docx", "txt", "md", "csv", "xlsx"]
MAX_FILE_MB = 20


def call_api(path: str, **data) -> tuple[dict | None, str | None]:
    """Send a request to the backend. Return the result, or an error message."""
    try:
        response = requests.post(f"{API_URL}{path}", timeout=180, **data)
    except requests.RequestException:
        return None, "The backend is not reachable. Start the FastAPI server first."

    if response.ok:
        return response.json(), None

    try:
        return None, str(response.json()["detail"])
    except (ValueError, KeyError):
        return None, "Something went wrong in the backend."


def upload_document(file) -> None:
    """Send a new file to the backend and start an empty chat for it."""
    with st.spinner(f"Reading {file.name}..."):
        document, error = call_api(
            "/upload-document", files={"file": (file.name, file.getvalue())}
        )
    st.session_state.file_id = file.file_id
    st.session_state.document = document
    st.session_state.upload_error = error
    st.session_state.messages = []


def show_answer(result: dict) -> None:
    """Show the answer, its sources and what the agents did."""
    st.markdown(result["answer"])

    if result["supported"]:
        st.caption("✅ Checked against the document")
    else:
        st.caption("⚠️ No supported answer was found")

    for source in result["sources"]:
        with st.expander(f"Source [{source['number']}]: {source['location']}", icon="📄"):
            st.code(source["text"], language=None, wrap_lines=True)

    with st.expander("How the agents worked", icon="🤖"):
        st.markdown("**Planner** searched for:")
        for search in result["searches"]:
            st.markdown(f"- {search}")
        st.markdown(f"**Validator** said: {result['reason']}")


st.set_page_config(page_title="Agentic Document Assistant", page_icon="📚")

# ===================== Sidebar: upload =====================
with st.sidebar:
    st.header("📁 Your document")
    file = st.file_uploader(
        "Choose a file to upload", type=FILE_TYPES, max_upload_size=MAX_FILE_MB
    )

    # Streamlit runs this file on every click, so upload only when the file is new
    if file and file.file_id != st.session_state.get("file_id"):
        upload_document(file)

    document = st.session_state.get("document")
    if st.session_state.get("upload_error"):
        st.error(st.session_state.upload_error)
    if document:
        st.success(f"**{document['filename']}** is ready ({document['chunks']} chunks)")
        if st.button("Clear chat", icon="🗑️", width="stretch"):
            st.session_state.messages = []

    st.divider()
    st.caption("Built with FastAPI, LangGraph, ChromaDB, Hugging Face and Gemini")

# ===================== Main page: chat =====================
st.title("📚 Agentic Document Assistant")
st.write("Ask questions about your document and get checked answers with sources.")

if not document:
    st.info("Upload a document in the sidebar to start.", icon="👈")
    for column, title, text in zip(
        st.columns(3),
        ["1. Upload", "2. Ask", "3. Check"],
        [
            "Add a PDF, Word, Excel, CSV, TXT or Markdown file.",
            "Type a question in your own words.",
            "Open the sources to see where the answer came from.",
        ],
    ):
        with column.container(border=True):
            st.markdown(f"**{title}**")
            st.write(text)
    st.stop()

# Show the earlier questions and answers again
for message in st.session_state.messages:
    with st.chat_message("user"):
        st.markdown(message["question"])
    with st.chat_message("assistant"):
        show_answer(message)

question = st.chat_input(f"Ask a question about {document['filename']}")
if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Planning, searching, answering and checking..."):
            result, error = call_api(
                "/ask-questions", json={"doc_id": document["doc_id"], "question": question}
            )
        if result:
            show_answer(result)
            st.session_state.messages.append(result)
        else:
            st.error(error)
