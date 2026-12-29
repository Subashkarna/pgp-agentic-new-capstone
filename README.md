# Agentic Document Assistant

Upload a document, ask questions in your own words, and get answers that are checked against the document and show their sources.

Capstone project for the PGP in Generative AI and ML, by Subash Karnapooshanam.

## Features

- Reads PDF, DOCX, TXT, MD, CSV and XLSX files (up to 20 MB)
- Searches by meaning, using Hugging Face embeddings and ChromaDB
- Uses four AI agents: Planner, Retriever, Answer Generator and Validator
- Shows the page, row or part of the document behind each answer
- Says so when the document does not have the answer

## How it works

```mermaid
flowchart LR
    U[User] --> S[Streamlit page]
    S --> F[FastAPI backend]
    F -->|upload| D[Read, clean and split]
    D --> C[(ChromaDB)]
    F -->|question| P[Planner]
    P --> R[Retriever]
    C --> R
    R --> G[Answer Generator]
    G --> V[Validator]
    V -->|not supported: try once more| G
    V -->|answer with sources| F
```

## Project structure

```
├── app/
│   ├── agents/workflow.py             The four agents (LangGraph)
│   ├── services/document_loader.py    Read, clean and split documents
│   ├── services/vector_store.py       Embeddings and search (ChromaDB)
│   ├── config.py                      Settings
│   ├── schemas.py                     Shape of API requests and responses
│   └── main.py                        FastAPI endpoints
├── frontend/streamlit_app.py          Web page
├── data/                              Uploaded files and the vector database
├── docs/                              Project document and results
├── samples/                           Sample files for testing
├── .env.example
├── requirements.txt
├── Dockerfile
└── docker-compose.yaml
```

## Run the project

You need Python 3.11 or later and a free Gemini API key from Google AI Studio. Run all commands from the project folder.

**1. Install (once)**

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and add your key to `GOOGLE_API_KEY`.

**2. Start the backend**

```bat
uvicorn app.main:app --port 8000
```

Wait for `Application startup complete`. The first start downloads the embedding model.

**3. Start the page in a second terminal**

```bat
venv\Scripts\activate
streamlit run frontend/streamlit_app.py --server.port 5000
```

- Page: http://localhost:5000
- API documentation: http://localhost:8000/docs

In Git Bash, use `source venv/Scripts/activate` and `cp` instead of `copy`.

**Docker (not tested yet):** add your key to `.env`, then run `docker compose up --build`.

## Try it

| File in `samples/` | Question | Expected answer |
|---|---|---|
| `yoga-guide.pdf` | How long is Corpse Pose in the daily routine? | 5 minutes |
| `yoga-poses.xlsx` | Which pose improves balance? | Tree Pose |
| `yoga-guide.md` | What is the price of a yoga mat? | The document does not mention it |

The architecture, workflow and limitations are in `docs/Project_Document.docx`. Test results are in `docs/Results.docx`.
