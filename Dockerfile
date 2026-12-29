FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /project

# Install packages first, so Docker can reuse this layer when only code changes
# The CPU version of PyTorch is much smaller than the default GPU version
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Copy only what the app needs. The .env file is never copied.
COPY app/ app/
COPY frontend/ frontend/

# Run as a normal user instead of root
RUN useradd --create-home appuser && mkdir -p data && chown appuser data
USER appuser

# Download the embedding model now, so the container starts faster
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Starts the backend. docker-compose.yaml starts the frontend from the same image.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
