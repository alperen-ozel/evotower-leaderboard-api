FROM python:3.12-slim

# No .pyc files, and log lines appear immediately in `docker logs`.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application modules (main, service, repository, llm, rag, assistant, ...) and the
# knowledge base the assistant searches. See .dockerignore for what is left out.
COPY *.py ./
COPY docs ./docs

# Run as a normal user; /app must be writable because SQLite creates scores.db there.
RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
# Without LLM_API_KEY the assistant runs offline. Pass keys at run time, never at build time:
#   docker run --env-file .env -p 8000:8000 leaderboard-api
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
