FROM python:3.11-slim
 
LABEL maintainer="OpenEnv Hackathon"
LABEL description="Email Triage & Response RL Environment"
LABEL version="1.0.0"
 
WORKDIR /app
 
# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*
 
# Install Python deps first (separate layer for caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt
 
# Copy ALL application code in one step — avoids file-not-found
# errors from individual COPY lines with case-sensitive filenames
COPY . .
 
# Create non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser
 
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1
 
EXPOSE 7860
 
ENV PYTHONPATH=/app
 
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]