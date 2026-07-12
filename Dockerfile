# ═══════════════════════════════════════════════════════════════════════════
# Dockerfile — Customer Intelligence System
# Builds a single container running both Streamlit and FastAPI
# ═══════════════════════════════════════════════════════════════════════════

FROM python:3.11-slim

# Metadata
LABEL maintainer="Ninad Joshi, Rajvi Thacker"
LABEL description="Multi-Stage Customer Intelligence System"
LABEL version="1.0.0"

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Create necessary directories
RUN mkdir -p models logs

# Run training pipeline to generate model artifacts
RUN python train_pipeline.py

# Expose ports
EXPOSE 8501 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start both services using a simple entrypoint script
COPY <<EOF /app/entrypoint.sh
#!/bin/bash
# Start FastAPI in background
uvicorn api.main:app --host 0.0.0.0 --port 8000 &

# Start Streamlit in foreground
streamlit run streamlit_app/app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false
EOF

RUN chmod +x /app/entrypoint.sh
CMD ["/app/entrypoint.sh"]
