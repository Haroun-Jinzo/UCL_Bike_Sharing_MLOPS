# Lightweight Dockerfile for API only
FROM python:3.10-slim

WORKDIR /app

# Install PyTorch CPU separately
RUN pip install --no-cache-dir torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu

# Install other API dependencies
RUN pip install --no-cache-dir \
    fastapi==0.109.0 \
    uvicorn[standard]==0.27.0 \
    pydantic>=2.0 \
    numpy==1.24.3 \
    scikit-learn==1.3.0 \
    joblib==1.3.2

# Copy only what's needed for API
COPY src/api/ ./src/api/

# Create directories
RUN mkdir -p models data/processed

ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
