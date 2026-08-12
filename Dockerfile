# Dockerfile
# ----------
# Builds a container that serves the credit-risk model via the Flask API.
# Expects models/ to already contain trained artifacts (build the model
# via the training pipeline first, or add a training stage here if you
# want the image to train on build).
#
# Build:
#   docker build -t credit-risk-api:latest .
# Run:
#   docker run -p 8000:8000 credit-risk-api:latest

FROM python:3.11-slim

WORKDIR /app

# Install system deps needed by matplotlib/scikit-learn wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn

COPY src/ src/
COPY api/ api/
COPY models/ models/

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()" || exit 1

CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8000", "--timeout", "60", "api.app:app"]
