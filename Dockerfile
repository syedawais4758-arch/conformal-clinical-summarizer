FROM python:3.12-slim AS base
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/models
WORKDIR /srv
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[tracking]"
# Bake the base verifier into the image so cold starts do not hit the Hub
RUN python -c "from transformers import AutoModelForSequenceClassification as M, AutoTokenizer as T; n='cross-encoder/nli-deberta-v3-xsmall'; T.from_pretrained(n); M.from_pretrained(n)"
COPY artifacts ./artifacts
RUN useradd -m app && chown -R app /srv /models
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "ccsafety.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
