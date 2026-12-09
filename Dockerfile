FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-cache-dir .

# The model artifact is produced by the training job and copied in at build time
COPY artifacts/model.joblib /app/artifacts/model.joblib

RUN useradd --create-home app
USER app
ENV MODEL_PATH=/app/artifacts/model.joblib
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "fraud.serve:app", "--host", "0.0.0.0", "--port", "8000"]
