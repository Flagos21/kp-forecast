# Serving image: onnxruntime only, no PyTorch, so it stays small.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 KP_MODEL_DIR=/app/models

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY models ./models

RUN useradd --create-home api
USER api
EXPOSE 8000
CMD ["uvicorn", "kp_forecast.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
