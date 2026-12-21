FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MINIFIG_ROOT=/app HOST=0.0.0.0 PORT=7860

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[app]"

COPY app ./app
COPY artifacts/model.pt ./artifacts/model.pt

EXPOSE 7860
CMD ["python", "app/app.py"]
