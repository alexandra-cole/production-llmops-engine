# AI DRAFT (first pass, unaudited) - Dockerfile
FROM python:3.11

WORKDIR /app

RUN pip install uv

COPY . .

RUN uv sync

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
