FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY configs ./configs
COPY evals ./evals
COPY src ./src

RUN uv sync --no-dev

EXPOSE 8000

CMD ["uv", "run", "aria", "serve", "--host", "0.0.0.0", "--port", "8000"]
