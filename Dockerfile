# COMPAS fairness demo: builds data, models, MLflow registry and model card
# inside the image, then serves the FastAPI demo.
FROM python:3.12-slim

# uv (same tool as on the laptop)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

# 1) Dependencies only (cached layer: rebuilt only if uv.lock changes)
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-install-project --no-dev

# 2) Project code
COPY src ./src
COPY app ./app
COPY model_card/MODEL_CARD_TEMPLATE.md ./model_card/
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# 3) Run the whole pipeline (steps b -> h): data download, audits, figures,
#    MLflow tracking + registry (@champion / @challenger), model card
RUN python -m compas_fairness.pipeline

# 4) Serve the demo
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]