"""Start the dashboard and API:  uv run compas-dashboard

Opens http://127.0.0.1:8000 in the browser once the models are loaded.
Run the pipeline first (uv run compas-pipeline) so the MLflow registry exists.
"""
import os
import sys

import uvicorn

from compas_fairness import config as cfg


def main() -> None:
    sys.path.insert(0, str(cfg.PROJECT_ROOT))      # app/ lives next to src/
    os.environ.setdefault("COMPAS_OPEN_BROWSER", "1")
    from app.main import app

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
