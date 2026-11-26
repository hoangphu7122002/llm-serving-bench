"""Root test config. tests/serve needs the serve venv (fastapi, redis, boto3, moto), which the root venv
lacks: the root `pytest` skips it; `make serve-test` runs it with SERVE_TESTS=1."""

import os

collect_ignore = [] if os.environ.get("SERVE_TESTS") == "1" else ["serve"]
