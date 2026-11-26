"""Tests of src/serve. Run them with `make serve-test` (the .venv-serve venv: fastapi, redis, boto3, moto);
the root `pytest` skips this folder unless SERVE_TESTS=1 (tests/conftest.py).

Safety net: a test never reaches a real AWS account (moto answers; these are dummy credentials).
"""

import sys
from pathlib import Path

import pytest

# src/ (for `serve.*`) comes from the root pytest config; the fakes of these tests are imported by name
FAKES = str(Path(__file__).resolve().parent / "fakes")
if FAKES not in sys.path:
    sys.path.insert(0, FAKES)


@pytest.fixture(autouse=True)
def no_real_aws(monkeypatch):
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SECURITY_TOKEN", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(k, "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
