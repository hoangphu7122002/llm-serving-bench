"""Safety net: a test never reaches a real AWS account (moto answers; these are dummy credentials)."""

import pytest


@pytest.fixture(autouse=True)
def no_real_aws(monkeypatch):
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SECURITY_TOKEN", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(k, "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
