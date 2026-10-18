"""Secrets from AWS Systems Manager Parameter Store into environment variables. Vendor: AWS (boto3).

A SecureString parameter is decrypted on read; the value goes to the process environment only, so the SDK
that wants it (the Modal client reads MODAL_TOKEN_ID / MODAL_TOKEN_SECRET) finds it without a file."""

from __future__ import annotations

import os


def export_to_env(names: dict[str, str], client=None, environ=None, **client_kwargs) -> None:
    """`names` maps a parameter name to the environment variable that receives its value."""
    if client is None:
        import boto3  # noqa: PLC0415

        client = boto3.client("ssm", **client_kwargs)
    environ = os.environ if environ is None else environ
    for parameter, variable in names.items():
        environ[variable] = client.get_parameter(Name=parameter, WithDecryption=True)["Parameter"]["Value"]
