"""The DynamoDB tables of the serverless stack, created idempotently. Vendor: AWS (boto3).

Used by the local stack (DynamoDB Local, `python -m serve.apps.serverless.local init`). The cloud tables come
from Terraform with the same keys: `pk` string hash key, on-demand billing, TTL attribute `ttl` /
`expires_at`."""

from __future__ import annotations

import time

TABLES = ("llmep-admission", "llmep-batches")


def create_tables(retries: int = 30, **resource_kwargs) -> list[str]:
    """Create the missing tables, waiting until the endpoint answers. Returns the names it created."""
    import boto3  # noqa: PLC0415
    from botocore.exceptions import BotoCoreError, ClientError  # noqa: PLC0415

    db, created = boto3.resource("dynamodb", **resource_kwargs), []
    for attempt in range(retries):
        try:
            have = {t.name for t in db.tables.all()}
            break
        except (BotoCoreError, ClientError):
            if attempt == retries - 1:
                raise
            time.sleep(1)
    for name in TABLES:
        if name in have:
            continue
        db.create_table(
            TableName=name,
            KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        created.append(name)
    return created
