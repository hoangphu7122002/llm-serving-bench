#!/bin/sh
# Started by the AWS Lambda Web Adapter (handler = run-batch-api.sh): the Batch API under uvicorn.
export PYTHONPATH=/var/task:/opt/python
exec python3 -m uvicorn --factory serve.apps.serverless.web:batch_api --host 0.0.0.0 --port 8080
