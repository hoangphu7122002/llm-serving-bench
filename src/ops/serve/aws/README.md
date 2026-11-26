# Serverless endpoint on AWS (`ap-southeast-1`, everything `llmep-*`, tag `project=llmep`)

Nothing here runs by itself: `terraform apply` is a deliberate step. Terraform creates 55 resources, all new,
none of them touches what else is in the account (`terraform plan` first, it must say `0 to change, 0 to destroy`).

```
client -> Function URL -> llmep-gateway (Lambda, streaming) -> Modal pool (HTTPS, proxy token)
                              |  DynamoDB llmep-admission (slots, usage, scaler memory)
EventBridge 1/min -> llmep-scaler (Lambda, Modal SDK) -> Modal (min/max containers)
client -> Function URL -> llmep-batch-api -> S3 llmep-batches-<account> + SQS llmep-batch-tasks
SQS -> llmep-worker (Lambda, 1 task per call) -> gateway ;  EventBridge 1/min -> llmep-sweeper
DLQ llmep-batch-tasks-dlq -> alarm -> SNS -> email ;  budget llmep-zero (1 USD, tag project=llmep)
```

## Steps

```
python src/ops/serve/aws/build.py                           # app.zip + two layers in <repo>/build/aws (size checked)
aws ssm put-parameter --name /llmep/modal-token-id     --type SecureString --value ...   # once, not in Terraform
aws ssm put-parameter --name /llmep/modal-token-secret --type SecureString --value ...   # (keeps it out of the state)
cd src/ops/serve/aws/terraform && cp example.tfvars llmep.tfvars   # fill it in (git-ignored)
terraform init && terraform plan -var-file=llmep.tfvars     # read it
terraform apply -var-file=llmep.tfvars                      # then confirm the SNS mail
terraform destroy -var-file=llmep.tfvars                    # takes it all down again (the SSM parameters stay)
```

## Know before applying

- The account allows 10 concurrent Lambda executions **in total**, shared with whatever else runs in it (other
  `app-*` functions are there). A streaming chat holds one for its whole answer. Ask Service Quotas for more
  before a demo with many callers. For the same reason the scaler cannot reserve concurrency: it runs 45 s of
  each minute and times out at 55 s, so two never overlap.
- The Modal token is workspace-wide: rotate it after the test.
- The state file holds the API keys and the Modal proxy secret (they are rendered into the config layers). Local
  state, git-ignored, treat it as a secret.
- Not verified until the first apply: response streaming through the Function URL and the Web Adapter, cold start
  time, the SQS trigger with batch size 1, and the budget (its cost-allocation tag must be activated in Billing
  once; it counts from then on).
- Tables are on-demand (cents for a demo). Logs are kept 14 days, S3 files 14 days.
