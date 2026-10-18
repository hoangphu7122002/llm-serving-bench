# Two tables, one `pk` string key each. TTL attributes are the ones the adapters write (expires_at, ttl).
resource "aws_dynamodb_table" "admission" {
  name         = "llmep-admission"
  billing_mode = var.table_billing_mode
  hash_key     = "pk"
  attribute {
    name = "pk"
    type = "S"
  }
  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }
  read_capacity  = var.table_billing_mode == "PROVISIONED" ? 15 : null
  write_capacity = var.table_billing_mode == "PROVISIONED" ? 15 : null
}

resource "aws_dynamodb_table" "batches" {
  name         = "llmep-batches"
  billing_mode = var.table_billing_mode
  hash_key     = "pk"
  attribute {
    name = "pk"
    type = "S"
  }
  ttl {
    attribute_name = "ttl"
    enabled        = true
  }
  read_capacity  = var.table_billing_mode == "PROVISIONED" ? 5 : null
  write_capacity = var.table_billing_mode == "PROVISIONED" ? 5 : null
}

resource "aws_s3_bucket" "batches" {
  bucket = "llmep-batches-${local.account}"
}

resource "aws_s3_bucket_public_access_block" "batches" {
  bucket                  = aws_s3_bucket.batches.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "batches" {
  bucket = aws_s3_bucket.batches.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# A batch lives 24 h plus its results are kept a while; the files go after 14 days (the table rows do too).
resource "aws_s3_bucket_lifecycle_configuration" "batches" {
  bucket = aws_s3_bucket.batches.id
  rule {
    id     = "expire"
    status = "Enabled"
    filter {}
    expiration {
      days = 14
    }
  }
}

# The queue the Batch API fills and the worker drains. The code asks for `batch-tasks` and `batch-tasks-dlq`
# under the prefix `llmep-` (tasks.name_prefix). The worker dead-letters by hand after its last attempt; the
# redrive policy only catches a message whose function crashed or timed out.
resource "aws_sqs_queue" "tasks_dlq" {
  name                      = "llmep-batch-tasks-dlq"
  message_retention_seconds = 1209600
}

resource "aws_sqs_queue" "tasks" {
  name                       = "llmep-batch-tasks"
  visibility_timeout_seconds = 360 # more than the worker's timeout (300 s), as the trigger requires
  message_retention_seconds  = 345600
  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.tasks_dlq.arn
    maxReceiveCount     = 5
  })
}
