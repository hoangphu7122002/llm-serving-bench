# One role per function, each with only what it uses.
locals {
  functions = ["gateway", "batch-api", "worker", "sweeper", "scaler"]

  dynamo_admission = [aws_dynamodb_table.admission.arn]
  dynamo_batches   = [aws_dynamodb_table.batches.arn]
  bucket_objects   = "${aws_s3_bucket.batches.arn}/*"

  statements = {
    gateway = [
      { actions = ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:UpdateItem", "dynamodb:BatchGetItem"], resources = local.dynamo_admission },
    ]
    batch-api = [
      { actions = ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:UpdateItem", "dynamodb:Scan"], resources = local.dynamo_batches },
      { actions = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"], resources = [local.bucket_objects, aws_s3_bucket.batches.arn] }, # ListBucket: a missing key answers 404, not 403
      { actions = ["sqs:GetQueueUrl", "sqs:SendMessage"], resources = [aws_sqs_queue.tasks.arn] },
    ]
    worker = [
      { actions = ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:UpdateItem", "dynamodb:Scan"], resources = local.dynamo_batches },
      { actions = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"], resources = [local.bucket_objects, aws_s3_bucket.batches.arn] }, # ListBucket: a missing key answers 404, not 403
      { actions = ["sqs:GetQueueUrl", "sqs:SendMessage", "sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:GetQueueAttributes", "sqs:ChangeMessageVisibility"], resources = [aws_sqs_queue.tasks.arn, aws_sqs_queue.tasks_dlq.arn] },
    ]
    sweeper = [
      { actions = ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:UpdateItem", "dynamodb:Scan"], resources = local.dynamo_batches },
      { actions = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"], resources = [local.bucket_objects, aws_s3_bucket.batches.arn] },
    ]
    scaler = [
      { actions = ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:UpdateItem"], resources = local.dynamo_admission },
      { actions = ["ssm:GetParameter"], resources = [for p in keys(local.ssm_params) : "arn:aws:ssm:${var.region}:${local.account}:parameter${p}"] },
    ]
  }
}

data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "fn" {
  for_each           = toset(local.functions)
  name               = "llmep-${each.key}"
  assume_role_policy = data.aws_iam_policy_document.assume.json
}

resource "aws_iam_role_policy_attachment" "logs" {
  for_each   = aws_iam_role.fn
  role       = each.value.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

data "aws_iam_policy_document" "fn" {
  for_each = local.statements
  dynamic "statement" {
    for_each = each.value
    content {
      actions   = statement.value.actions
      resources = statement.value.resources
    }
  }
}

resource "aws_iam_role_policy" "fn" {
  for_each = local.statements
  name     = "llmep-${each.key}"
  role     = aws_iam_role.fn[each.key].id
  policy   = data.aws_iam_policy_document.fn[each.key].json
}
