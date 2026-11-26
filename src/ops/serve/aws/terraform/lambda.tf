# Packages come from `python src/ops/serve/aws/build.py`. Settings do not live in the package: each function gets a
# small layer holding its rendered YAML (/opt/config/<name>.yaml), so the code is the same one the laptop runs.
locals {
  app_zip       = "${var.build_dir}/app.zip"
  deps_web_zip  = "${var.build_dir}/deps-web.zip"
  deps_scaler   = "${var.build_dir}/deps-scaler.zip"
  department_of = var.api_keys
  worker_keys   = { for dept in distinct(values(var.api_keys)) : dept => [for k, d in var.api_keys : k if d == dept][0] }

  config_early = {
    gateway = templatefile("${path.module}/configs/gateway.yaml.tftpl", {
      region    = var.region, table = aws_dynamodb_table.admission.name, batch_reserve = var.batch_reserve,
      api_keys  = var.api_keys, pool_url = var.modal_pool_url, slots = var.slots_per_replica,
      proxy_key = var.modal_proxy_key, proxy_secret = var.modal_proxy_secret,
    })
    scaler = templatefile("${path.module}/configs/scaler.yaml.tftpl", {
      region = var.region, table = aws_dynamodb_table.admission.name, target = var.modal_pool_target,
      slots  = var.slots_per_replica, max_replicas = var.max_replicas,
    })
  }

  # the worker calls the gateway, so this one needs its URL: it cannot share a resource with the gateway's own
  config_batch = templatefile("${path.module}/configs/batch.yaml.tftpl", {
    region      = var.region, table = aws_dynamodb_table.batches.name, bucket = aws_s3_bucket.batches.bucket,
    api_keys    = var.api_keys, worker_keys = local.worker_keys,
    gateway_url = trimsuffix(aws_lambda_function_url.gateway.function_url, "/"),
  })
}

data "archive_file" "config" {
  for_each    = local.config_early
  type        = "zip"
  output_path = "${path.module}/.build/config-${each.key}.zip"
  source {
    content  = each.value
    filename = "config/${each.key}.yaml"
  }
}

resource "aws_lambda_layer_version" "config" {
  for_each            = local.config_early
  layer_name          = "llmep-config-${each.key}"
  filename            = data.archive_file.config[each.key].output_path
  source_code_hash    = data.archive_file.config[each.key].output_base64sha256
  compatible_runtimes = ["python3.12"]
}

data "archive_file" "config_batch" {
  type        = "zip"
  output_path = "${path.module}/.build/config-batch.zip"
  source {
    content  = local.config_batch
    filename = "config/batch.yaml"
  }
}

resource "aws_lambda_layer_version" "config_batch" {
  layer_name          = "llmep-config-batch"
  filename            = data.archive_file.config_batch.output_path
  source_code_hash    = data.archive_file.config_batch.output_base64sha256
  compatible_runtimes = ["python3.12"]
}

resource "aws_lambda_layer_version" "deps_web" {
  layer_name          = "llmep-deps-web"
  filename            = local.deps_web_zip
  source_code_hash    = filebase64sha256(local.deps_web_zip)
  compatible_runtimes = ["python3.12"]
}

resource "aws_lambda_layer_version" "deps_scaler" {
  layer_name          = "llmep-deps-scaler"
  filename            = local.deps_scaler
  source_code_hash    = filebase64sha256(local.deps_scaler)
  compatible_runtimes = ["python3.12"]
}

locals {
  web_env = {
    AWS_LAMBDA_EXEC_WRAPPER      = "/opt/bootstrap"
    AWS_LWA_PORT                 = "8080"
    AWS_LWA_INVOKE_MODE          = "response_stream"
    AWS_LWA_READINESS_CHECK_PATH = "/health"
  }

  # the gateway is apart: the worker's config needs its URL, and the URL needs the function
  gateway = {
    handler = "run-gateway.sh", timeout = 900, memory = 512
    layers  = [local.web_adapter_layer, aws_lambda_layer_version.deps_web.arn, aws_lambda_layer_version.config["gateway"].arn]
    env     = merge(local.web_env, { LLMEP_CONFIG = "/opt/config/gateway.yaml" })
  }

  fn = {
    batch-api = {
      handler = "run-batch-api.sh", timeout = 60, memory = 512
      layers  = [local.web_adapter_layer, aws_lambda_layer_version.deps_web.arn, aws_lambda_layer_version.config_batch.arn]
      env     = merge(local.web_env, { LLMEP_CONFIG = "/opt/config/batch.yaml" })
    }
    worker = {
      handler = "serve.apps.serverless.worker.handler", timeout = 300, memory = 512
      layers  = [aws_lambda_layer_version.deps_web.arn, aws_lambda_layer_version.config_batch.arn]
      env     = { LLMEP_CONFIG = "/opt/config/batch.yaml" }
    }
    sweeper = {
      handler = "serve.apps.serverless.worker.sweeper_handler", timeout = 120, memory = 512
      layers  = [aws_lambda_layer_version.deps_web.arn, aws_lambda_layer_version.config_batch.arn]
      env     = { LLMEP_CONFIG = "/opt/config/batch.yaml" }
    }
    scaler = {
      # 55 s: shorter than the schedule period, so two scalers never overlap (the account cannot reserve concurrency)
      handler = "serve.apps.serverless.scaler.handler", timeout = 55, memory = 256
      layers  = [aws_lambda_layer_version.deps_scaler.arn, aws_lambda_layer_version.config["scaler"].arn]
      env = {
        LLMEP_CONFIG        = "/opt/config/scaler.yaml"
        LLMEP_TICK_WINDOW_S = "45"
        LLMEP_SSM_ENV       = join(",", [for p, v in local.ssm_params : "${p}=${v}"])
        HOME                = "/tmp" # the Modal client writes its settings under $HOME
      }
    }
  }
}

resource "aws_cloudwatch_log_group" "fn" {
  for_each          = local.fn
  name              = "/aws/lambda/llmep-${each.key}"
  retention_in_days = var.log_retention_days
}

resource "aws_lambda_function" "fn" {
  for_each         = local.fn
  function_name    = "llmep-${each.key}"
  role             = aws_iam_role.fn[each.key].arn
  runtime          = "python3.12"
  architectures    = ["x86_64"]
  handler          = each.value.handler
  filename         = local.app_zip
  source_code_hash = filebase64sha256(local.app_zip)
  timeout          = each.value.timeout
  memory_size      = each.value.memory
  layers           = each.value.layers
  environment {
    variables = each.value.env
  }
  depends_on = [aws_cloudwatch_log_group.fn, aws_iam_role_policy_attachment.logs]
}

resource "aws_cloudwatch_log_group" "gateway" {
  name              = "/aws/lambda/llmep-gateway"
  retention_in_days = var.log_retention_days
}

resource "aws_lambda_function" "gateway" {
  function_name    = "llmep-gateway"
  role             = aws_iam_role.fn["gateway"].arn
  runtime          = "python3.12"
  architectures    = ["x86_64"]
  handler          = local.gateway.handler
  filename         = local.app_zip
  source_code_hash = filebase64sha256(local.app_zip)
  timeout          = local.gateway.timeout
  memory_size      = local.gateway.memory
  layers           = local.gateway.layers
  environment {
    variables = local.gateway.env
  }
  depends_on = [aws_cloudwatch_log_group.gateway, aws_iam_role_policy_attachment.logs]
}

# The two HTTP functions: a public Function URL (the apps check the API key themselves), response streaming.

resource "aws_lambda_function_url" "gateway" {
  function_name      = aws_lambda_function.gateway.function_name
  authorization_type = "NONE"
  invoke_mode        = "RESPONSE_STREAM"
}

resource "aws_lambda_function_url" "batch_api" {
  function_name      = aws_lambda_function.fn["batch-api"].function_name
  authorization_type = "NONE"
  invoke_mode        = "RESPONSE_STREAM"
}

# Creating a Function URL with authorization NONE adds both public-access statements to the function's policy
# by itself (InvokeFunctionUrl and, since late 2025, InvokeFunction); a Terraform permission with the same
# statement id only conflicts with them.

# The worker: one SQS message per invocation, a failed message goes back (and, after 5 receives, to the DLQ).
resource "aws_lambda_event_source_mapping" "worker" {
  event_source_arn        = aws_sqs_queue.tasks.arn
  function_name           = aws_lambda_function.fn["worker"].arn
  batch_size              = 1
  enabled                 = var.worker_trigger_enabled # false: SQS is not polled, tasks wait in the queue
  function_response_types = ["ReportBatchItemFailures"]
  scaling_config {
    maximum_concurrency = var.worker_concurrency
  }
}

# Scaler: once a minute. Sweeper: every `sweeper_schedule` (5 minutes: it only looks for batches idle for 5 minutes or past 24 h).
# The rule names keep "every-minute" because renaming a rule would replace it.
resource "aws_cloudwatch_event_rule" "every_minute" {
  for_each            = toset(["sweeper", "scaler"])
  name                = "llmep-${each.key}-every-minute"
  schedule_expression = each.key == "sweeper" ? var.sweeper_schedule : "rate(1 minute)"
  # switched off between checks: the scaler can start a GPU, the sweeper reads the tables on its schedule
  state = (each.key == "scaler" ? var.scaler_schedule_enabled : var.sweeper_schedule_enabled) ? "ENABLED" : "DISABLED"
}

resource "aws_cloudwatch_event_target" "every_minute" {
  for_each = aws_cloudwatch_event_rule.every_minute
  rule     = each.value.name
  arn      = aws_lambda_function.fn[each.key].arn
}

resource "aws_lambda_permission" "schedule" {
  for_each      = aws_cloudwatch_event_rule.every_minute
  statement_id  = "AllowEventBridge"
  function_name = aws_lambda_function.fn[each.key].function_name
  action        = "lambda:InvokeFunction"
  principal     = "events.amazonaws.com"
  source_arn    = each.value.arn
}
