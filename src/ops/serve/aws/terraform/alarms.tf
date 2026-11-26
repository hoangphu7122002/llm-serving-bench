resource "aws_sns_topic" "alerts" {
  name = "llmep-alerts"
}

resource "aws_sns_topic_subscription" "email" {
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alarm_email # AWS sends a confirmation mail first
}

# A task in the dead-letter queue is a request nobody answered: say so.
resource "aws_cloudwatch_metric_alarm" "dlq" {
  alarm_name          = "llmep-batch-dlq-not-empty"
  namespace           = "AWS/SQS"
  metric_name         = "ApproximateNumberOfMessagesVisible"
  dimensions          = { QueueName = aws_sqs_queue.tasks_dlq.name }
  statistic           = "Maximum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
}

# llmep-zero: one dollar a month on what carries the tag project=llmep. The tag must be activated as a cost
# allocation tag in Billing once (it applies from then on, after up to a day).
resource "aws_budgets_budget" "zero" {
  name         = "llmep-zero"
  budget_type  = "COST"
  limit_amount = "1"
  limit_unit   = "USD"
  time_unit    = "MONTHLY"
  cost_filter {
    name   = "TagKeyValue"
    values = ["user:project$llmep"]
  }
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.alarm_email]
  }
}
