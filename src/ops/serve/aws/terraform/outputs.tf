output "gateway_url" {
  value = aws_lambda_function_url.gateway.function_url
}

output "batch_api_url" {
  value = aws_lambda_function_url.batch_api.function_url
}

output "dlq_url" {
  value = aws_sqs_queue.tasks_dlq.url
}
