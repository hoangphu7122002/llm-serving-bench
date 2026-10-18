data "aws_caller_identity" "me" {}

locals {
  account = data.aws_caller_identity.me.account_id
  # AWS Lambda Web Adapter 1.0.1 (x86_64), public layer of the adapter's authors; looked up and found in this region
  web_adapter_layer = "arn:aws:lambda:${var.region}:753240598075:layer:LambdaAdapterLayerX86:28"
  ssm_params        = ["/llmep/modal-token-id", "/llmep/modal-token-secret"]
}
