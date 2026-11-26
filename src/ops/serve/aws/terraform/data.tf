data "aws_caller_identity" "me" {}

locals {
  account = data.aws_caller_identity.me.account_id
  # AWS Lambda Web Adapter 1.0.1 (x86_64), public layer of the adapter's authors; looked up and found in this region
  web_adapter_layer = "arn:aws:lambda:${var.region}:753240598075:layer:LambdaAdapterLayerX86:28"
  # Parameter Store name -> environment variable the Modal SDK reads (created by hand, see the README)
  ssm_params = {
    "/llmep/modal-token-id"     = "MODAL_TOKEN_ID"
    "/llmep/modal-token-secret" = "MODAL_TOKEN_SECRET"
  }
}
