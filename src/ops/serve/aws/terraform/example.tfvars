# Copy to llmep.tfvars (git-ignored), fill in, then: terraform plan -var-file=llmep.tfvars
build_dir          = "../../../../../build/aws" # <repo>/build/aws
alarm_email        = "you@example.com"
api_keys           = { "sk-change-me-sales" = "sales", "sk-change-me-support" = "support" }
modal_pool_url     = "https://<workspace>--llmep-llm-short-serve.modal.run"
modal_proxy_key    = "wk-..."
modal_proxy_secret = "ws-..."
modal_pool_target  = "llmep-llm-short/serve"
slots_per_replica  = 8
max_replicas       = 4
batch_reserve      = 1
