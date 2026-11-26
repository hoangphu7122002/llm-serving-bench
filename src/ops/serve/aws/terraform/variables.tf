variable "region" {
  type    = string
  default = "ap-southeast-1"
}

variable "profile" {
  type    = string
  default = "default"
}

variable "build_dir" {
  description = "Output of `python src/ops/serve/aws/build.py` (app.zip, deps-web.zip, deps-scaler.zip)."
  type        = string
}

variable "alarm_email" {
  description = "Receives the dead-letter-queue alarm and the budget alert."
  type        = string
}

variable "api_keys" {
  description = "Gateway and Batch API keys -> department, e.g. { \"sk-...\" = \"sales\" }. The worker calls the gateway with them."
  type        = map(string)
  sensitive   = true
}

variable "modal_pool_url" {
  description = "HTTPS URL of the Modal pool (the deployed Server)."
  type        = string
}

variable "modal_proxy_key" {
  type      = string
  sensitive = true
}

variable "modal_proxy_secret" {
  type      = string
  sensitive = true
}

variable "modal_pool_target" {
  description = "Where the Modal SDK finds the pool: app/function."
  type        = string
}

variable "slots_per_replica" {
  description = "Requests one pool replica takes at once (the pool's max-running-requests)."
  type        = number
}

variable "max_replicas" {
  type = number
}

variable "batch_reserve" {
  description = "Slots a batch task must leave free for chat."
  type        = number
}

variable "worker_concurrency" {
  description = "Tasks the batch worker runs at once (SQS event source maximum concurrency, at least 2). The account allows 10 concurrent Lambda executions in total, shared with everything else in it."
  type        = number
  default     = 2
}

variable "log_retention_days" {
  type    = number
  default = 14
}

variable "table_billing_mode" {
  description = "PAY_PER_REQUEST: nothing to size, a demo costs cents. PROVISIONED stays inside the always-free 25 units but throttles a burst."
  type        = string
  default     = "PAY_PER_REQUEST"
}

variable "scaler_schedule_enabled" {
  description = "false: the scaler is not started every minute, so nothing starts or stops a Modal replica (and no Lambda time is billed for it)."
  type        = bool
  default     = true
}

variable "sweeper_schedule" {
  description = "How often the sweeper looks for stuck batches. A batch counts as stuck after 5 minutes idle, so every minute is wasted calls."
  type        = string
  default     = "rate(5 minutes)"
}

variable "sweeper_schedule_enabled" {
  description = "false: stuck batches are not looked for on the schedule (nothing is lost, the sweeper catches up when it is on again)."
  type        = bool
  default     = true
}

variable "worker_trigger_enabled" {
  description = "false: the worker is not triggered by the queue (the trigger polls SQS all day). Tasks wait in the queue up to its retention."
  type        = bool
  default     = true
}
