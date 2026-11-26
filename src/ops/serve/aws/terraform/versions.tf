terraform {
  required_version = ">= 1.6"
  required_providers {
    aws     = { source = "hashicorp/aws", version = "~> 5.80" }
    archive = { source = "hashicorp/archive", version = "~> 2.6" }
  }
}

# Local state on purpose: one operator, nothing shared, nothing else to run. The state holds the rendered
# configs (API keys, the Modal proxy secret): keep it out of git (see .gitignore) and treat it as a secret.
provider "aws" {
  region  = var.region
  profile = var.profile
  default_tags {
    tags = { project = "llmep" }
  }
}
