"""Memory footprint of a model, derived from its Hugging Face config.json (dense or mixture-of-experts)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    params: int
    layers: int
    kv_heads: int
    head_dim: int
    weight_bytes: float = 2  # bytes per weight: 2 = bf16, 1 = FP8
    kv_bytes: float = 2  # bytes per KV element: 2 = bf16, 1 = FP8
    hidden: int = 0  # hidden size (activations exchanged by tensor-parallel all-reduce)
    experts: int = 0  # MoE: experts per layer (0 = dense)
    experts_per_tok: int = 0  # MoE: experts each token is routed to
    expert_params: int = 0  # MoE: parameters inside all experts of all layers

    @classmethod
    def from_hf_config(
        cls, config: dict, params: int, weight_bytes: float = 2, kv_bytes: float = 2
    ) -> ModelSpec:
        head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
        experts = config.get("num_experts", 0) or 0
        # every layer is an MoE layer (decoder_sparse_step 1, no mlp_only_layers): gate, up, down per expert
        expert_params = (
            config["num_hidden_layers"]
            * experts
            * 3
            * config["hidden_size"]
            * config["moe_intermediate_size"]
            if experts
            else 0
        )
        return cls(
            params,
            config["num_hidden_layers"],
            config["num_key_value_heads"],
            head_dim,
            weight_bytes,
            kv_bytes,
            hidden=config.get("hidden_size", 0),
            experts=experts,
            experts_per_tok=config.get("num_experts_per_tok", 0) if experts else 0,
            expert_params=expert_params,
        )

    @property
    def weight_bytes_total(self) -> float:
        return self.params * self.weight_bytes

    @property
    def kv_bytes_per_token(self) -> float:
        """K and V for every layer and KV head: 2 × layers × kv_heads × head_dim × bytes."""
        return 2 * self.layers * self.kv_heads * self.head_dim * self.kv_bytes

    @property
    def shared_params(self) -> int:
        """Parameters every token uses: attention, router, norms, embeddings (all of them when dense)."""
        return self.params - self.expert_params

    @property
    def active_params(self) -> float:
        """Parameters one token computes with: shared + its experts_per_tok of the experts."""
        if not self.experts:
            return self.params
        return self.shared_params + self.expert_params * self.experts_per_tok / self.experts

    def touched_fraction(self, tokens: int) -> float:
        """Share of experts a batch of `tokens` tokens routes to: 1 − (1 − k/E)^tokens.

        Assumes uniform, independent routing; real routers favour some experts, so this is an upper bound.
        """
        if not self.experts:
            return 1.0
        return 1 - (1 - self.experts_per_tok / self.experts) ** tokens

    def weight_bytes_read(self, tokens: int) -> float:
        """Weight bytes one forward pass over `tokens` tokens reads: shared + the experts they touch."""
        return (self.shared_params + self.expert_params * self.touched_fraction(tokens)) * self.weight_bytes
