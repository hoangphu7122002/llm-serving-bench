"""Memory footprint of a model, derived from its Hugging Face config.json."""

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

    @classmethod
    def from_hf_config(
        cls, config: dict, params: int, weight_bytes: float = 2, kv_bytes: float = 2
    ) -> ModelSpec:
        head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
        return cls(
            params,
            config["num_hidden_layers"],
            config["num_key_value_heads"],
            head_dim,
            weight_bytes,
            kv_bytes,
        )

    @property
    def weight_bytes_total(self) -> float:
        return self.params * self.weight_bytes

    @property
    def kv_bytes_per_token(self) -> float:
        """K and V for every layer and KV head: 2 × layers × kv_heads × head_dim × bytes."""
        return 2 * self.layers * self.kv_heads * self.head_dim * self.kv_bytes
