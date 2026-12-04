"""Version-independent configuration for the bucket-delta experiment."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class MemoryConfig:
    hidden_size: int = 4096
    writer_width: int = 128
    head_dim: int = 32
    heads: int = 2
    value_dim: int = 128
    key_dim: int = 32
    orders: tuple[int, ...] = (1, 2, 3)
    buckets: int = 16384
    right_window: int = 4
    seed: int = 17
    norm_epsilon: float = 1e-8
    cap_max: float | None = None
    cap_frequency_scale: float | None = None
    budget: float = 10.0
    fixed_write_beta: tuple[float, ...] = (0.8, 0.02)
    score_bias: float = math.log(0.05 / 0.95)
    value_path: str = "v75_factored"
    checkpoint_value_scale: bool = True

    def __post_init__(self):
        for name in ("hidden_size", "writer_width", "head_dim", "heads", "value_dim",
                     "key_dim", "buckets", "right_window"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.heads != 2:
            raise ValueError("the shared h1 key/query design requires exactly two heads")
        if self.value_path != "v75_factored" or self.value_dim != self.writer_width:
            raise ValueError("v75_factored requires value_dim == writer_width")
        if type(self.checkpoint_value_scale) is not bool:
            raise ValueError("checkpoint_value_scale must be a boolean")
        if not isinstance(self.orders, tuple) or not self.orders or any(
            type(order) is not int or order not in (1, 2, 3) for order in self.orders
        ) or tuple(sorted(set(self.orders))) != self.orders:
            raise ValueError("orders must be a strictly increasing subset of (1, 2, 3)")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("norm_epsilon", "cap_max", "cap_frequency_scale", "budget"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.score_bias):
            raise ValueError("score_bias must be finite")
        if (not isinstance(self.fixed_write_beta, tuple) or len(self.fixed_write_beta) != self.heads
                or any(isinstance(beta, bool) or not isinstance(beta, (int, float))
                       or not math.isfinite(beta) or not 0 < beta <= 1 for beta in self.fixed_write_beta)):
            raise ValueError("fixed_write_beta must be a tuple with one finite value in (0,1] per head")
        object.__setattr__(self, "fixed_write_beta", tuple(float(beta) for beta in self.fixed_write_beta))

    @property
    def feature_size(self) -> int:
        return 4 * self.hidden_size + self.head_dim

    @property
    def stored_value_dim(self) -> int:
        return self.value_dim + 1

    @property
    def state_shape(self) -> tuple[int, int, int]:
        return self.heads, self.stored_value_dim + 1, self.key_dim

    @property
    def state_elements(self) -> int:
        return math.prod(self.state_shape)

    def to_dict(self) -> dict:
        result = asdict(self)
        result["orders"] = list(self.orders)
        result["fixed_write_beta"] = list(self.fixed_write_beta)
        return result

    @classmethod
    def from_dict(cls, values: dict) -> "MemoryConfig":
        values = dict(values)
        if "orders" in values:
            values["orders"] = tuple(values["orders"])
        if isinstance(values.get("fixed_write_beta"), (list, tuple)):
            values["fixed_write_beta"] = tuple(values["fixed_write_beta"])
        return cls(**values)
