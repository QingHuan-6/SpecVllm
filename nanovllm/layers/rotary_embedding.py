from functools import lru_cache
from dataclasses import dataclass
import math
import torch
from torch import nn


@dataclass(frozen=True)
class YarnScaling:
    factor: float
    original_positions: int
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    attention_factor: float | None = None
    truncate: bool = True

    @classmethod
    def from_config(cls, rope_config, max_position):
        if not rope_config:
            return None
        rope_type = rope_config.get("rope_type", rope_config.get("type", "default"))
        if rope_type == "default":
            return None
        if rope_type != "yarn":
            raise ValueError(f"Unsupported RoPE scaling: {rope_type}")
        original = rope_config.get("original_max_position_embeddings", max_position)
        factor = float(rope_config.get("factor") or max_position / original)
        attention_factor = rope_config.get("attention_factor")
        if attention_factor is None and rope_config.get("mscale") and rope_config.get("mscale_all_dim"):
            growth = 0.1 * math.log(factor)
            attention_factor = (1 + rope_config["mscale"] * growth) / (1 + rope_config["mscale_all_dim"] * growth)
        return cls(factor, original, rope_config.get("beta_fast") or 32.0, rope_config.get("beta_slow") or 1.0,
                   attention_factor, rope_config.get("truncate", True))

    def frequencies(self, dim, base, position_frequencies):
        # 高频保持原状，低频按 factor 插值，中间频段平滑过渡。
        def boundary(rotations):
            return dim * math.log(self.original_positions / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low, high = boundary(self.beta_fast), boundary(self.beta_slow)
        if self.truncate:
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, dim - 1)
        high = high + 0.001 if low == high else high
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
        extrapolate = 1 - ramp
        interpolated = 1.0 / (self.factor * position_frequencies)
        unscaled = 1.0 / position_frequencies
        return interpolated * (1 - extrapolate) + unscaled * extrapolate


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    # 将两个半维向量配成对，再用 cos/sin 做二维旋转。
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        yarn: YarnScaling | None = None,
        compiled: bool = True,
        cann: bool = False,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        self.compiled = compiled
        self.cann = cann
        assert rotary_dim == head_size
        # 不同通道使用不同的旋转频率。启动时预先计算所有位置的 cos/sin，前向直接查表。
        position_frequencies = base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim)
        inv_freq = 1.0 / position_frequencies
        attention_factor = 1.0
        if yarn is not None:
            inv_freq = yarn.frequencies(rotary_dim, base, position_frequencies)
            attention_factor = yarn.attention_factor
            if attention_factor is None:
                attention_factor = 1.0 + 0.1 * math.log(yarn.factor)
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos() * attention_factor
        sin = freqs.sin() * attention_factor
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    def rotate(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # RoPE 根据 token 在序列里的绝对位置旋转 Q 和 K。V 不参与旋转。
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key

    rotate_compiled = torch.compile(rotate)

    def forward(self, positions, query, key):
        if self.cann:
            import torch_npu

            cos, sin = self.cos_sin_cache[positions].chunk(2, dim=-1)
            cos = torch.cat((cos, cos), dim=-1).unsqueeze(0).to(query.dtype)
            sin = torch.cat((sin, sin), dim=-1).unsqueeze(0).to(query.dtype)
            return (torch_npu.npu_rotary_mul(query.unsqueeze(0).contiguous(), cos, sin).squeeze(0),
                    torch_npu.npu_rotary_mul(key.unsqueeze(0).contiguous(), cos, sin).squeeze(0))
        operation = self.rotate_compiled if self.compiled else self.rotate
        return operation(positions, query, key)


@lru_cache(1)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    yarn: YarnScaling | None = None,
    compiled: bool = True,
    cann: bool = False,
):
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base, yarn, compiled, cann)
    return rotary_emb
