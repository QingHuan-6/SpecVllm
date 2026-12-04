from dataclasses import dataclass


# 控制一条请求如何生成。温度越低，采样越偏向分数较高的 token。
@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0
    # max_tokens 只数新生成的 token。ignore_eos=True 时不因结束 token 提前停下。
    max_tokens: int = 64
    ignore_eos: bool = False
    json_schema: str | dict | None = None

    def __post_init__(self):
        assert self.temperature == 0 or self.temperature > 1e-10, "temperature must be zero or greater than 1e-10"
