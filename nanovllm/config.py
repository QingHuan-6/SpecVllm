import os
from dataclasses import dataclass
from transformers import AutoConfig


# 引擎级配置。SamplingParams 则是每条生成请求自己的参数。
@dataclass(slots=True)
class Config:
    model: str
    # prefill 每一步的 token 预算，以及一次最多选入多少条请求。
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    # 上下文长度配置上限。下面会根据模型配置缩小这个值。
    max_model_len: int = 4096
    # KV 缓存池按 GPU 总显存预算估算，还要扣掉模型和运行时占用。
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    # KV 池按固定大小的块分配。实际块数由 ModelRunner 启动时算出。
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    draft_model: str | None = None
    num_speculative_tokens: int = 0
    adaptive_speculation: bool = False

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        if self.num_speculative_tokens < 0:
            raise ValueError("num_speculative_tokens must be nonnegative")
        if self.adaptive_speculation and not self.num_speculative_tokens:
            raise ValueError("Adaptive speculation requires a positive draft length limit")
        if self.num_speculative_tokens and (not self.draft_model or self.tensor_parallel_size != 1):
            raise ValueError("Speculative decoding requires a draft_model and tensor_parallel_size=1")
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
