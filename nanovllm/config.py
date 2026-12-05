import math
import os
from dataclasses import dataclass
import torch
from transformers import AutoConfig


# 引擎级配置。SamplingParams 则是每条生成请求自己的参数。
@dataclass(slots=True)
class Config:
    model: str
    backend: str = "cuda"
    ascend_attention: str = "reference"
    ascend_awq: str = "reference"
    ascend_fused_ops: bool = False
    # prefill 每一步的 token 预算，以及一次最多选入多少条请求。
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    # 上下文长度配置上限。下面会根据模型配置缩小这个值。
    max_model_len: int = 4096
    model_dtype: str = "auto"
    weight_quantization: str = "auto"
    awq_dense_model: str | None = None
    awq_dense_layers: tuple[int, ...] = ()
    fp32_logits: bool = False
    yarn_factor: float | None = None
    yarn_original_positions: int = 32768
    # KV 缓存池按 GPU 总显存预算估算，还要扣掉模型和运行时占用。
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    # KV 池按固定大小的块分配。实际块数由 ModelRunner 启动时算出。
    kvcache_block_size: int = 256
    kv_cache_dtype: str = "auto"
    kv_attention_splits: int = 4
    kv_sparse_mode: str = "none"
    kv_sparse_pages: int = 16
    max_kv_cache_blocks: int | None = None
    fuse_qk_rope: bool = False
    fuse_kv_write: bool = False
    fuse_mlp_activation: bool = False
    num_kvcache_blocks: int = -1
    draft_model: str | None = None
    draft_weight_quantization: str = "auto"
    num_speculative_tokens: int = 0
    speculation_method: str = "draft_model"
    adaptive_speculation: bool = False
    scheduling_policy: str = "prefill"
    ttft_slo_ms: float = 500.0
    tpot_slo_ms: float = 50.0

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        if self.backend not in ("cuda", "ascend"):
            raise ValueError("backend must be cuda or ascend")
        if self.ascend_attention not in ("reference", "cann") or (
            self.ascend_attention == "cann" and self.backend != "ascend"
        ):
            raise ValueError("CANN attention requires backend=ascend")
        if self.ascend_awq not in ("reference", "cann") or (self.ascend_awq == "cann" and self.backend != "ascend"):
            raise ValueError("CANN AWQ requires backend=ascend")
        if self.ascend_fused_ops and self.backend != "ascend":
            raise ValueError("CANN fusion requires backend=ascend")
        if self.backend == "ascend":
            self.enforce_eager = True
            if self.tensor_parallel_size != 1 or self.kv_cache_dtype != "auto" or self.kv_sparse_mode != "none":
                raise ValueError("The Ascend reference path requires one device and an uncompressed, dense KV cache")
            if self.fuse_qk_rope or self.fuse_kv_write or self.fuse_mlp_activation or self.fp32_logits:
                raise ValueError("The selected CUDA kernels are unavailable on the Ascend reference path")
        if self.kv_cache_dtype not in ("auto", "int8", "fp8", "int4"):
            raise ValueError("kv_cache_dtype must be auto, int8, fp8 or int4")
        if self.kv_attention_splits not in (1, 2, 4, 8, 16, 32):
            raise ValueError("kv_attention_splits must be a power of two from 1 to 32")
        if self.kv_sparse_mode not in ("none", "window", "quest") or self.kv_sparse_pages < 2:
            raise ValueError("KV sparsity requires none, window or quest and a page budget of at least two")
        if self.kv_sparse_mode != "none" and self.num_speculative_tokens:
            raise ValueError("KV sparsity currently supports autoregressive decoding")
        if self.kv_sparse_mode == "quest" and self.kv_cache_dtype != "auto":
            raise ValueError("Quest page summaries currently require an uncompressed KV cache")
        if self.kv_sparse_mode == "quest" and self.kvcache_block_size & (self.kvcache_block_size - 1):
            raise ValueError("Quest page size must be a power of two")
        if self.max_kv_cache_blocks is not None and self.max_kv_cache_blocks < 1:
            raise ValueError("max_kv_cache_blocks must be positive")
        if self.fuse_kv_write and (not self.fuse_qk_rope or self.kv_cache_dtype != "auto"):
            raise ValueError("Fused KV writes require QK/RoPE fusion and an uncompressed cache")
        assert 1 <= self.tensor_parallel_size <= 8
        if self.num_speculative_tokens < 0:
            raise ValueError("num_speculative_tokens must be nonnegative")
        if self.adaptive_speculation and not self.num_speculative_tokens:
            raise ValueError("Adaptive speculation requires a positive draft length limit")
        if self.speculation_method not in ("draft_model", "ngram", "ngram_tree"):
            raise ValueError("speculation_method must be draft_model, ngram or ngram_tree")
        if self.num_speculative_tokens and self.tensor_parallel_size != 1:
            raise ValueError("Speculative decoding requires tensor_parallel_size=1")
        if self.num_speculative_tokens and self.speculation_method == "draft_model" and not self.draft_model:
            raise ValueError("Neural speculation requires a draft_model")
        if self.draft_weight_quantization != "auto" and (
            self.draft_weight_quantization != "w8a8" or not self.num_speculative_tokens
            or self.speculation_method != "draft_model"
        ):
            raise ValueError("Draft W8A8 requires an active neural draft model")
        if self.scheduling_policy not in ("prefill", "decode", "slo", "slo_admit", "mixed", "mixed_short"):
            raise ValueError("scheduling_policy must be prefill, decode, slo, slo_admit, mixed or mixed_short")
        if self.scheduling_policy in ("mixed", "mixed_short") and (self.tensor_parallel_size != 1 or self.kv_sparse_mode != "none"):
            raise ValueError("Mixed batches require one GPU and dense attention")
        if not (self.ttft_slo_ms > 0 and self.tpot_slo_ms > 0):
            raise ValueError("TTFT and TPOT budgets must be positive")
        self.hf_config = AutoConfig.from_pretrained(self.model)
        quantization = getattr(self.hf_config, "quantization_config", None) or {}
        if self.ascend_awq == "cann":
            if quantization.get("quant_method") != "awq" or quantization.get("group_size") not in (64, 128):
                raise ValueError("CANN AWQ requires an AWQ checkpoint with group size 64 or 128")
        if self.awq_dense_model is not None or self.awq_dense_layers:
            if not self.awq_dense_model or not self.awq_dense_layers:
                raise ValueError("AWQ layer retention requires both a dense model and selected layers")
            if quantization.get("quant_method") != "awq":
                raise ValueError("Layer retention requires an AWQ target checkpoint")
            if any(not 0 <= layer < self.hf_config.num_hidden_layers for layer in self.awq_dense_layers):
                raise ValueError("A retained layer falls outside the model")
            dense = AutoConfig.from_pretrained(self.awq_dense_model)
            shape_fields = ("model_type", "num_hidden_layers", "hidden_size", "intermediate_size", "head_dim",
                            "num_attention_heads", "num_key_value_heads", "attention_bias", "vocab_size")
            if getattr(dense, "quantization_config", None) or any(
                getattr(dense, field, None) != getattr(self.hf_config, field, None) for field in shape_fields
            ):
                raise ValueError("The dense source must match the AWQ model architecture")
        if self.weight_quantization not in ("auto", "w8a8"):
            raise ValueError("weight_quantization must be auto or w8a8")
        if self.weight_quantization == "w8a8" and (
            self.tensor_parallel_size != 1 or getattr(self.hf_config, "quantization_config", None)
        ):
            raise ValueError("W8A8 requires a dense checkpoint on a single GPU")
        if self.model_dtype != "auto":
            if self.model_dtype not in ("bfloat16", "float16"):
                raise ValueError("model_dtype must be auto, bfloat16 or float16")
            self.hf_config.dtype = getattr(torch, self.model_dtype)
        if self.backend == "ascend" and self.weight_quantization == "w8a8" and self.hf_config.dtype != torch.bfloat16:
            raise ValueError("The Ascend dynamic W8A8 path uses BF16 activations and output")
        if self.yarn_factor is not None:
            if not math.isfinite(self.yarn_factor) or self.yarn_factor < 1 or self.yarn_original_positions < 1:
                raise ValueError("YaRN requires a finite factor >= 1 and a positive original context length")
            hf = self.hf_config
            scaling = {
                "rope_type": "yarn", "factor": self.yarn_factor,
                "original_max_position_embeddings": self.yarn_original_positions,
            }
            if hasattr(hf, "rope_parameters"):
                scaling["rope_theta"] = (hf.rope_parameters or {}).get("rope_theta", 1000000)
                hf.rope_parameters = scaling
            else:
                hf.rope_scaling = scaling
            hf.max_position_embeddings = min(self.max_model_len, int(self.yarn_original_positions * self.yarn_factor))
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
