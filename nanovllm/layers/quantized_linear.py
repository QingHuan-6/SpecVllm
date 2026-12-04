from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class AWQConfig:
    group_size: int

    @classmethod
    def from_checkpoint(cls, config):
        if not config:
            return None
        if (config.get("quant_method") != "awq" or config.get("bits") != 4
                or config.get("version", "gemm").lower() != "gemm" or not config.get("zero_point")
                or config.get("group_size") not in (32, 64, 128)
                or config.get("modules_to_not_convert")):
            raise ValueError("Expected a groupwise 4-bit AWQ GEMM checkpoint for all Qwen3 projections")
        return cls(config["group_size"])


class AWQWeights:
    pack_factor = 8

    def __init__(self, linear, config: AWQConfig, inputs: int, outputs: int):
        if linear.tp_size != 1 or inputs % config.group_size or outputs % self.pack_factor:
            raise ValueError("AWQ requires one GPU and projection dimensions aligned to the group and pack sizes")
        if torch.get_default_dtype() != torch.float16:
            raise ValueError("AWQ requires FP16 activations")
        try:
            from vllm.model_executor.layers.quantization.awq_triton import awq_dequantize_triton, awq_gemm_triton
        except ImportError as exc:
            raise ImportError("Install the 'awq' extra to load AWQ checkpoints") from exc
        self.dequantize = awq_dequantize_triton
        self.gemm = awq_gemm_triton
        self.partitions = ()
        packed_outputs = outputs // self.pack_factor
        groups = inputs // config.group_size
        for name, rows, cols, dtype in (
            ("qweight", inputs, packed_outputs, torch.int32),
            ("qzeros", groups, packed_outputs, torch.int32),
            ("scales", groups, outputs, torch.float16),
        ):
            weight = nn.Parameter(torch.empty(rows, cols, dtype=dtype), requires_grad=False)
            weight.weight_loader = self.load_weight
            linear.register_parameter(name, weight)

    def set_partitions(self, sizes):
        if any(size % self.pack_factor for size in sizes):
            raise ValueError("Each packed AWQ projection must begin at an INT32 boundary")
        self.partitions = tuple(sizes)

    def load_weight(self, target, loaded, shard_id=None):
        destination = target.data
        if shard_id is not None:
            index = "qkv".index(shard_id) if isinstance(shard_id, str) else shard_id
            pack = self.pack_factor if target.dtype == torch.int32 else 1
            offset = sum(self.partitions[:index]) // pack
            destination = destination.narrow(1, offset, self.partitions[index] // pack)
        if destination.shape != loaded.shape:
            raise ValueError(f"AWQ tensor shape {tuple(loaded.shape)} does not match {tuple(destination.shape)}")
        destination.copy_(loaded)

    def project(self, linear, x, bias):
        qweight, scales, qzeros = linear.qweight, linear.scales, linear.qzeros
        rows = x.reshape(-1, x.shape[-1])
        # 与 vLLM AWQ 相同，小批解码融合解包和 GEMM，大批 prefill 复用 FP16 GEMM。
        if rows.shape[0] >= 256:
            output = rows @ self.dequantize(qweight, scales, qzeros)
        else:
            output = self.gemm(rows, qweight, scales, qzeros, self.pack_factor)
        if bias is not None:
            output = output + bias
        return output.reshape(*x.shape[:-1], -1)
