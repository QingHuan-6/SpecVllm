from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class AWQConfig:
    group_size: int
    cann: bool = False

    @classmethod
    def from_checkpoint(cls, config, *, cann=False):
        if not config:
            return None
        if (config.get("quant_method") != "awq" or config.get("bits") != 4
                or config.get("version", "gemm").lower() != "gemm" or not config.get("zero_point")
                or config.get("group_size") not in (32, 64, 128)
                or config.get("modules_to_not_convert")):
            raise ValueError("Expected a groupwise 4-bit AWQ GEMM checkpoint for all Qwen3 projections")
        return cls(config["group_size"], cann)


class AWQWeights:
    pack_factor = 8

    def __init__(self, linear, config: AWQConfig, inputs: int, outputs: int):
        if linear.tp_size != 1 or inputs % config.group_size or outputs % self.pack_factor:
            raise ValueError("AWQ requires one device and projection dimensions aligned to the group and pack sizes")
        if torch.get_default_dtype() != torch.float16:
            raise ValueError("AWQ requires FP16 activations")
        self.group_size = config.group_size
        self.cann = config.cann
        self.gemm = None
        if torch.get_default_device().type == "cuda":
            try:
                from vllm.model_executor.layers.quantization.awq_triton import awq_dequantize_triton, awq_gemm_triton
            except ImportError as exc:
                raise ImportError("Install the 'awq' extra to load AWQ checkpoints on CUDA") from exc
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
        if self.cann:
            import torch_npu

            output = torch_npu.npu_weight_quant_batchmatmul(
                rows.contiguous(), qweight, scales, qzeros, antiquant_group_size=self.group_size,
            )
        elif self.gemm is None:
            output = rows @ unpack_awq(qweight, qzeros, scales, self.group_size)
        elif rows.shape[0] >= 256:
            output = rows @ self.dequantize(qweight, scales, qzeros)
        else:
            output = self.gemm(rows, qweight, scales, qzeros, self.pack_factor)
        if bias is not None:
            output = output + bias
        return output.reshape(*x.shape[:-1], -1)

    def prepare_cann(self, linear):
        import torch_npu

        # AutoAWQ 使用无符号值。CANN 使用有符号 INT4，零点随权重一同平移。
        values = unpack_awq_values(linear.qweight) - 8
        offsets = (8 - unpack_awq_values(linear.qzeros)).to(linear.scales.dtype)
        linear.qweight.data = torch_npu.npu_convert_weight_to_int4pack(values)
        linear.qzeros.data = offsets


def unpack_awq_values(packed):
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=packed.device)
    return ((packed.unsqueeze(-1) >> shifts) & 15).flatten(-2)


def unpack_awq(weight, zeros, scales, group_size):
    """从 AutoAWQ GEMM 的位序恢复按输入组缩放的 16 位权重。"""
    groups, outputs = scales.shape
    packed_weight = unpack_awq_values(weight).view(groups, group_size, outputs)
    zero_points = unpack_awq_values(zeros).unsqueeze(1)
    return ((packed_weight - zero_points).to(scales.dtype) * scales.unsqueeze(1)).flatten(0, 1)


def quantize_weights(weight, device):
    # 从稠密检查点逐投影转换，用每个输出通道的 FP32 量化比例。
    values = weight.to(device=device, dtype=torch.float32)
    scales = (values.abs().amax(dim=1, keepdim=True) / 127).clamp_min_(1e-12)
    return (values / scales + 0.5).floor_().clamp_(-127, 127).to(torch.int8), scales


def ascend_int8_linear(x, weight, weight_scale, bias):
    import torch_npu

    rows = x.reshape(-1, x.shape[-1]).contiguous()
    activations, row_scale = torch_npu.npu_dynamic_quant(rows)
    result = torch_npu.npu_quant_matmul(
        activations, weight.transpose(0, 1), weight_scale.flatten(),
        pertoken_scale=row_scale.flatten(), output_dtype=x.dtype,
    )
    if bias is not None:
        result = result + bias
    return result.reshape(*x.shape[:-1], weight.shape[0])
