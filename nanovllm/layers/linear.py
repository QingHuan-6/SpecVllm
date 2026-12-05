import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.layers.quantized_linear import AWQConfig, AWQWeights, ascend_int8_linear, quantize_weights


def divide(numerator, denominator):
    assert numerator % denominator == 0
    return numerator // denominator


# 线性层做矩阵乘法，可选加偏置。张量并行通过切分权重，让多张 GPU 分担计算。
class LinearBase(nn.Module):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
        awq: AWQConfig | None = None,
        w8a8: bool = False,
    ):
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        self.awq = awq
        self.w8a8 = w8a8
        if w8a8:
            self.weight = nn.Parameter(torch.empty(output_size, input_size, dtype=torch.int8), requires_grad=False)
            self.weight.weight_loader = self.load_int8_weight
            self.weight_scale = nn.Parameter(torch.empty(output_size, 1, dtype=torch.float32), requires_grad=False)
        elif awq is None:
            self.weight = nn.Parameter(torch.empty(output_size, input_size))
            self.weight.weight_loader = self.weight_loader
        else:
            self.awq_weights = AWQWeights(self, awq, input_size, output_size)
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def project(self, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        if self.w8a8:
            if x.device.type == "npu":
                return ascend_int8_linear(x, self.weight, self.weight_scale, bias)
            from nanovllm.layers.int8_linear import dynamic_int8_linear

            return dynamic_int8_linear(x, self.weight, self.weight_scale, bias)
        if self.awq is None:
            return F.linear(x, self.weight, bias)
        return self.awq_weights.project(self, x, bias)

    def load_int8_weight(self, param, loaded_weight, *partition):
        weight, scale = quantize_weights(loaded_weight, param.device)
        self.weight_loader(param, weight, *partition)
        self.weight_loader(self.weight_scale, scale, *partition)


# 每张 GPU 都保留完整权重。
class ReplicatedLinear(LinearBase):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        super().__init__(input_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(x, self.bias)


# 沿输出特征切分权重，每张 GPU 用同一输入算出一部分输出。
class ColumnParallelLinear(LinearBase):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        awq: AWQConfig | None = None,
        w8a8: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(input_size, divide(output_size, tp_size), bias, 0, awq, w8a8)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(x, self.bias)


# 把 gate 和 up 等多个输出投影装进一块权重，一次矩阵乘法得到多份结果。
class MergedColumnParallelLinear(ColumnParallelLinear):

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
        awq: AWQConfig | None = None,
        w8a8: bool = False,
    ):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias, awq, w8a8)
        if awq is not None:
            self.awq_weights.set_partitions(output_sizes)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        param_data = param.data
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


# 把 Q、K、V 三个投影装进一块权重。查询头和 KV 头的数量可以不同。
class QKVParallelLinear(ColumnParallelLinear):

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
        awq: AWQConfig | None = None,
        w8a8: bool = False,
    ):
        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = divide(total_num_heads, tp_size)
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias, awq, w8a8)
        if awq is not None:
            self.awq_weights.set_partitions((total_num_heads * head_size, total_num_kv_heads * head_size,
                                            total_num_kv_heads * head_size))

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


# 沿输入特征切分。每张 GPU 用自己的一段输入计算部分和，再让各 GPU 的结果相加。
class RowParallelLinear(LinearBase):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        awq: AWQConfig | None = None,
        w8a8: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(divide(input_size, tp_size), output_size, bias, 1, awq, w8a8)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        if param_data.ndim == 1:
            param_data.copy_(loaded_weight)
            return
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 偏置只由 rank 0 加一次，随后所有 GPU 的结果求和。
        y = self.project(x, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)
        return y
