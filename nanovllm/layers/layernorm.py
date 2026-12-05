import torch
from torch import nn


# 按最后一维的均方根缩放向量，再乘学习得到的权重，使数值尺度更稳定。
class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        compiled: bool = True,
        cann: bool = False,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.compiled = compiled
        self.cann = cann
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def rms_reference(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        # 用 float32 算平方的均值和倒数平方根，降低低精度计算误差。
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return (x * torch.rsqrt(var + self.eps)).to(orig_dtype) * self.weight

    def add_rms_reference(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = x.dtype
        # 有残差时，先把上一条残差分支加回来，再归一化。未归一化的和保留给后面的残差连接。
        x = x.float() + residual.float()
        residual = x.to(orig_dtype)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        normalized = (x * torch.rsqrt(var + self.eps)).to(orig_dtype) * self.weight
        return normalized, residual

    rms_forward = torch.compile(rms_reference)
    add_rms_forward = torch.compile(add_rms_reference)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.cann:
            import torch_npu

            if residual is None:
                return torch_npu.npu_rms_norm(x, self.weight, epsilon=self.eps)[0]
            normalized, _, added = torch_npu.npu_add_rms_norm(x, residual, self.weight, epsilon=self.eps)
            return normalized, added
        if residual is None:
            operation = self.rms_forward if self.compiled else self.rms_reference
            return operation(x)
        else:
            operation = self.add_rms_forward if self.compiled else self.add_rms_reference
            return operation(x, residual)
