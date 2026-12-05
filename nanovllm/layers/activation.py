import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):

    def __init__(self, compiled=True, cann=False):
        super().__init__()
        self.compiled = compiled
        self.cann = cann

    def activate(self, x: torch.Tensor) -> torch.Tensor:
        # MLP 的一次投影同时得出 gate 和 up 两组值。SiLU 处理 gate 后，与 up 逐元素相乘。
        x, y = x.chunk(2, -1)
        return F.silu(x) * y

    activate_compiled = torch.compile(activate)

    def forward(self, x):
        if self.cann:
            import torch_npu

            return torch_npu.npu_swiglu(x, dim=-1)
        operation = self.activate_compiled if self.compiled else self.activate
        return operation(x)
