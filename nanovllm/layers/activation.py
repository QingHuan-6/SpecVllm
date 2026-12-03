import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # MLP 的一次投影同时得出 gate 和 up 两组值。SiLU 处理 gate 后，与 up 逐元素相乘。
        x, y = x.chunk(2, -1)
        return F.silu(x) * y
