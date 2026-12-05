import torch
from torch import nn


class Sampler(nn.Module):

    def __init__(self, compiled=True):
        super().__init__()
        self.compiled = compiled

    def sample(self, logits: torch.Tensor, temperatures: torch.Tensor):
        # logits 是未归一化的词表分数。除以温度后做 softmax，得到每个 token 被选中的概率。
        logits = logits.float().div(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        # 每个候选的概率除以独立指数随机数，再取最大值。这是按概率抽一个 token 的方法。
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens

    sample_compiled = torch.compile(sample)

    def forward(self, logits, temperatures):
        operation = self.sample_compiled if self.compiled else self.sample
        return operation(logits, temperatures)
