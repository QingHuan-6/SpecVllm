import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context


# 输入 embedding 用 token ID 查词表，得到对应的向量。多卡时每张卡只持有一段词表。
class VocabParallelEmbedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        if self.tp_size > 1:
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            x = mask * (x - self.vocab_start_idx)
        # 多卡时，把不属于本卡词表的查询结果清零，再让各卡相加得到完整结果。
        y = F.embedding(x, self.weight)
        if self.tp_size > 1:
            y = mask.unsqueeze(1) * y
            dist.all_reduce(y)
        return y


# 输出头把每个需要预测的位置映射成词表分数（logits），采样器随后从中选 token。
class ParallelLMHead(VocabParallelEmbedding):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
        fp32_logits: bool = False,
    ):
        assert not bias
        super().__init__(num_embeddings, embedding_dim)
        self.fp32_logits = fp32_logits

    def forward(self, x: torch.Tensor, *, all_positions: bool = False):
        context = get_context()
        if context.is_prefill and not all_positions:
            # prefill 批次含多个位置，原版只取每条请求当前片段最后一行，用它预测下一个 token。
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        if self.fp32_logits and x.dtype in (torch.float16, torch.bfloat16):
            logits = torch.mm(x, self.weight.T, out_dtype=torch.float32)
        else:
            logits = F.linear(x, self.weight)
        if self.tp_size > 1:
            # 词表分数按 GPU 切分，集中到 rank 0 后按词表顺序拼回完整分数。
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            dist.gather(logits, all_logits, 0)
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
        return logits
