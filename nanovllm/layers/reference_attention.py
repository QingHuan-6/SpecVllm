import torch
from torch import nn

from nanovllm.utils.context import get_context


class ReferenceAttention(nn.Module):
    """使用通用 PyTorch 算子开发和检查后端，共用生产路径的分页缓存布局。"""

    def __init__(self, num_heads, head_dim, scale, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads
        self.scale = scale
        self.k_cache = self.v_cache = torch.tensor([])

    def write_cache(self, key, value, slots):
        active = slots >= 0
        physical = slots[active].to(torch.int64)
        self.k_cache.flatten(0, 1).index_copy_(0, physical, key[active])
        self.v_cache.flatten(0, 1).index_copy_(0, physical, value[active])

    def read_blocks(self, pages, length):
        count = (length + self.k_cache.shape[1] - 1) // self.k_cache.shape[1]
        ids = pages[:count].to(torch.int64)
        return (self.k_cache.index_select(0, ids).flatten(0, 1)[:length],
                self.v_cache.index_select(0, ids).flatten(0, 1)[:length])

    def attend(self, q, k, v, tree_mask=None):
        # 每个 KV 头服务一组查询头，按 KV 头做批量矩阵乘，避免复制整个历史缓存。
        groups = self.num_heads // self.num_kv_heads
        keys = k.transpose(0, 1).float()
        values = v.transpose(0, 1).float()
        output = []
        for start in range(0, len(q), 128):
            end = min(start + 128, len(q))
            queries = q[start:end].reshape(-1, self.num_kv_heads, groups, self.head_dim)
            queries = queries.permute(1, 2, 0, 3).flatten(1, 2).float()
            scores = torch.bmm(queries, keys.transpose(1, 2)).mul_(self.scale)
            scores = scores.view(self.num_kv_heads, groups, end - start, len(k))
            if tree_mask is None:
                positions = torch.arange(start, end, device=q.device) + len(k) - len(q)
                allowed = positions[:, None] >= torch.arange(len(k), device=q.device)[None, :]
            else:
                allowed = tree_mask[start:end]
            scores.masked_fill_(~allowed, float("-inf"))
            probabilities = scores.softmax(-1).flatten(1, 2)
            current = torch.bmm(probabilities, values)
            current = current.view(self.num_kv_heads, groups, end - start, self.head_dim)
            output.append(current.permute(2, 0, 1, 3).reshape(end - start, self.num_heads, self.head_dim))
        return torch.cat(output, dim=0).to(q.dtype)

    def forward(self, q, k, v, *, cache_written=False):
        context = get_context()
        tables = context.block_tables
        if context.tree is not None:
            tree = context.tree
            previous_k, previous_v = self.read_blocks(tree.prefix_blocks, tree.prefix_length)
            tree.updates.append((k, v, self.write_cache))
            return self.attend(q, torch.cat((previous_k, k)), torch.cat((previous_v, v)), tree.mask)
        if self.k_cache.numel() and not cache_written:
            self.write_cache(k, v, context.slot_mapping)

        if not context.is_prefill:
            return self.decode(q, tables, context.context_lens, context.decode_query_len)
        output = []
        offsets = context.cu_seqlens_q.tolist()
        key_offsets = context.cu_seqlens_k.tolist()
        for row, (start, end) in enumerate(zip(offsets, offsets[1:])):
            if tables is None:
                key, value = k[start:end], v[start:end]
            else:
                key, value = self.read_blocks(tables[row], key_offsets[row + 1] - key_offsets[row])
            output.append(self.attend(q[start:end], key, value))
        return torch.cat(output, dim=0)

    def decode(self, q, tables, lengths, query_len):
        output = []
        for row, length in enumerate(lengths.tolist()):
            key, value = self.read_blocks(tables[row], length)
            output.append(self.attend(q[row * query_len:(row + 1) * query_len], key, value))
        return torch.cat(output, dim=0)


class CannPagedAttention(ReferenceAttention):
    def decode(self, q, tables, lengths, query_len):
        if query_len != 1:
            return super().decode(q, tables, lengths, query_len)
        import torch_npu

        # BSH + [物理页, 页内 token, KV 头数 * 头宽] 可直接使用已分配页，无需搬运历史缓存。
        query = q.flatten(1).unsqueeze(1).contiguous()
        output = torch_npu.npu_incre_flash_attention(
            query, self.k_cache.flatten(2), self.v_cache.flatten(2),
            num_heads=self.num_heads, num_key_value_heads=self.num_kv_heads,
            block_size=self.k_cache.shape[1], block_table=tables.clamp_min(0),
            actual_seq_lengths=lengths.tolist(), scale_value=self.scale, input_layout="BSH", inner_precise=0,
        )
        return output.reshape_as(q)
