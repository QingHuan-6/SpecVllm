from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class SpeculativeSample:
    token_ids: list[int]
    num_accepted: int


def verify_greedy(target_logits: torch.Tensor, draft_token_ids: torch.Tensor) -> SpeculativeSample:
    """接受目标模型也会选中的连续前缀，再提交目标模型选择的一个 token。"""
    if (target_logits.ndim != 2 or draft_token_ids.ndim != 1
            or target_logits.size(0) != draft_token_ids.numel() + 1):
        raise ValueError("Expected one target row per draft token plus a bonus row")
    target_tokens = target_logits.argmax(dim=-1).tolist()
    draft_tokens = draft_token_ids.tolist()
    for position, draft_token in enumerate(draft_tokens):
        if draft_token != target_tokens[position]:
            return SpeculativeSample(target_tokens[:position + 1], position)
    return SpeculativeSample(target_tokens, len(draft_tokens))


def verify_sample(
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor | None,
    draft_token_ids: torch.Tensor,
    generator: torch.Generator | None = None,
) -> SpeculativeSample:
    """按实际草稿分布校正，保持逐 token 使用目标分布采样的结果分布。"""
    draft_count = draft_token_ids.numel()
    if (target_probs.ndim != 2 or draft_token_ids.ndim != 1
            or target_probs.size(0) != draft_count + 1
            or (draft_probs is not None and draft_probs.shape != target_probs[:-1].shape)):
        raise ValueError("Expected k draft distributions and k + 1 target distributions")
    if draft_count == 0:
        token_id = torch.multinomial(target_probs[0], 1, generator=generator).item()
        return SpeculativeSample([token_id], 0)

    token_rows = draft_token_ids.unsqueeze(1)
    proposed_target = target_probs[:-1].gather(1, token_rows).squeeze(1)
    proposed_draft = torch.ones_like(proposed_target) if draft_probs is None else draft_probs.gather(1, token_rows).squeeze(1)
    uniforms = torch.rand(draft_count, device=target_probs.device, generator=generator)
    # 比较 u*q 和 p 等价于按 min(1, p/q) 接受。第一次拒绝后的草稿一律不提交。
    accepted = uniforms * proposed_draft < proposed_target
    prefix = accepted.to(torch.int64).cumprod(dim=0).sum().view(1)

    selected_target = target_probs.index_select(0, prefix).squeeze(0)
    reject_row = prefix.clamp(max=draft_count - 1)
    if draft_probs is None:
        # 确定性草稿只给候选 token 分配概率 1，拒绝后从目标分布移除该 token。
        rejected_token = draft_token_ids.index_select(0, reject_row)
        residual = selected_target.scatter(0, rejected_token, 0)
    else:
        selected_draft = draft_probs.index_select(0, reject_row).squeeze(0)
        residual = (selected_target - selected_draft).clamp_min(0)
    # 全部接受时使用最后一行目标分布。发生拒绝时使用正残差，multinomial 会归一化。
    weights = torch.where(prefix == draft_count, selected_target, residual)
    next_token = torch.multinomial(weights, 1, generator=generator)
    num_accepted, token_id, *proposed = torch.cat((prefix, next_token, draft_token_ids)).tolist()
    return SpeculativeSample(proposed[:num_accepted] + [token_id], num_accepted)
