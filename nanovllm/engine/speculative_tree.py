from dataclasses import dataclass

import torch

from nanovllm.engine.structured import mask_logits


@dataclass(slots=True)
class TokenTree:
    token_ids: list[int]
    parents: list[int]
    depths: list[int]
    children: list[dict[int, int]]

    @classmethod
    def build(cls, root_token: int, paths: list[list[int]], max_nodes: int):
        tree = cls([root_token], [-1], [0], [{}])
        for path in paths:
            node = 0
            for token_id in path:
                child = tree.children[node].get(token_id)
                if child is None:
                    if len(tree.token_ids) == max_nodes:
                        break
                    child = len(tree.token_ids)
                    tree.children[node][token_id] = child
                    tree.token_ids.append(token_id)
                    tree.parents.append(node)
                    tree.depths.append(tree.depths[node] + 1)
                    tree.children.append({})
                node = child
        return tree

    def attention_mask(self, prefix_length: int) -> torch.Tensor:
        count = len(self.token_ids)
        mask = torch.ones((count, prefix_length + count), dtype=torch.bool)
        mask[:, prefix_length:] = False
        for row in range(count):
            node = row
            while node >= 0:
                mask[row, prefix_length + node] = True
                node = self.parents[node]
        return mask


@dataclass(slots=True)
class TreeSample:
    token_ids: list[int]
    cache_nodes: list[int]
    accepted_tokens: int


def sample_tree(
    tree: TokenTree,
    logits: torch.Tensor,
    temperature: float,
    *,
    eos: int | None = None,
    matcher=None,
    generator: torch.Generator | None = None,
) -> TreeSample:
    """沿树逐节点从目标分布采样，离开候选树时将首个树外 token 作为额外输出。"""
    grammar = matcher.fork() if matcher is not None else None
    node = 0
    output = []
    cache_nodes = []
    accepted = 0
    while True:
        cache_nodes.append(node)
        row = logits[node:node + 1]
        if grammar is not None:
            mask_logits(row, [grammar])
        if temperature == 0:
            token_id = row.argmax().item()
        else:
            probs = (row[0].float() / temperature).softmax(dim=-1)
            token_id = torch.multinomial(probs, 1, generator=generator).item()
        output.append(token_id)
        child = tree.children[node].get(token_id)
        if grammar is not None and not grammar.accept_token(token_id):
            raise RuntimeError("A tree output token does not conform to the request's grammar")
        if child is not None:
            accepted += 1
        if child is None or token_id == eos or (grammar is not None and grammar.is_terminated()):
            return TreeSample(output, cache_nodes, accepted)
        node = child
