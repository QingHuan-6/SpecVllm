from collections import defaultdict


class NGramIndex:
    """当前请求的已提交历史。每个 n-gram 记录可读取后续 token 的结束位置。"""

    def __init__(self, min_n: int = 2, max_n: int = 5):
        self.min_n, self.max_n = min_n, max_n
        self.positions: dict[tuple[int, ...], list[int]] = defaultdict(list)
        self.indexed_tokens = 0

    def lookup(self, ids: list[int], max_tokens: int, max_paths: int) -> list[list[int]]:
        available = len(ids)
        for end in range(max(self.indexed_tokens, self.min_n), available):
            for width in range(self.min_n, min(self.max_n, end) + 1):
                self.positions[tuple(ids[end - width:end])].append(end)
        self.indexed_tokens = available
        paths = []
        for width in range(min(self.max_n, available - 1), self.min_n - 1, -1):
            suffix = tuple(ids[-width:])
            for end in reversed(self.positions.get(suffix, ())):
                path = ids[end:end + max_tokens]
                if path not in paths:
                    paths.append(path)
                    if len(paths) == max_paths:
                        return paths
        return paths


def lookup_ngram(token_ids: list[int], max_tokens: int, min_n: int = 2, max_n: int = 5) -> list[int]:
    """匹配最近的较长历史后缀，取匹配后方已出现的 token 作为候选。"""
    paths = lookup_ngram_paths(token_ids, max_tokens, max_paths=1, min_n=min_n, max_n=max_n)
    return paths[0] if paths else []


def lookup_ngram_paths(token_ids: list[int], max_tokens: int, max_paths: int, min_n: int = 2, max_n: int = 5):
    available = len(token_ids)
    paths = []
    for width in range(min(max_n, available - 1), min_n - 1, -1):
        suffix = token_ids[-width:]
        for start in range(available - width - 1, -1, -1):
            end = start + width
            if token_ids[start:end] == suffix:
                path = token_ids[end:end + max_tokens]
                if path not in paths:
                    paths.append(path)
                    if len(paths) == max_paths:
                        return paths
    return paths
