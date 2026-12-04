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
