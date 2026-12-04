def lookup_ngram(token_ids: list[int], max_tokens: int, min_n: int = 2, max_n: int = 5) -> list[int]:
    """匹配最近的较长历史后缀，取匹配后方已出现的 token 作为候选。"""
    available = len(token_ids)
    for width in range(min(max_n, available - 1), min_n - 1, -1):
        suffix = token_ids[-width:]
        for start in range(available - width - 1, -1, -1):
            end = start + width
            if token_ids[start:end] == suffix:
                return token_ids[end:end + max_tokens]
    return []
