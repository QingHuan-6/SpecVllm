import torch


def apply_bitmask(xgrammar, logits, bitmask, indices):
    # XGrammar 没有昇腾 kernel。参考后端在 CPU 上应用同一份约束位图。
    if logits.device.type == "npu":
        cpu_logits = logits.cpu()
        xgrammar.apply_token_bitmask_inplace(cpu_logits, bitmask, indices=indices)
        logits.copy_(cpu_logits)
    else:
        xgrammar.apply_token_bitmask_inplace(logits, bitmask.to(logits.device), indices=indices)


class GrammarBackend:
    def __init__(self, tokenizer, vocab_size: int, eos: int):
        try:
            import xgrammar
        except ImportError as error:
            raise RuntimeError("JSON Schema decoding requires the structured extra: pip install '.[structured]'") from error
        self.xgrammar = xgrammar
        info = xgrammar.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size, stop_token_ids=eos)
        self.compiler = xgrammar.GrammarCompiler(info)

    def matcher(self, schema):
        grammar = self.compiler.compile_json_schema(schema)
        return self.xgrammar.GrammarMatcher(grammar)


@torch.inference_mode()
def mask_logits(logits: torch.Tensor, matchers: list):
    if not any(matcher is not None for matcher in matchers):
        return
    import xgrammar

    bitmask = xgrammar.allocate_token_bitmask(len(matchers), logits.size(-1))
    indices = [
        row for row, matcher in enumerate(matchers)
        if matcher is not None and matcher.fill_next_token_bitmask(bitmask, row)
    ]
    if indices:
        apply_bitmask(xgrammar, logits, bitmask, indices)


@torch.inference_mode()
def mask_verification_logits(logits: torch.Tensor, matcher, proposed_tokens: list[int]):
    if matcher is None:
        return
    import xgrammar

    state = matcher.fork()
    bitmask = xgrammar.allocate_token_bitmask(logits.size(0), logits.size(-1))
    indices = []
    for row in range(logits.size(0)):
        if state.is_terminated():
            break
        if state.fill_next_token_bitmask(bitmask, row):
            indices.append(row)
        if row < len(proposed_tokens) and not state.accept_token(proposed_tokens[row]):
            raise RuntimeError("A proposed token does not conform to the request's grammar")
    if indices:
        apply_bitmask(xgrammar, logits, bitmask, indices)


def conforming_prefix(matcher, proposed_tokens: list[int]) -> list[int]:
    if matcher is None:
        return proposed_tokens
    provisional = matcher.fork()
    for offset, token in enumerate(proposed_tokens):
        if provisional.is_terminated() or not provisional.accept_token(token):
            return proposed_tokens[:offset]
    return proposed_tokens
