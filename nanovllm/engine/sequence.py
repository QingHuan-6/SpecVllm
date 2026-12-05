from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


# WAITING 等待或继续 prefill，RUNNING 可以继续 decode，FINISHED 已生成结束。
class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


# 一条请求的状态，保存原输入、已生成的 token 和 KV 缓存位置。
class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.arrival_time = 0.0
        self.first_output_time = None
        self.last_output_time = 0.0
        self.grammar = None
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        # num_tokens 包括原输入和已生成部分。num_prompt_tokens 固定为原输入长度。
        self.num_prompt_tokens = len(token_ids)
        # cached 是已经写入各层 K/V 的 token 数，scheduled 是本轮准备计算的 token 数。
        # 新采样的 token 先加入序列，下一轮送入模型才会写入它的 K/V。
        self.num_cached_tokens = 0
        self.recompute_until = 0
        self.num_scheduled_tokens = 0
        self.is_prefill = True
        # block_table 按顺序存每个逻辑块对应的物理块号，例如 [6, 2] 表示先查 6 号块，再查 2 号块。
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    # 按块容量向上取整。即使最后一块只用了一格，也需要占一个块。
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    # 多进程传递请求时，prefill 需要 token 列表。decode 只传最后一个 token，历史 K/V 已在显存。
    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
