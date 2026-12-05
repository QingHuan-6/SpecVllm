from collections import deque

from nanovllm.engine.sequence import Sequence


class SLOPolicy:
    def __init__(self, ttft_ms: float, tpot_ms: float, block_size: int, *, prefer_admission: bool = False):
        self.ttft = ttft_ms / 1000
        self.tpot = tpot_ms / 1000
        self.block_size = block_size
        self.prefill_seconds_per_token = None
        self.decode_seconds: dict[int, float] = {}
        self.last_decode_seconds = 0.0
        self.last_was_prefill = False
        self.prefer_admission = prefer_admission

    def waiting_deadline(self, seq: Sequence) -> float:
        if seq.first_output_time is not None:
            return seq.last_output_time + self.tpot
        return seq.arrival_time + self.ttft

    def short_prefill_priority(self, seq: Sequence, now: float):
        remaining = len(seq) - seq.num_cached_tokens
        deadline = self.waiting_deadline(seq)
        cost = remaining * (self.prefill_seconds_per_token or 0.0)
        return now + cost > deadline, remaining, deadline

    def choose(
        self, waiting: deque[Sequence], running: deque[Sequence], token_budget: int, now: float,
    ) -> tuple[bool, int]:
        if not waiting or not running:
            return bool(waiting), token_budget

        first_deadline = min(self.waiting_deadline(seq) for seq in waiting)
        output_deadline = min(seq.last_output_time for seq in running) + self.tpot
        decode_cost = self.decode_seconds.get(len(running), self.last_decode_seconds)
        prefill_budget = token_budget
        prefill_cost = 0.0
        timing_guard = max(0.005, decode_cost * 0.25) if self.prefer_admission else 0.0
        if self.prefill_seconds_per_token is not None:
            free_time = max(0.0, output_deadline - now - decode_cost - timing_guard)
            free_tokens = int(free_time / self.prefill_seconds_per_token)
            prefill_budget = min(token_budget, max(self.block_size, free_tokens))
            if prefill_budget >= self.block_size:
                prefill_budget = prefill_budget // self.block_size * self.block_size
            work = min(prefill_budget, sum(len(seq) - seq.num_cached_tokens for seq in waiting))
            prefill_cost = work * self.prefill_seconds_per_token

        prefill_slack = first_deadline - now - prefill_cost
        decode_slack = output_deadline - now - decode_cost
        if max(first_deadline, output_deadline) < now:
            # 两队都已超时时轮流服务，保证长期过载时两类请求仍能前进。
            return not self.last_was_prefill, prefill_budget
        if self.prefer_admission and self.prefill_seconds_per_token is not None and prefill_cost + timing_guard <= decode_slack:
            # 有足够时间先接入新请求。及时扩充 decode 批次，避免一直等到首 token 快超时。
            return True, prefill_budget
        return prefill_slack < decode_slack, prefill_budget

    def observe(self, is_prefill: bool, batch_size: int, scheduled_tokens: int, elapsed: float):
        self.last_was_prefill = is_prefill
        if is_prefill:
            current = max(elapsed, 1e-9) / scheduled_tokens
            old = self.prefill_seconds_per_token
            self.prefill_seconds_per_token = current if old is None else 0.8 * old + 0.2 * current
        else:
            old = self.decode_seconds.get(batch_size, elapsed)
            self.last_decode_seconds = 0.8 * old + 0.2 * elapsed
            self.decode_seconds[batch_size] = self.last_decode_seconds
