from collections import deque
from time import perf_counter

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.slo_policy import SLOPolicy


# 决定这一步哪些请求可以一起计算，并配合 BlockManager 分配缓存空间。
class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.policy = config.scheduling_policy
        self.slo = None
        if self.policy in ("slo", "slo_admit", "mixed", "mixed_short"):
            self.slo = SLOPolicy(config.ttft_slo_ms, config.tpot_slo_ms, self.block_size,
                                 prefer_admission=self.policy == "slo_admit")
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.preemptions = 0
        self.recomputed_tokens = 0
        self.mixed_prefill_turns = 0

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        seq.arrival_time = perf_counter()
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        prefer_prefill = self.policy == "prefill"
        budget = self.max_num_batched_tokens
        if self.slo is not None:
            now = perf_counter()
            prefer_prefill, budget = self.slo.choose(self.waiting, self.running, budget, now)
            if self.policy == "mixed_short" and self.mixed_prefill_turns % 8 != 7:
                self.waiting = deque(sorted(self.waiting, key=lambda seq: self.slo.short_prefill_priority(seq, now)))
            else:
                self.waiting = deque(sorted(self.waiting, key=self.slo.waiting_deadline))
            self.running = deque(sorted(self.running, key=lambda seq: seq.last_output_time))
        if self.policy in ("mixed", "mixed_short") and self.running and self.waiting:
            decoding = self.schedule_decode()
            slots = self.max_num_seqs - len(decoding)
            available = min(self.max_num_batched_tokens - len(decoding), budget, 2 * self.block_size)
            filling = self.schedule_prefill(available, max_sequences=slots) if slots > 0 and available > 0 else []
            if filling:
                # 两阶段在同一次 varlen 前向处理。decode 每条仍只输入一个当前位置的 token。
                if self.policy == "mixed_short":
                    self.mixed_prefill_turns += 1
                return decoding + filling, True
            if decoding:
                return decoding, False
        for is_prefill in (prefer_prefill, not prefer_prefill):
            scheduled = self.schedule_prefill(budget) if is_prefill else self.schedule_decode()
            if scheduled:
                if is_prefill and self.policy == "mixed_short":
                    self.mixed_prefill_turns += 1
                return scheduled, is_prefill
        raise RuntimeError("No request can advance with the available KV blocks")

    def schedule_prefill(self, token_budget: int, max_sequences: int | None = None) -> list[Sequence]:
        scheduled_seqs = []
        num_batched_tokens = 0
        limit = self.max_num_seqs if max_sequences is None else max_sequences
        reserved_blocks = 0
        if self.slo is not None:
            # 给临近块边界的运行请求留下一页，避免新 prefill 耗尽后一轮解码所需的 KV。
            for seq in self.running:
                until_append = (1 - len(seq)) % self.block_size
                if until_append <= 8 and until_append < seq.max_tokens - seq.num_completion_tokens:
                    reserved_blocks += 1

        # 优先做 prefill。先计算已有输入的 K/V，处理到序列末尾时才能提交它的下一个 token。
        while self.waiting and len(scheduled_seqs) < limit:
            seq = self.waiting[0]
            remaining = token_budget - num_batched_tokens
            if remaining == 0:
                break
            # 没有块表是首次分配或抢占后的重建。有块表则从上次处理完的 token 位置接着算。
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq, reserved_blocks)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            # 只有本批第一条请求允许用一部分预算分块处理，长输入可以跨多个 step。
            if remaining < num_tokens and scheduled_seqs:
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        return scheduled_seqs

    def schedule_decode(self) -> list[Sequence]:
        scheduled_seqs = []
        # decode 每条请求只送入一个 token，借助历史 K/V 预测下一个。
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            # 跨块时如果没有空闲块，从运行队列尾部抢占请求，回收它持有的缓存块。
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.choose_preemption())
                else:
                    self.preempt(seq)
                    break
            # 这是 while 的 else。只有循环在容量足够时结束，才会把当前请求加入批次。
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        # 把这一步选中的请求按原顺序放回队首。结束的请求由 postprocess 移除。
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs

    def choose_preemption(self) -> Sequence:
        if self.slo is None:
            return self.running.pop()
        # 优先回收能腾出物理页、重算代价低且输出截止时间较宽松的请求。
        victim = max(self.running, key=lambda seq: (
            self.block_manager.releasable_blocks(seq) / max(1, seq.num_cached_tokens), seq.last_output_time,
        ))
        self.running.remove(victim)
        return victim

    # 抢占保留 token 列表并把请求放回等待队列，后面恢复时可复用仍命中的前缀块。
    def preempt(self, seq: Sequence):
        self.preemptions += 1
        seq.recompute_until = max(seq.recompute_until, seq.num_cached_tokens)
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            # 先登记本轮刚写满的缓存块，再推进序列的缓存长度。
            self.block_manager.hash_blocks(seq)
            if is_prefill:
                end = seq.num_cached_tokens + seq.num_scheduled_tokens
                self.recomputed_tokens += max(0, min(end, seq.recompute_until) - seq.num_cached_tokens)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            # 如果只处理了 prefill 的中间一段，模型虽然给了采样结果，但这里先跳过。
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            finished = self.append_output_token(seq, token_id)
            self.mark_output_time(seq)
            if finished:
                self.finish(seq)

    @staticmethod
    def mark_output_time(seq: Sequence):
        seq.last_output_time = perf_counter()
        if seq.first_output_time is None:
            seq.first_output_time = seq.last_output_time

    def append_output_token(self, seq: Sequence, token_id: int) -> bool:
        if seq.grammar is not None and not seq.grammar.accept_token(token_id):
            raise RuntimeError("A committed token does not conform to the request's grammar")
        seq.append_token(token_id)
        return (
            (seq.grammar is not None and seq.grammar.is_terminated())
            or (not seq.ignore_eos and token_id == self.eos)
            or seq.num_completion_tokens == seq.max_tokens
        )

    def finish(self, seq: Sequence):
        seq.status = SequenceStatus.FINISHED
        self.block_manager.deallocate(seq)
        self.running.remove(seq)

    def commit_speculative(self, seq: Sequence, token_ids: list[int]) -> int:
        for emitted, token_id in enumerate(token_ids, 1):
            if self.append_output_token(seq, token_id):
                self.block_manager.commit_reserved(seq, len(seq) - 1)
                self.mark_output_time(seq)
                self.finish(seq)
                return emitted
        # 最后一个输出是下轮的输入。它后面的暂存 KV 可以回收。
        self.block_manager.commit_reserved(seq, len(seq) - 1)
        self.mark_output_time(seq)
        return len(token_ids)
