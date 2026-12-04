from dataclasses import dataclass

import torch

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.speculative import verify_greedy, verify_sample


@dataclass(slots=True)
class SpeculationStats:
    verified_requests: int = 0
    proposed_tokens: int = 0
    accepted_tokens: int = 0
    speculative_output_tokens: int = 0
    fallback_tokens: int = 0


@dataclass(slots=True)
class Draft:
    seq: Sequence
    state: Sequence
    previous_cached_tokens: int
    token_ids: list[int]
    probabilities: torch.Tensor | None

    def verification_sequence(self) -> Sequence:
        staged = Sequence(self.seq.token_ids + self.token_ids)
        staged.block_table = self.seq.block_table
        staged.num_cached_tokens = self.seq.num_cached_tokens
        staged.num_scheduled_tokens = 1 + len(self.token_ids)
        return staged


class SpeculativeDecoder:
    def __init__(self, draft_runner: ModelRunner, num_speculative_tokens: int):
        self.draft_runner = draft_runner
        self.num_speculative_tokens = num_speculative_tokens
        config = draft_runner.config
        self.blocks = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.states: dict[int, Sequence] = {}
        self.stats = SpeculationStats()

    def release(self, seq_id: int):
        state = self.states.pop(seq_id, None)
        if state is not None:
            self.blocks.deallocate(state)

    def release_inactive(self, scheduler: Scheduler):
        # 被抢占的请求会在下次进入 decode 时重新建立草稿 KV。
        active = {seq.seq_id for seq in scheduler.running}
        for seq_id in self.states.keys() - active:
            self.release(seq_id)

    def reserve_draft(self, seq: Sequence, num_draft: int) -> Sequence | None:
        state = self.states.get(seq.seq_id)
        if state is None:
            state = Sequence(seq.token_ids)
            cached_blocks = self.blocks.can_allocate(state)
            if cached_blocks < 0:
                return None
            self.blocks.allocate(state, cached_blocks)
            self.states[seq.seq_id] = state
        if not self.blocks.reserve(state, len(seq) + num_draft - 1):
            self.release(seq.seq_id)
            return None
        return state

    def propose(self, seq: Sequence, state: Sequence, num_draft: int) -> Draft:
        previous_cached = state.num_cached_tokens
        proposals = []
        probabilities = []
        budget = self.draft_runner.config.max_num_batched_tokens
        for _ in range(num_draft):
            # 冷启动时补算整个前缀，正常投机轮仅补算上轮未写入草稿 KV 的 token。
            while state.num_cached_tokens < len(state):
                state.num_scheduled_tokens = min(budget, len(state) - state.num_cached_tokens)
                logits = self.draft_runner.run_prefill_logits([state])[0]
                state.num_cached_tokens += state.num_scheduled_tokens
            if seq.temperature == 0:
                proposal = logits.argmax().item()
            else:
                probs = torch.softmax(logits.float() / seq.temperature, dim=-1)
                proposal = torch.multinomial(probs, 1).item()
                probabilities.append(probs)
            proposals.append(proposal)
            state.append_token(proposal)
        state.num_scheduled_tokens = 0
        return Draft(seq, state, previous_cached, proposals, torch.stack(probabilities) if probabilities else None)

    def commit_draft(self, draft: Draft):
        seq, state = draft.seq, draft.state
        if seq.is_finished:
            self.release(seq.seq_id)
            return
        # 草稿模型可能还未计算最后一个接受的候选，只保留实际写入且已提交的前缀。
        retained = min(state.num_cached_tokens, len(seq) - 1)
        state.token_ids = seq.token_ids.copy()
        state.num_tokens = len(seq)
        state.last_token = seq.last_token
        state.num_cached_tokens = draft.previous_cached_tokens
        self.blocks.commit_reserved(state, retained)

    def decode(self, seqs: list[Sequence], target: ModelRunner, scheduler: Scheduler) -> int:
        fallback = []
        reserved = []
        drafts = []
        try:
            for seq in seqs:
                num_draft = min(
                    self.num_speculative_tokens,
                    seq.max_tokens - seq.num_completion_tokens - 1,
                    self.draft_runner.config.max_model_len - len(seq),
                )
                if num_draft > 0 and scheduler.block_manager.reserve(seq, len(seq) + num_draft):
                    reserved.append(seq)
                    state = self.reserve_draft(seq, num_draft)
                    if state is not None:
                        drafts.append(self.propose(seq, state, num_draft))
                        continue
                    scheduler.block_manager.trim_reserved(seq, len(seq))
                    reserved.pop()
                self.release(seq.seq_id)
                fallback.append(seq)

            samples = []
            if drafts:
                staged = [draft.verification_sequence() for draft in drafts]
                logits = target.run_prefill_logits(staged, all_positions=True)
                for draft, rows in zip(drafts, logits.split([len(d.token_ids) + 1 for d in drafts])):
                    proposed_tokens = torch.tensor(draft.token_ids, device=rows.device)
                    if draft.probabilities is None:
                        samples.append(verify_greedy(rows, proposed_tokens))
                    else:
                        probs = torch.softmax(rows.float() / draft.seq.temperature, dim=-1)
                        samples.append(verify_sample(probs, draft.probabilities, proposed_tokens))
            fallback_tokens = target.run(fallback, False) if fallback else []
        except BaseException:
            for seq in reserved:
                scheduler.block_manager.trim_reserved(seq, len(seq))
                self.release(seq.seq_id)
            raise

        scheduler.postprocess(fallback, fallback_tokens, False)
        self.stats.fallback_tokens += len(fallback_tokens)
        num_output_tokens = len(fallback_tokens)
        for draft, sample in zip(drafts, samples):
            emitted = scheduler.commit_speculative(draft.seq, sample.token_ids)
            self.commit_draft(draft)
            self.stats.verified_requests += 1
            self.stats.proposed_tokens += len(draft.token_ids)
            self.stats.accepted_tokens += min(sample.num_accepted, emitted)
            self.stats.speculative_output_tokens += emitted
            num_output_tokens += emitted
        return num_output_tokens
