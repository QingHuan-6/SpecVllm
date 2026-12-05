from dataclasses import dataclass, field
from time import perf_counter

import torch

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.draft_policy import AdaptiveDraftPolicy
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.ngram import NGramIndex
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.speculative import SpeculativeSample, verify_greedy, verify_sample
from nanovllm.engine.speculative_tree import TokenTree, sample_tree
from nanovllm.engine.structured import conforming_prefix, mask_logits, mask_verification_logits


@dataclass(slots=True)
class SpeculationStats:
    verified_requests: int = 0
    proposed_tokens: int = 0
    accepted_tokens: int = 0
    speculative_output_tokens: int = 0
    fallback_tokens: int = 0
    draft_seconds: float = 0.0
    verification_seconds: float = 0.0
    commit_seconds: float = 0.0
    disabled_rounds: int = 0


@dataclass(slots=True)
class Draft:
    seq: Sequence
    state: Sequence | None
    previous_cached_tokens: int
    limit: int
    token_ids: list[int] = field(default_factory=list)
    probabilities: list[torch.Tensor] = field(default_factory=list)
    grammar: object | None = None
    tree: TokenTree | None = None

    @property
    def proposal_count(self):
        return len(self.token_ids) if self.tree is None else len(self.tree.token_ids) - 1

    def verification_sequence(self) -> Sequence:
        staged = Sequence(self.seq.token_ids + self.token_ids)
        staged.block_table = self.seq.block_table
        staged.num_cached_tokens = self.seq.num_cached_tokens
        staged.num_scheduled_tokens = 1 + len(self.token_ids)
        return staged


class SpeculativeDecoder:
    def __init__(
        self, draft_runner: ModelRunner | None, num_speculative_tokens: int,
        *, adaptive: bool = False, tree_verification: bool = False,
    ):
        self.draft_runner = draft_runner
        self.num_speculative_tokens = num_speculative_tokens
        self.tree_verification = tree_verification
        self.blocks = None
        if draft_runner is not None:
            config = draft_runner.config
            self.blocks = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.states: dict[int, Sequence] = {}
        self.ngram_indexes: dict[int, NGramIndex] = {}
        self.stats = SpeculationStats()
        self.policy = AdaptiveDraftPolicy(num_speculative_tokens) if adaptive else None

    def release(self, seq_id: int):
        state = self.states.pop(seq_id, None)
        if state is not None:
            self.blocks.deallocate(state)

    def release_inactive(self, scheduler: Scheduler):
        # 被抢占的请求会在下次进入 decode 时重新建立草稿 KV。
        active = {seq.seq_id for seq in scheduler.running}
        for seq_id in self.states.keys() - active:
            self.release(seq_id)
        for seq_id in self.ngram_indexes.keys() - active:
            del self.ngram_indexes[seq_id]

    def ngram_paths(self, seq, num_draft, max_paths):
        index = self.ngram_indexes.get(seq.seq_id)
        if index is None:
            index = self.ngram_indexes[seq.seq_id] = NGramIndex()
        return index.lookup(seq.token_ids, num_draft, max_paths)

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

    def draft_logits(self, states: list[Sequence]) -> torch.Tensor:
        # 每个位置上，将只差一个 token 的请求合成 decode 批次，复用草稿 CUDA Graph。
        logits = {}
        decode = [state for state in states if len(state) - state.num_cached_tokens == 1]
        prefill = [state for state in states if len(state) - state.num_cached_tokens > 1]
        if decode:
            rows = self.draft_runner.run_decode_logits(decode)
            for state, row in zip(decode, rows):
                state.num_cached_tokens += 1
                logits[state.seq_id] = row

        while prefill:
            remaining = self.draft_runner.config.max_num_batched_tokens
            scheduled = []
            for state in prefill:
                if remaining == 0:
                    break
                state.num_scheduled_tokens = min(remaining, len(state) - state.num_cached_tokens)
                remaining -= state.num_scheduled_tokens
                scheduled.append(state)
            rows = self.draft_runner.run_prefill_logits(scheduled)
            for state, row in zip(scheduled, rows):
                state.num_cached_tokens += state.num_scheduled_tokens
                state.num_scheduled_tokens = 0
                if state.num_cached_tokens == len(state):
                    logits[state.seq_id] = row
            prefill = [state for state in prefill if state.seq_id not in logits]
        return torch.stack([logits[state.seq_id] for state in states])

    def propose(self, drafts: list[Draft]):
        if self.draft_runner is None:
            return
        pending = drafts
        while pending:
            logits = self.draft_logits([draft.state for draft in pending])
            mask_logits(logits, [draft.grammar for draft in pending])
            greedy = [draft.seq.temperature == 0 for draft in pending]
            if all(greedy):
                tokens = logits.argmax(dim=-1).tolist()
            else:
                temperatures = torch.tensor(
                    [draft.seq.temperature for draft in pending], device=logits.device,
                )
                mask = temperatures == 0
                probs = torch.softmax(logits.float() / temperatures.masked_fill(mask, 1).unsqueeze(1), dim=-1)
                sampled = torch.multinomial(probs, 1).squeeze(1)
                tokens = torch.where(mask, logits.argmax(dim=-1), sampled).tolist()
                for draft, row, is_greedy in zip(pending, probs, greedy):
                    if not is_greedy:
                        draft.probabilities.append(row)
            for draft, token in zip(pending, tokens):
                if draft.grammar is not None and not draft.grammar.accept_token(token):
                    raise RuntimeError("The draft token does not conform to the request's grammar")
                draft.token_ids.append(token)
                draft.state.append_token(token)
            pending = [
                draft for draft in pending
                if len(draft.token_ids) < draft.limit and (draft.grammar is None or not draft.grammar.is_terminated())
            ]

    def commit_draft(self, draft: Draft):
        seq, state = draft.seq, draft.state
        if state is None:
            return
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
        draft_started = perf_counter()
        context_limit = self.draft_runner.config.max_model_len if self.draft_runner is not None else target.config.max_model_len
        max_lengths = [
            max(0, min(self.num_speculative_tokens, seq.max_tokens - seq.num_completion_tokens - 1,
                       context_limit - len(seq)))
            for seq in seqs
        ]
        profile = None
        draft_length = self.num_speculative_tokens
        if self.policy is not None:
            profile = self.policy.profile(len(seqs), max(map(len, seqs)))
            draft_length = self.policy.choose(profile, max(max_lengths))
        try:
            for seq, max_length in zip(seqs, max_lengths):
                num_draft = min(draft_length, max_length)
                ngram_tokens = []
                tree = None
                if self.tree_verification and num_draft:
                    paths = self.ngram_paths(seq, num_draft, max_paths=4)
                    paths = [conforming_prefix(seq.grammar, path) for path in paths]
                    tree = TokenTree.build(seq.last_token, paths, max_nodes=33)
                    num_draft = max(tree.depths)
                elif self.draft_runner is None and num_draft:
                    paths = self.ngram_paths(seq, num_draft, max_paths=1)
                    ngram_tokens = conforming_prefix(seq.grammar, paths[0] if paths else [])
                    num_draft = len(ngram_tokens)
                if num_draft > 0 and scheduler.block_manager.reserve(seq, len(seq) + num_draft):
                    reserved.append(seq)
                    if self.draft_runner is None:
                        drafts.append(Draft(seq, None, 0, num_draft, ngram_tokens, tree=tree))
                        continue
                    state = self.reserve_draft(seq, num_draft)
                    if state is not None:
                        grammar = seq.grammar.fork() if seq.grammar is not None else None
                        drafts.append(Draft(seq, state, state.num_cached_tokens, num_draft, grammar=grammar))
                        continue
                    scheduler.block_manager.trim_reserved(seq, len(seq))
                    reserved.pop()
                if self.policy is None:
                    self.release(seq.seq_id)
                fallback.append(seq)
            self.propose(drafts)
            draft_seconds = perf_counter() - draft_started

            samples = []
            verification_started = perf_counter()
            if self.tree_verification:
                for draft in drafts:
                    seq = draft.seq
                    logits, cache = target.run_tree_logits(seq, draft.tree)
                    sample = sample_tree(
                        draft.tree, logits, seq.temperature, matcher=seq.grammar,
                        eos=None if seq.ignore_eos else scheduler.eos,
                    )
                    target.store_tree_cache(seq, cache, sample.cache_nodes)
                    samples.append(SpeculativeSample(sample.token_ids, sample.accepted_tokens))
            elif drafts:
                staged = [draft.verification_sequence() for draft in drafts]
                logits = target.run_verification_logits(staged)
                for draft, rows in zip(drafts, logits.split([len(d.token_ids) + 1 for d in drafts])):
                    mask_verification_logits(rows, draft.seq.grammar, draft.token_ids)
                    proposed_tokens = torch.tensor(draft.token_ids, device=rows.device)
                    if draft.seq.temperature == 0:
                        samples.append(verify_greedy(rows, proposed_tokens))
                    else:
                        probs = torch.softmax(rows.float() / draft.seq.temperature, dim=-1)
                        draft_probs = torch.stack(draft.probabilities) if draft.probabilities else None
                        samples.append(verify_sample(probs, draft_probs, proposed_tokens))
            verification_seconds = perf_counter() - verification_started
            fallback_tokens = target.run(fallback, False) if fallback else []
        except BaseException:
            for seq in reserved:
                scheduler.block_manager.trim_reserved(seq, len(seq))
                self.release(seq.seq_id)
            raise

        commit_started = perf_counter()
        scheduler.postprocess(fallback, fallback_tokens, False)
        if self.policy is not None:
            for seq, token in zip(fallback, fallback_tokens):
                state = self.states.get(seq.seq_id)
                if seq.is_finished:
                    self.release(seq.seq_id)
                elif state is not None:
                    # 暂停投机时保留已提交的草稿 KV，恢复后只补算期间新增的 token。
                    state.append_token(token)
        self.stats.fallback_tokens += len(fallback_tokens)
        num_output_tokens = len(fallback_tokens)
        verified = []
        for draft, sample in zip(drafts, samples):
            emitted = scheduler.commit_speculative(draft.seq, sample.token_ids)
            self.commit_draft(draft)
            self.stats.verified_requests += 1
            self.stats.proposed_tokens += draft.proposal_count
            accepted = min(sample.num_accepted, emitted)
            self.stats.accepted_tokens += accepted
            self.stats.speculative_output_tokens += emitted
            num_output_tokens += emitted
            verified.append((max(draft.tree.depths) if draft.tree else len(draft.token_ids), accepted))
        self.stats.draft_seconds += draft_seconds
        self.stats.verification_seconds += verification_seconds
        completed_at = perf_counter()
        self.stats.commit_seconds += completed_at - commit_started
        if profile is not None:
            self.stats.disabled_rounds += draft_length == 0
            self.policy.observe(
                profile, draft_length, completed_at - draft_started, num_output_tokens, len(seqs), verified,
            )
        return num_output_tokens
