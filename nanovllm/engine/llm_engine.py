import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.speculative_decoder import SpeculativeDecoder
from nanovllm.engine.structured import GrammarBackend


# 推理总入口。负责接收请求、驱动调度与模型执行，并把结果还给调用者。
class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        draft_config = None
        if config.num_speculative_tokens and config.speculation_method == "draft_model":
            draft_config = Config(
                config.draft_model, backend=config.backend, max_num_batched_tokens=config.max_num_batched_tokens,
                ascend_attention=config.ascend_attention,
                ascend_fused_ops=config.ascend_fused_ops,
                max_num_seqs=config.max_num_seqs, max_model_len=config.max_model_len,
                enforce_eager=config.enforce_eager, kvcache_block_size=config.kvcache_block_size,
                yarn_factor=config.yarn_factor, yarn_original_positions=config.yarn_original_positions,
                fp32_logits=config.fp32_logits,
                model_dtype=config.model_dtype if config.backend == "ascend" else "auto",
                weight_quantization=config.draft_weight_quantization,
                fuse_qk_rope=config.fuse_qk_rope, fuse_kv_write=config.fuse_kv_write,
                fuse_mlp_activation=config.fuse_mlp_activation,
            )
            draft_tokenizer = AutoTokenizer.from_pretrained(draft_config.model, use_fast=True)
            if (draft_config.hf_config.vocab_size != config.hf_config.vocab_size
                    or draft_tokenizer.eos_token_id != config.eos
                    or draft_tokenizer.get_vocab() != self.tokenizer.get_vocab()):
                raise ValueError("The target and draft models must use the same token ID mapping and EOS")
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        # 张量并行把同一个模型拆到多张 GPU。rank 0 留在主进程，其余 rank 各有一个工作进程。
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        # ModelRunner 先按显存决定 KV 块数，Scheduler 再用这个块数建立分配表。
        self.model_runner = ModelRunner(config, 0, self.events, draft_config)
        self.scheduler = Scheduler(config)
        self.grammar_backend = None
        self.speculative_decoder = None
        if config.num_speculative_tokens:
            self.speculative_decoder = SpeculativeDecoder(
                self.model_runner.draft_runner, config.num_speculative_tokens,
                adaptive=config.adaptive_speculation, tree_verification=config.speculation_method == "ngram_tree",
            )
        atexit.register(self.exit)

    def exit(self):
        if not hasattr(self, "model_runner"):
            return
        self.model_runner.call("exit")
        self.speculative_decoder = None
        del self.model_runner
        for p in self.ps:
            p.join()

    # 字符串经分词器转成整数 token ID。也可以直接传入已经编码好的 ID 列表。
    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        config = self.model_runner.config
        requested_tokens = len(prompt) + sampling_params.max_tokens
        if not prompt or sampling_params.max_tokens < 1 or requested_tokens > config.max_model_len:
            raise ValueError("Requests require a nonempty prompt and a generation budget within max_model_len")
        if requested_tokens - 1 > config.num_kvcache_blocks * config.kvcache_block_size:
            raise ValueError("The request generation budget exceeds the KV cache capacity")
        seq = Sequence(prompt, sampling_params)
        if sampling_params.json_schema is not None:
            if config.tensor_parallel_size != 1:
                raise ValueError("JSON Schema decoding requires tensor_parallel_size=1")
            if self.grammar_backend is None:
                self.grammar_backend = GrammarBackend(self.tokenizer, config.hf_config.vocab_size, config.eos)
            seq.grammar = self.grammar_backend.matcher(sampling_params.json_schema)
        self.scheduler.add(seq)

    def step(self):
        # 一次 step 只执行一个批次。调度器先选请求，GPU 再前向并采样，最后更新请求状态。
        started = perf_counter()
        seqs, is_prefill = self.scheduler.schedule()
        if self.speculative_decoder is not None:
            self.speculative_decoder.release_inactive(self.scheduler)
        # 这项统计供进度条使用。prefill 返回正的输入 token 数，decode 用负的序列数标记阶段。
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        if self.speculative_decoder is not None and not is_prefill:
            num_tokens = -self.speculative_decoder.decode(seqs, self.model_runner, self.scheduler)
        else:
            token_ids = self.model_runner.call("run", seqs, is_prefill)
            self.scheduler.postprocess(seqs, token_ids, is_prefill)
        if self.scheduler.slo is not None:
            self.scheduler.slo.observe(is_prefill, len(seqs), num_tokens, perf_counter() - started)
        # 当前接口只在请求结束的那一步返回它的完整结果。
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        # 这里是离线批处理。先把输入全入队，再一次次调用 step，直到没有待处理请求。
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        # 请求结束的顺序可能不同。按递增的请求 ID 排序，恢复传入顺序。
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
