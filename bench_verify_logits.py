"""用同一批已知 token 前缀比较逐 token 解码与多位置 CUDA 验证的分布。"""

import argparse
import json
from pathlib import Path

import torch

from bench_decode import run_batch
from bench_workloads import load_workloads
from nanovllm import LLM, SamplingParams
from nanovllm.engine.sequence import Sequence


def prefill(runner, state, prefix):
    chunk = runner.config.max_num_batched_tokens
    for start in range(0, prefix, chunk):
        state.num_cached_tokens = start
        state.num_scheduled_tokens = min(chunk, prefix - start)
        runner.run_prefill_logits([state])
    state.num_cached_tokens = prefix
    state.num_scheduled_tokens = 0


def autoregressive_rows(runner, blocks, prompt, outputs):
    state = Sequence(prompt)
    if not blocks.reserve(state, len(prompt) + len(outputs)):
        raise RuntimeError("Insufficient blocks for the reference sequence")
    try:
        prefill(runner, state, len(prompt))
        result = []
        for token in outputs:
            state.append_token(token)
            result.append(runner.run_decode_logits([state])[0].float().cpu())
            state.num_cached_tokens += 1
        return result
    finally:
        blocks.deallocate(state)


def verification_rows(runner, blocks, ids, prompt_length, start, query_len):
    state = Sequence(ids[:prompt_length])
    if not blocks.reserve(state, start + query_len):
        raise RuntimeError("Insufficient blocks for the verification sequence")
    try:
        prefill(runner, state, prompt_length)
        for token in ids[prompt_length:start]:
            state.append_token(token)
            runner.run_decode_logits([state])
            state.num_cached_tokens += 1
        for token in ids[start:start + query_len]:
            state.append_token(token)
        state.num_scheduled_tokens = query_len
        return runner.run_verification_logits([state]).float().cpu()
    finally:
        blocks.deallocate(state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("benchmarks") / "workloads.jsonl")
    parser.add_argument("--query-lengths", nargs="+", type=int, default=[2, 3, 5, 9])
    parser.add_argument("--sampled-positions", type=int, default=18)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--kv-cache-dtype", choices=("auto", "int8", "fp8", "int4"), default="auto")
    parser.add_argument("--fp32-logits", action="store_true")
    args = parser.parse_args()
    if args.temperature <= 0 or min(args.query_lengths) < 2 or args.sampled_positions < max(args.query_lengths):
        parser.error("Use a positive temperature and enough sampled positions for each query length")
    torch.set_num_threads(2)

    engine = LLM(str(args.model.expanduser()), max_model_len=2048, max_num_batched_tokens=1024,
                 max_num_seqs=1, gpu_memory_utilization=0.72, max_kv_cache_blocks=8,
                 kv_cache_dtype=args.kv_cache_dtype, fp32_logits=args.fp32_logits)
    params = SamplingParams(temperature=0, max_tokens=args.sampled_positions, ignore_eos=True)
    runner = engine.model_runner
    blocks = engine.scheduler.block_manager
    for workload, entries in load_workloads(engine, args.dataset).items():
        for case, prompt in entries:
            generated = run_batch(engine, [prompt], params, include_tokens=True)["requests"][0]["token_ids"]
            ids = prompt + generated
            reference = autoregressive_rows(runner, blocks, prompt, generated)
            for query_len in args.query_lengths:
                for index in range(0, len(generated) - query_len + 1, query_len):
                    actual = verification_rows(runner, blocks, ids, len(prompt), len(prompt) + index, query_len)
                    for offset, row in enumerate(actual):
                        baseline = reference[index + offset]
                        p = (baseline / args.temperature).log_softmax(dim=-1)
                        q = (row / args.temperature).log_softmax(dim=-1)
                        print(json.dumps({
                            "workload": workload, "case": case, "query_len": query_len, "offset": offset,
                            "context_tokens": len(prompt) + index + offset + 1,
                            "kl_p_q": (p.exp() * (p - q)).sum().clamp_min(0).item(),
                            "top1_equal": baseline.argmax().item() == row.argmax().item(),
                            "max_logit_delta": (baseline - row).abs().max().item(),
                            "kv_cache_dtype": args.kv_cache_dtype, "fp32_logits": args.fp32_logits,
                            "temperature": args.temperature,
                        }), flush=True)


if __name__ == "__main__":
    main()
