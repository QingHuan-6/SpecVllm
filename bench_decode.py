"""离线测量不同 batch 和上下文长度下的 TTFT、TPOT 与峰值显存。"""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from nanovllm import LLM, SamplingParams


def run_batch(engine, prompts, params, *, include_tokens: bool = False):
    """同一时刻提交所有请求，记录每条请求的首末输出时间。"""
    accelerator = engine.model_runner.accelerator
    accelerator.synchronize()
    accelerator.reset_peak_memory_stats()
    decoder = engine.speculative_decoder
    previous_stats = asdict(decoder.stats) if decoder is not None else None
    started = perf_counter()
    sequences = []
    request_params = [params] * len(prompts) if isinstance(params, SamplingParams) else params
    for prompt, sampling in zip(prompts, request_params, strict=True):
        engine.add_request(prompt, sampling)
        sequences.append(engine.scheduler.waiting[-1])

    first_tokens = {}
    last_tokens = {}
    while not engine.is_finished():
        outputs, _ = engine.step()
        elapsed = perf_counter() - started
        for seq in sequences:
            if seq.num_completion_tokens and seq.seq_id not in first_tokens:
                first_tokens[seq.seq_id] = elapsed
        for seq_id, _ in outputs:
            last_tokens[seq_id] = elapsed

    elapsed = max(last_tokens.values())
    requests = []
    for seq, sampling in zip(sequences, request_params, strict=True):
        first = first_tokens[seq.seq_id]
        last = last_tokens[seq.seq_id]
        count = seq.num_completion_tokens
        if not 1 <= count <= sampling.max_tokens or (sampling.ignore_eos and count != sampling.max_tokens):
            raise RuntimeError(f"Unexpected output length {count} for a {sampling.max_tokens}-token budget")
        request = {
            "output_tokens": count,
            "ttft_ms": first * 1000,
            "tpot_ms": (last - first) * 1000 / (count - 1) if count > 1 else None,
        }
        if include_tokens:
            request["token_ids"] = seq.completion_token_ids
        requests.append(request)
    output_tokens = sum(request["output_tokens"] for request in requests)
    result = {
        "requests": requests,
        "elapsed_seconds": elapsed,
        "output_tokens_per_second": output_tokens / elapsed,
        "peak_allocated_mib": accelerator.max_memory_allocated() / 1024**2,
        "peak_reserved_mib": accelerator.max_memory_reserved() / 1024**2,
    }
    if previous_stats is not None:
        speculation = {
            key: value - previous_stats[key] for key, value in asdict(decoder.stats).items()
        }
        proposed = speculation["proposed_tokens"]
        verified = speculation["verified_requests"]
        speculation["acceptance_rate"] = speculation["accepted_tokens"] / proposed if proposed else None
        speculation["mean_emitted_per_verification"] = (
            speculation["speculative_output_tokens"] / verified if verified else None
        )
        result["speculation"] = speculation
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="已下载的本地模型目录")
    parser.add_argument("--backend", choices=("cuda", "ascend"), default="cuda")
    parser.add_argument("--ascend-attention", choices=("reference", "cann"), default="reference")
    parser.add_argument("--ascend-awq", choices=("reference", "cann"), default="reference")
    parser.add_argument("--ascend-fused-ops", action="store_true")
    parser.add_argument("--model-dtype", choices=("auto", "bfloat16", "float16"), default="auto")
    parser.add_argument("--weight-quantization", choices=("auto", "w8a8"), default="auto")
    parser.add_argument("--awq-dense-model", type=Path)
    parser.add_argument("--awq-dense-layers", nargs="+", type=int, default=[])
    parser.add_argument("--fp32-logits", action="store_true")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--context-lengths", nargs="+", type=int, default=[512, 2048, 8192],
                        help="输入和输出合计的 token 数")
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--draft-model", type=Path, help="投机解码使用的本地草稿模型目录")
    parser.add_argument("--draft-weight-quantization", choices=("auto", "w8a8"), default="auto")
    parser.add_argument("--speculative-tokens", type=int, default=0)
    parser.add_argument("--speculation-method", choices=("draft_model", "ngram", "ngram_tree"), default="draft_model")
    parser.add_argument("--adaptive-speculation", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--eager", action="store_true", help="关闭 CUDA Graph")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--kv-cache-dtype", choices=("auto", "int8", "fp8", "int4"), default="auto")
    parser.add_argument("--kv-attention-splits", type=int, choices=(1, 2, 4, 8, 16, 32), default=4)
    parser.add_argument("--kv-sparse-mode", choices=("none", "window", "quest"), default="none")
    parser.add_argument("--kv-sparse-pages", type=int, default=16)
    parser.add_argument("--fuse-qk-rope", action="store_true")
    parser.add_argument("--fuse-kv-write", action="store_true")
    parser.add_argument("--fuse-mlp-activation", action="store_true")
    parser.add_argument("--max-kv-cache-blocks", type=int)
    parser.add_argument("--yarn-factor", type=float)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    args = parser.parse_args()

    model = args.model.expanduser()
    if not model.is_dir():
        parser.error(f"模型目录不存在：{model}")
    if min(args.batch_sizes) < 1 or args.repetitions < 1:
        parser.error("batch 和重复次数必须为正数")
    if not 2 <= args.output_tokens < min(args.context_lengths):
        parser.error("输出长度至少为 2 且必须小于总上下文长度")
    if args.max_num_batched_tokens < 1 or not 0 < args.gpu_memory_utilization <= 1:
        parser.error("prefill token 预算必须为正数，显存比例必须在 (0, 1] 内")
    draft = args.draft_model.expanduser() if args.draft_model is not None else None
    if args.speculative_tokens < 0 or (args.speculative_tokens and args.speculation_method == "draft_model"
                                      and (draft is None or not draft.is_dir())):
        parser.error("投机长度必须非负。启用投机时须提供有效的草稿模型目录")
    if args.temperature != 0 and not args.temperature > 1e-10:
        parser.error("temperature 必须为 0 或大于 1e-10")

    # 原版 CUDA Graph 以 16 为步长捕获大批次，预留能容纳最大测试 batch 的图。
    max_batch = (max(args.batch_sizes) + 15) // 16 * 16
    engine = LLM(
        str(model),
        backend=args.backend,
        ascend_attention=args.ascend_attention,
        ascend_awq=args.ascend_awq,
        ascend_fused_ops=args.ascend_fused_ops,
        model_dtype=args.model_dtype,
        weight_quantization=args.weight_quantization,
        awq_dense_model=str(args.awq_dense_model.expanduser()) if args.awq_dense_model else None,
        awq_dense_layers=tuple(args.awq_dense_layers),
        fp32_logits=args.fp32_logits,
        enforce_eager=args.eager,
        max_model_len=max(args.context_lengths),
        max_num_seqs=max_batch,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_dtype=args.kv_cache_dtype,
        kv_attention_splits=args.kv_attention_splits,
        kv_sparse_mode=args.kv_sparse_mode,
        kv_sparse_pages=args.kv_sparse_pages,
        fuse_qk_rope=args.fuse_qk_rope, fuse_kv_write=args.fuse_kv_write,
        fuse_mlp_activation=args.fuse_mlp_activation,
        max_kv_cache_blocks=args.max_kv_cache_blocks,
        yarn_factor=args.yarn_factor,
        draft_model=str(draft) if draft is not None else None,
        draft_weight_quantization=args.draft_weight_quantization,
        num_speculative_tokens=args.speculative_tokens,
        speculation_method=args.speculation_method,
        adaptive_speculation=args.adaptive_speculation,
    )
    startup_peak_mib = engine.model_runner.startup_peak_bytes / 2**20
    config = engine.model_runner.config
    accelerator = engine.model_runner.accelerator
    runners = [engine.model_runner]
    if engine.model_runner.draft_runner is not None:
        runners.append(engine.model_runner.draft_runner)
    weight_storages = {}
    for runner in runners:
        for param in runner.model.parameters():
            storage = param.untyped_storage()
            weight_storages[storage.data_ptr()] = storage.nbytes()
    params = SamplingParams(temperature=args.temperature, max_tokens=args.output_tokens, ignore_eos=True)
    vocab_limit = min(10000, config.hf_config.vocab_size)
    metadata = {
        "model": str(model),
        "backend": config.backend,
        "ascend_attention": config.ascend_attention if config.backend == "ascend" else None,
        "ascend_awq": config.ascend_awq if config.backend == "ascend" else None,
        "ascend_fused_ops": config.ascend_fused_ops,
        "accelerator": accelerator.get_device_name(),
        "gpu": accelerator.get_device_name() if config.backend == "cuda" else None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "mode": "eager" if config.enforce_eager else "cuda_graph",
        "weight_dtype": str(config.hf_config.dtype),
        "fp32_logits": config.fp32_logits,
        "weight_quantization": ("w8a8" if args.weight_quantization == "w8a8" else
                                (getattr(config.hf_config, "quantization_config", None) or {}).get("quant_method")),
        "awq_dense_layers": config.awq_dense_layers,
        "weight_mib": sum(weight_storages.values()) / 2**20,
        "startup_peak_mib": startup_peak_mib,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "kv_cache_dtype": config.kv_cache_dtype,
        "kv_attention_splits": config.kv_attention_splits if config.kv_cache_dtype != "auto" else None,
        "kv_sparse_mode": config.kv_sparse_mode,
        "kv_sparse_pages": config.kv_sparse_pages if config.kv_sparse_mode != "none" else None,
        "fuse_qk_rope": config.fuse_qk_rope,
        "fuse_kv_write": config.fuse_kv_write,
        "fuse_mlp_activation": config.fuse_mlp_activation,
        "yarn_factor": config.yarn_factor,
        "kv_allocated_blocks": config.num_kvcache_blocks,
        "kv_block_bytes": engine.model_runner.kv_block_bytes(),
        "kv_pool_mib": sum(runner.config.num_kvcache_blocks * runner.kv_block_bytes() for runner in runners) / 2**20,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "seed": args.seed,
        "temperature": args.temperature,
        "draft_model": str(draft) if args.speculative_tokens else None,
        "draft_weight_quantization": args.draft_weight_quantization,
        "speculative_tokens": args.speculative_tokens,
        "speculation_method": args.speculation_method,
        "adaptive_speculation": args.adaptive_speculation,
    }
    for batch_size in args.batch_sizes:
        for context_length in args.context_lengths:
            case = metadata | {
                "batch_size": batch_size,
                "context_tokens": context_length,
                "input_tokens": context_length - args.output_tokens,
                "output_tokens": args.output_tokens,
            }
            blocks_per_request = (context_length + engine.scheduler.block_size - 1) // engine.scheduler.block_size
            if context_length > config.max_model_len or blocks_per_request * batch_size > config.num_kvcache_blocks:
                print(json.dumps(case | {"status": "skipped", "reason": "model_or_kv_capacity"}), flush=True)
                continue

            for repetition in range(args.repetitions + 1):
                # 形状和轮次决定输入，调整矩阵顺序或跳过其他配置也能重现本轮。
                rng = random.Random(f"{args.seed}:{batch_size}:{context_length}:{repetition}")
                torch.manual_seed(rng.randrange(2**63))
                prompts = [
                    rng.choices(range(vocab_limit), k=case["input_tokens"])
                    for _ in range(batch_size)
                ]
                stats = run_batch(engine, prompts, params)
                if repetition:
                    print(json.dumps(case | {"status": "ok", "repetition": repetition} | stats), flush=True)


if __name__ == "__main__":
    main()
