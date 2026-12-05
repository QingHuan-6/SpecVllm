"""对话、代码补全和 JSON 的固定数据集实验。"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from bench_decode import run_batch
from nanovllm import LLM, SamplingParams


def load_workloads(engine, source: Path):
    workloads = defaultdict(list)
    for line in source.read_text(encoding="utf-8").splitlines():
        example = json.loads(line)
        if example["kind"] == "code":
            ids = engine.tokenizer.encode(example["prompt"])
        else:
            ids = engine.tokenizer.apply_chat_template(
                example["messages"],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        workloads[example["kind"]].append((example["id"], ids))
    return workloads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--backend", choices=("cuda", "ascend"), default="cuda")
    parser.add_argument("--ascend-attention", choices=("reference", "cann"), default="reference")
    parser.add_argument("--model-dtype", choices=("auto", "bfloat16", "float16"), default="auto")
    parser.add_argument("--draft-model", type=Path)
    parser.add_argument("--draft-weight-quantization", choices=("auto", "w8a8"), default="auto")
    parser.add_argument("--speculative-tokens", type=int, default=0)
    parser.add_argument("--speculation-method", choices=("draft_model", "ngram", "ngram_tree"), default="draft_model")
    parser.add_argument("--adaptive-speculation", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output-tokens", type=int, default=96)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.72)
    parser.add_argument("--max-kv-cache-blocks", type=int)
    parser.add_argument("--fp32-logits", action="store_true")
    parser.add_argument("--fuse-qk-rope", action="store_true")
    parser.add_argument("--fuse-kv-write", action="store_true")
    parser.add_argument("--fuse-mlp-activation", action="store_true")
    parser.add_argument("--compile-shape-limit", type=int)
    parser.add_argument("--kv-cache-dtype", choices=("auto", "int8", "fp8", "int4"), default="auto")
    parser.add_argument("--workload", choices=("dialogue", "code", "json"))
    parser.add_argument("--constrained-json", action="store_true")
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("benchmarks") / "workloads.jsonl")
    args = parser.parse_args()
    if min(args.batch_size, args.output_tokens, args.repetitions) < 1:
        parser.error("batch-size, output-tokens and repetitions must be positive")
    if args.compile_shape_limit is not None:
        if args.compile_shape_limit < 1:
            parser.error("compile-shape-limit must be positive")
        from torch._dynamo import config as compile_config

        compile_config.recompile_limit = args.compile_shape_limit
    params = SamplingParams(temperature=args.temperature, max_tokens=args.output_tokens)
    max_batch = (args.batch_size + 15) // 16 * 16
    draft = str(args.draft_model.expanduser()) if args.draft_model else None
    engine = LLM(
        str(args.model.expanduser()), backend=args.backend, draft_model=draft, num_speculative_tokens=args.speculative_tokens,
        ascend_attention=args.ascend_attention,
        model_dtype=args.model_dtype,
        draft_weight_quantization=args.draft_weight_quantization,
        adaptive_speculation=args.adaptive_speculation, speculation_method=args.speculation_method,
        enforce_eager=args.eager, max_model_len=2048, max_num_seqs=max_batch,
        max_num_batched_tokens=1024, gpu_memory_utilization=args.gpu_memory_utilization,
        max_kv_cache_blocks=args.max_kv_cache_blocks, kv_cache_dtype=args.kv_cache_dtype, fp32_logits=args.fp32_logits,
        fuse_qk_rope=args.fuse_qk_rope, fuse_kv_write=args.fuse_kv_write,
        fuse_mlp_activation=args.fuse_mlp_activation,
    )
    workloads = load_workloads(engine, args.dataset)
    schemas = {}
    if args.constrained_json:
        for line in args.dataset.read_text(encoding="utf-8").splitlines():
            example = json.loads(line)
            if example["kind"] == "json":
                schemas[example["id"]] = example["schema"]
    for kind, entries in workloads.items():
        if args.workload and kind != args.workload:
            continue
        for start in range(0, len(entries), args.batch_size):
            batch = entries[start:start + args.batch_size]
            if any(len(ids) + args.output_tokens > engine.model_runner.config.max_model_len for _, ids in batch):
                raise ValueError("Workload exceeds max_model_len")
            for repetition in range(args.repetitions + 1):
                torch.manual_seed(args.seed + repetition)
                batch_params = params
                if args.constrained_json and kind == "json":
                    batch_params = [
                        SamplingParams(temperature=args.temperature, max_tokens=args.output_tokens,
                                       json_schema=schemas[case_id])
                        for case_id, _ in batch
                    ]
                result = run_batch(engine, [ids for _, ids in batch], batch_params, include_tokens=True)
                if repetition == 0:
                    continue
                for request, (case_id, ids) in zip(result["requests"], batch):
                    request["case_id"] = case_id
                    request["input_tokens"] = len(ids)
                    text = engine.tokenizer.decode(request["token_ids"], skip_special_tokens=True)
                    request["text"] = text
                    if kind == "json":
                        try:
                            request["parsed_json_object"] = isinstance(json.loads(text), dict)
                        except json.JSONDecodeError:
                            request["parsed_json_object"] = False
                print(json.dumps({
                    "workload": kind, "repetition": repetition, "batch_size": len(batch),
                    "speculative_tokens": args.speculative_tokens, "temperature": args.temperature,
                    "speculation_method": args.speculation_method,
                    "draft_weight_quantization": args.draft_weight_quantization,
                    "adaptive_speculation": args.adaptive_speculation,
                    "constrained_json": args.constrained_json and kind == "json",
                    "backend": args.backend,
                    "mode": "eager" if engine.model_runner.enforce_eager else "cuda_graph",
                    "kv_cache_dtype": args.kv_cache_dtype,
                    "fp32_logits": args.fp32_logits,
                    "compile_shape_limit": args.compile_shape_limit,
                    "fuse_qk_rope": args.fuse_qk_rope, "fuse_kv_write": args.fuse_kv_write,
                    "fuse_mlp_activation": args.fuse_mlp_activation,
                } | result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
