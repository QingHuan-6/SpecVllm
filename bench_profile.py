"""用 CUDA Events 和 PyTorch Profiler 剖析原始 BF16 自回归 decode。"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch

from nanovllm import LLM, SamplingParams


def event_timings(operation, repetitions):
    for _ in range(4):
        operation()
    torch.cuda.synchronize()
    intervals = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                 for _ in range(repetitions)]
    for start, stop in intervals:
        start.record()
        operation()
        stop.record()
    torch.cuda.synchronize()
    return [start.elapsed_time(stop) for start, stop in intervals]


def measured_ceilings():
    element_count = 2**25
    source = torch.randn(element_count, device="cuda", dtype=torch.bfloat16)
    destination = torch.empty_like(source)
    copy_times = event_timings(lambda: destination.copy_(source), 9)
    copy_bytes = 2 * source.nbytes
    del source, destination

    size = 4096
    a = torch.randn((size, size), device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    output = torch.empty_like(a)
    gemm_times = event_timings(lambda: torch.mm(a, b, out=output), 9)
    return {
        "copy_ms": copy_times, "copy_bytes_read_and_written": copy_bytes,
        "measured_copy_gb_s": copy_bytes / (median(copy_times) * 1e6),
        "gemm_ms": gemm_times, "gemm_flops": 2 * size**3,
        "measured_bf16_gemm_tflops": (2 * size**3) / (median(gemm_times) * 1e9),
    }


def decode_samples(engine, steps):
    intervals = []
    for _ in range(steps):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        wall_start = perf_counter()
        start.record()
        engine.step()
        stop.record()
        wall_ms = (perf_counter() - wall_start) * 1000
        intervals.append((start, stop, wall_ms))
    torch.cuda.synchronize()
    return [{"device_interval_ms": start.elapsed_time(stop), "host_step_ms": wall_ms}
            for start, stop, wall_ms in intervals]


def classify_kernel(name):
    name = name.lower()
    if any(word in name for word in ("flash", "paged_attention", "_paged_partition", "_combine_partitions")):
        return "attention"
    if any(word in name for word in ("gemm", "gemv", "cutlass", "cublas", "mma")):
        return "linear"
    if any(word in name for word in ("kvcache", "kv_cache", "_store_quantized")):
        return "kv_write"
    if any(word in name for word in ("argmax", "multinomial", "philox", "sampl")):
        return "sampling"
    if any(word in name for word in ("rms", "rotary", "norm_rope", "silu")):
        return "norm_rope_activation"
    if "memcpy" in name or "memset" in name:
        return "copy_or_fill"
    return "other"


def modeled_work(engine, history, batch, ceilings):
    runner = engine.model_runner
    config = runner.config.hf_config
    matrices = sum(param.numel() for name, param in runner.model.named_parameters()
                   if param.ndim == 2 and "embed_tokens" not in name)
    # QK 和对 V 的加权求和各按乘加两次浮点运算计。
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    attention_flops = 4 * batch * history * config.num_hidden_layers * config.num_attention_heads * head_dim
    linear_flops = 2 * batch * matrices
    kv_bytes = runner.kv_block_bytes() // runner.block_size * batch * history
    weight_bytes = matrices * config.dtype.itemsize
    flops, bytes_read = linear_flops + attention_flops, kv_bytes + weight_bytes
    return {
        "linear_flops": linear_flops, "attention_flops": attention_flops,
        "weight_payload_bytes": weight_bytes, "kv_payload_bytes": kv_bytes,
        "modeled_flops_per_byte": flops / bytes_read,
        "measured_ceiling_compute_ms": flops / (ceilings["measured_bf16_gemm_tflops"] * 1e9),
        "measured_ceiling_memory_ms": bytes_read / (ceilings["measured_copy_gb_s"] * 1e6),
    }


def summarize_trace(trace_path):
    data = json.loads(trace_path.read_text(encoding="utf-8"))["traceEvents"]
    gpu, cpu = defaultdict(lambda: {"count": 0, "duration_us": 0.0}), defaultdict(float)
    for event in data:
        name = event.get("name", "")
        duration = event.get("dur", 0)
        if event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and duration:
            bucket = gpu[classify_kernel(name)]
            bucket["count"] += 1
            bucket["duration_us"] += duration
        if name.startswith("specvllm_"):
            cpu[name] += duration
    return dict(gpu), dict(cpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--hardware-range", action="store_true", help="只开启一次 Nsight Compute 可采集的 decode")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--input-tokens", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--fuse-qk-rope", action="store_true")
    parser.add_argument("--fuse-kv-write", action="store_true")
    parser.add_argument("--fuse-mlp-activation", action="store_true")
    args = parser.parse_args()
    if args.trace is None and not args.hardware_range:
        parser.error("Provide --trace for PyTorch profiling or --hardware-range for Nsight Compute")
    ceilings = None if args.hardware_range else measured_ceilings()
    torch.cuda.empty_cache()
    engine = LLM(str(args.model.expanduser()), enforce_eager=args.eager, max_num_seqs=args.batch_size,
                 max_model_len=args.input_tokens + 2 * args.steps + 16, max_num_batched_tokens=2048,
                 gpu_memory_utilization=0.75, fuse_qk_rope=args.fuse_qk_rope,
                 fuse_kv_write=args.fuse_kv_write, fuse_mlp_activation=args.fuse_mlp_activation)
    randomizer = random.Random(42)
    sampling = SamplingParams(temperature=0, ignore_eos=True, max_tokens=2 * args.steps + 8)
    for _ in range(args.batch_size):
        engine.add_request(randomizer.choices(range(10000), k=args.input_tokens), sampling)
    while any(seq.num_completion_tokens == 0 for seq in engine.scheduler.running) or engine.scheduler.waiting:
        engine.step()
    decode_samples(engine, 3)
    if args.hardware_range:
        with torch.cuda.profiler.profile():
            engine.step()
            torch.cuda.synchronize()
        return
    measurements = decode_samples(engine, args.steps)

    def annotate(target, method, label):
        original = getattr(target, method)

        def wrapped(*values, **options):
            with torch.profiler.record_function(label):
                return original(*values, **options)

        setattr(target, method, wrapped)

    runner = engine.model_runner
    annotate(engine.scheduler, "schedule", "specvllm_schedule")
    annotate(engine.scheduler, "postprocess", "specvllm_commit")
    annotate(runner, "prepare_decode", "specvllm_inputs")
    annotate(runner.model, "compute_logits", "specvllm_lm_head")
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                          torch.profiler.ProfilerActivity.CUDA]) as profile:
        for _ in range(args.steps):
            with torch.profiler.record_function("specvllm_step"):
                engine.step()
    profile.export_chrome_trace(str(args.trace))
    gpu, cpu = summarize_trace(args.trace)
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "eager": args.eager, "input_tokens": args.input_tokens, "batch_size": args.batch_size,
        "fuse_qk_rope": args.fuse_qk_rope, "fuse_kv_write": args.fuse_kv_write,
        "fuse_mlp_activation": args.fuse_mlp_activation,
        "profiling_steps": args.steps, "timings": measurements, "ceilings": ceilings,
        "modeled": modeled_work(engine, args.input_tokens + 1, args.batch_size, ceilings),
        "gpu_time_by_kernel_name": gpu, "cpu_annotation_total_us": cpu,
    }, indent=2))


if __name__ == "__main__":
    main()
