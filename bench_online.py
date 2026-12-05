"""用同一到达轨迹比较 prefill、decode 和双 SLO 调度。"""

import argparse
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter, sleep

import torch

from bench_workloads import load_workloads
from nanovllm import LLM, SamplingParams
from nanovllm.engine.sequence import Sequence


@dataclass(slots=True)
class Request:
    case_id: str
    prompt: list[int]
    arrival: float
    seq: Sequence | None = None
    events: list[float] = field(default_factory=list)
    output_count: int = 0


def make_trace(workloads, count: int, rate: float, seed: int, long_input_tokens: int):
    rng = random.Random(seed)
    cases = list(zip(workloads["dialogue"], workloads["code"], workloads["json"]))
    ordered = [example for examples in cases for example in examples]
    arrival = 0.0
    requests = []
    for index in range(count):
        case_id, ids = ordered[index % len(ordered)]
        if long_input_tokens and index % 4 == 0:
            prefix = rng.choices(range(100, 10000), k=max(0, long_input_tokens - len(ids)))
            ids = prefix + ids
        requests.append(Request(case_id, ids, arrival))
        arrival += rng.expovariate(rate)
    return requests


def percentile(values: list[float], quantile: float):
    return sorted(values)[max(0, math.ceil(quantile * len(values)) - 1)] if values else None


def replay(engine: LLM, requests: list[Request], params: SamplingParams):
    engine.model_runner.accelerator.synchronize()
    started = perf_counter()
    next_request = 0
    live = []
    while live or next_request < len(requests):
        now = perf_counter() - started
        while next_request < len(requests) and requests[next_request].arrival <= now:
            request = requests[next_request]
            engine.add_request(request.prompt, params)
            request.seq = engine.scheduler.waiting[-1]
            # 即使上一轮 GPU 任务仍在执行，请求的排队时间也从预定到达时间起算。
            request.seq.arrival_time = started + request.arrival
            live.append(request)
            next_request += 1
        if not live:
            sleep(max(0.0, started + requests[next_request].arrival - perf_counter()))
            continue

        engine.step()
        for request in live:
            new_count = request.seq.num_completion_tokens
            if new_count > request.output_count:
                request.events.append(request.seq.last_output_time - started)
                request.output_count = new_count
        live = [request for request in live if not request.seq.is_finished]
    return max(request.events[-1] for request in requests)


def report(requests: list[Request], elapsed: float, ttft_slo: float, tpot_slo: float):
    rows = []
    gaps = []
    for request in requests:
        ttft = 1000 * (request.events[0] - request.arrival)
        tpot = 1000 * (request.events[-1] - request.events[0]) / (request.output_count - 1)
        gaps.extend(1000 * (b - a) for a, b in zip(request.events, request.events[1:]))
        rows.append({
            "case_id": request.case_id, "input_tokens": len(request.prompt), "output_tokens": request.output_count,
            "arrival_seconds": request.arrival, "ttft_ms": ttft, "tpot_ms": tpot,
            "within_slo": ttft <= ttft_slo and tpot <= tpot_slo, "output_events_seconds": request.events,
        })
    good_requests = sum(row["within_slo"] for row in rows)
    return {
        "elapsed_seconds": elapsed,
        "requests_per_second": len(rows) / elapsed,
        "output_tokens_per_second": sum(row["output_tokens"] for row in rows) / elapsed,
        "goodput_requests_per_second": good_requests / elapsed,
        "slo_attainment": good_requests / len(rows),
        "p99_ttft_ms": percentile([row["ttft_ms"] for row in rows], 0.99),
        "p99_tpot_ms": percentile([row["tpot_ms"] for row in rows], 0.99),
        "p99_output_gap_ms": percentile(gaps, 0.99),
        "requests": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--backend", choices=("cuda", "ascend"), default="cuda")
    parser.add_argument("--ascend-attention", choices=("reference", "cann"), default="reference")
    parser.add_argument("--draft-model", type=Path)
    parser.add_argument("--speculative-tokens", type=int, default=0)
    parser.add_argument("--speculation-method", choices=("draft_model", "ngram", "ngram_tree"), default="draft_model")
    parser.add_argument("--adaptive-speculation", action="store_true")
    parser.add_argument("--policy", choices=("prefill", "decode", "slo", "slo_admit", "mixed", "mixed_short"), required=True)
    parser.add_argument("--ttft-ms", type=float, default=500)
    parser.add_argument("--tpot-ms", type=float, default=50)
    parser.add_argument("--request-rate", type=float, nargs="+", required=True)
    parser.add_argument("--request-count", type=int, default=96)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--long-input-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("benchmarks") / "workloads.jsonl")
    args = parser.parse_args()
    if min(args.request_rate) <= 0 or args.request_count < 1 or args.output_tokens < 2 or args.long_input_tokens < 0:
        parser.error("Choose a positive arrival rate and request count, with at least two output tokens")

    engine = LLM(
        str(args.model.expanduser()),
        backend=args.backend,
        ascend_attention=args.ascend_attention,
        draft_model=str(args.draft_model.expanduser()) if args.draft_model else None,
        num_speculative_tokens=args.speculative_tokens, adaptive_speculation=args.adaptive_speculation,
        speculation_method=args.speculation_method,
        scheduling_policy=args.policy, ttft_slo_ms=args.ttft_ms, tpot_slo_ms=args.tpot_ms,
        max_num_seqs=16, max_num_batched_tokens=2048,
        max_model_len=max(args.long_input_tokens, 512) + args.output_tokens, gpu_memory_utilization=0.72,
    )
    workloads = load_workloads(engine, args.dataset)
    params = SamplingParams(temperature=0.6, max_tokens=args.output_tokens, ignore_eos=True)
    warmup = make_trace(workloads, 1, 1.0, args.seed + 1, args.long_input_tokens)
    replay(engine, warmup, params)
    for rate in args.request_rate:
        torch.manual_seed(args.seed)
        trace = make_trace(workloads, args.request_count, rate, args.seed, args.long_input_tokens)
        preempted = engine.scheduler.preemptions
        recomputed = engine.scheduler.recomputed_tokens
        elapsed = replay(engine, trace, params)
        print(json.dumps({
            "scheduling_policy": args.policy, "request_rate": rate, "seed": args.seed, "backend": args.backend,
            "ttft_slo_ms": args.ttft_ms, "tpot_slo_ms": args.tpot_ms,
            "preemptions": engine.scheduler.preemptions - preempted,
            "recomputed_tokens": engine.scheduler.recomputed_tokens - recomputed,
            "speculative_tokens": args.speculative_tokens, "adaptive_speculation": args.adaptive_speculation,
            "speculation_method": args.speculation_method,
        } | report(trace, elapsed, args.ttft_ms, args.tpot_ms)), flush=True)


if __name__ == "__main__":
    main()
