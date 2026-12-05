"""从实验目录的 JSONL/JSON 生成可审查的 CUDA 消融 CSV。"""

import argparse
from collections import defaultdict
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import mean, median


def records(path):
    if path.is_file():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return []


def csv_table(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def decode_table(paths):
    for path in paths:
        groups = defaultdict(list)
        for run in records(path):
            if "batch_size" in run and "context_tokens" in run:
                groups[run["batch_size"], run["context_tokens"]].append(run)
        for (batch, context), runs in sorted(groups.items()):
            completed = [run for run in runs if run["status"] == "ok"]
            requests = [row for run in completed for row in run["requests"]]
            yield {
                "experiment": path.parent.name, "mode": path.stem, "batch": batch, "context_tokens": context,
                "runs": len(completed), "status": runs[0]["status"],
                "ttft_ms": median(row["ttft_ms"] for row in requests) if requests else None,
                "tpot_ms": median(row["tpot_ms"] for row in requests) if requests else None,
                "throughput_tokens_s": median(row["output_tokens_per_second"] for row in completed) if completed else None,
                "peak_allocated_mib": median(row["peak_allocated_mib"] for row in completed) if completed else None,
                "kv_pool_mib": runs[0].get("kv_pool_mib"), "weight_mib": runs[0].get("weight_mib"),
            }


def online_table(paths):
    groups = defaultdict(list)
    for path in paths:
        mode = path.stem.removeprefix("online-").rsplit("-", 1)[0]
        for row in records(path):
            groups[mode, row["request_rate"]].append(row)
    fields = ("goodput_requests_per_second", "p99_ttft_ms", "p99_tpot_ms", "p99_output_gap_ms", "slo_attainment",
              "output_tokens_per_second", "preemptions", "recomputed_tokens")
    for (mode, rate), runs in sorted(groups.items()):
        yield {"mode": mode, "offered_rps": rate, "runs": len(runs),
               **{field: median(row.get(field, 0) for row in runs) for field in fields}}


def mmlu_table(paths, dense_path):
    baseline = {row["row_id"]: row for row in records(dense_path)}
    for path in paths:
        examples = records(path)
        if not examples:
            continue
        baseline_accuracy = None
        delta = interval = None
        if {row["row_id"] for row in examples} == baseline.keys():
            differences = [int(row["correct"]) - int(baseline[row["row_id"]]["correct"]) for row in examples]
            baseline_accuracy = mean(row["correct"] for row in baseline.values())
            delta = mean(differences)
            interval = 1.96 * sqrt(mean((value - delta)**2 for value in differences) / len(differences))
        yield {"mode": path.stem, "questions": len(examples), "correct": sum(row["correct"] for row in examples),
               "accuracy": mean(row["correct"] for row in examples), "dense_accuracy": baseline_accuracy,
               "difference_pp": 100 * delta if delta is not None else None,
               "paired_95pct_low_pp": 100 * (delta - interval) if interval is not None else None,
               "paired_95pct_high_pp": 100 * (delta + interval) if interval is not None else None}


def retrieval_table(paths):
    for path in paths:
        groups = defaultdict(list)
        for row in records(path):
            groups[row["context_tokens"]].append(row)
        for length, examples in sorted(groups.items()):
            yield {"mode": path.stem, "context_tokens": length, "cases": len(examples),
                   "retrieved": sum(row["retrieved"] for row in examples), "exact": sum(row["exact_answer"] for row in examples),
                   "ttft_ms": median(row["requests"][0]["ttft_ms"] for row in examples)}


def verification_table(paths):
    for path in paths:
        samples = records(path)
        for query in ["all", *sorted({row["query_len"] for row in samples})]:
            rows = [row for row in samples if query == "all" or row["query_len"] == query]
            if rows:
                kl = [row["kl_p_q"] for row in rows]
                yield {"mode": path.stem, "query_len": query, "positions": len(rows), "mean_kl": mean(kl),
                       "max_kl": max(kl), "positions_kl_above_0_01": sum(value > 0.01 for value in kl),
                       "top1_identical": sum(row["top1_equal"] for row in rows)}


def workloads_table(paths):
    for path in paths:
        groups = defaultdict(list)
        for run in records(path):
            groups[run["workload"]].append(run)
        for kind, runs in sorted(groups.items()):
            requests = [row for run in runs for row in run["requests"]]
            speculation = [run["speculation"] for run in runs if "speculation" in run]
            proposed = sum(row["proposed_tokens"] for row in speculation)
            verified = sum(row["verified_requests"] for row in speculation)
            tpot = [row["tpot_ms"] for row in requests if row["tpot_ms"] is not None]
            yield {"mode": path.stem, "workload": kind, "cases": len(requests),
                   "ttft_ms": median(row["ttft_ms"] for row in requests), "tpot_ms": median(tpot) if tpot else None,
                   "proposal_count": proposed, "verified_count": verified,
                   "acceptance_rate": sum(row["accepted_tokens"] for row in speculation) / proposed if proposed else None,
                   "tokens_per_verification": sum(row["speculative_output_tokens"] for row in speculation) / verified if verified else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.experiments
    quality = root / "2026-12-04-cuda-quality-online"
    followup = root / "2026-12-05-cuda-followup"
    ablation = root / "2026-12-05-cuda-ablation"
    final_sweep = root / "2026-12-05-cuda-final-sweep"
    fusion = root / "2026-12-04-cuda-fusion-and-verifier"
    decode = sorted(path for folder, patterns in (
        ("2026-12-04-qwen3-1.7b-cuda-upstream-fa2", ("*.jsonl",)),
        ("2026-12-04-kv-quantization", ("decode-*.jsonl",)),
        ("2026-12-04-qwen3-4b-awq", ("short-*.jsonl", "awq-yarn-40k.jsonl")),
        ("2026-12-04-cuda-w8a8-and-sparse", ("sparse-*.jsonl", "w8a8.jsonl")),
        ("2026-12-04-cuda-fusion-and-verifier", ("fusion-*.jsonl",)),
        ("2026-12-05-cuda-ablation", ("decode-mixed-*.jsonl",)),
        ("2026-12-05-cuda-final-sweep", ("decode-splits-*.jsonl", "decode-mixed-*.jsonl", "decode-kv-paired-*.jsonl")),
    ) for pattern in patterns for path in (root / folder).glob(pattern))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("decode", decode_table(decode)),
        ("online", online_table(sorted(root.glob("2026-12-0[45]-cuda-*/online-*.jsonl")))),
        ("mmlu", mmlu_table(sorted([*quality.glob("mmlu-*.jsonl"), *followup.glob("mmlu-*.jsonl"),
                                    *ablation.glob("mmlu-mixed-*.jsonl"), *final_sweep.glob("mmlu-mixed-*.jsonl")]),
                            quality / "mmlu-dense.jsonl")),
        ("retrieval", retrieval_table(sorted([*quality.glob("retrieval-*.jsonl"), *followup.glob("retrieval-*.jsonl")]))),
        ("verification", verification_table(sorted(fusion.glob("verify-*.jsonl")))),
        ("workloads", workloads_table(sorted([
            *followup.glob("workloads-*.jsonl"), *ablation.glob("workloads-*.jsonl"),
            *final_sweep.glob("workloads-*.jsonl"),
        ]))),
    ):
        csv_table(args.output / f"{name}.csv", list(table))


if __name__ == "__main__":
    main()
