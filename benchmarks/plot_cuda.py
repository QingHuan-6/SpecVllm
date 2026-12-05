"""绘制 CUDA 实验汇总表，输出可用于技术报告的 SVG 和 PNG。"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt


def read(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def save(fig, stem):
    for extension in ("svg", "png"):
        fig.savefig(stem.with_suffix(f".{extension}"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_online(folder, output):
    rows = read(folder, "online")
    lines = {
        "prefill": "Prefill first", "decode": "Decode first", "slo": "Dual SLO",
        "adaptive": "Adaptive speculation", "slo-adaptive": "Dual SLO + adaptive",
        "opportunistic": "Admission variant", "mixed": "Mixed batches",
        "mixed-short": "Mixed with short-prefill priority",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for mode, label in lines.items():
        points = sorted((row for row in rows if row["mode"] == mode), key=lambda row: float(row["offered_rps"]))
        if points:
            rates = [float(row["offered_rps"]) for row in points]
            axes[0].plot(rates, [float(row["goodput_requests_per_second"]) for row in points], marker="o", label=label)
            axes[1].plot(rates, [float(row["p99_tpot_ms"]) for row in points], marker="o", label=label)
    axes[0].set_ylabel("SLO-compliant requests/s")
    axes[1].set_ylabel("P99 TPOT (ms/token)")
    axes[1].axhline(50, color="gray", linewidth=1, linestyle="--")
    for axis in axes:
        axis.set_xlabel("Offered requests/s")
        axis.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    save(fig, output / "online-slo")


def plot_cache(folder, output):
    decode = read(folder, "decode")
    retrieval = read(folder, "retrieval")
    rows = [row for row in decode if row["experiment"].endswith("kv-quantization") and row["batch"] == "1"
            and row["context_tokens"] == "32768" and row["status"] == "ok"]
    modes = [("auto", "dense", "BF16"), ("int8", "int8", "INT8"), ("fp8", "fp8", "FP8"), ("int4", "int4", "INT4")]
    cases = {row["mode"].removeprefix("retrieval-"): row for row in retrieval if row["context_tokens"] == "32768"}
    fig, (memory, quality) = plt.subplots(1, 2, figsize=(9.5, 3.5), layout="constrained")
    for mode, retrieval_mode, label in modes:
        row = next(row for row in rows if row["mode"] == f"decode-{mode}")
        memory.scatter(float(row["kv_pool_mib"]) / 1024, float(row["tpot_ms"]), s=55, label=label)
        result = cases[retrieval_mode]
        quality.bar(label, float(result["retrieved"]) / float(result["cases"]))
    memory.set(xlabel="KV pool (GiB, 128 pages)", ylabel="P50 TPOT (ms/token)")
    quality.set(ylabel="Retrieval accuracy (10 cases)", ylim=(0, 1.1))
    memory.legend()
    for axis in (memory, quality):
        axis.grid(True, alpha=0.22)
    save(fig, output / "kv-cache-32k")


def plot_roofline(profile_paths, output):
    samples = [json.loads(path.read_text(encoding="utf-8")) for path in profile_paths]
    reference = next((sample for sample in samples if not sample["eager"] and not sample["fuse_qk_rope"]), samples[0])
    caps = reference["ceilings"]
    bandwidth = caps["measured_copy_gb_s"] / 1000
    compute = caps["measured_bf16_gemm_tflops"]
    ridge = compute / bandwidth
    fig, axis = plt.subplots(figsize=(6.5, 4.2), layout="constrained")
    axis.loglog([0.1, ridge, 1000], [bandwidth * 0.1, compute, compute], linewidth=2, color="#43546a",
                label="CUDA copy and BF16 GEMM references")
    for sample in samples:
        work = sample["modeled"]
        operations = work["linear_flops"] + work["attention_flops"]
        elapsed = median(step["host_step_ms"] for step in sample["timings"])
        name = "Eager" if sample["eager"] else "Graph + fusion" if sample["fuse_qk_rope"] else "Graph"
        axis.scatter(work["modeled_flops_per_byte"], operations / elapsed / 1e9, marker="o", s=48, label=name)
    axis.set(xlabel="Estimated FLOPs per payload byte", ylabel="Modeled FLOPs / host time (TFLOP/s)",
             title="Qwen3-1.7B decode, batch 1, 2K input")
    axis.grid(True, which="both", alpha=0.22)
    axis.legend(fontsize=8)
    save(fig, output / "empirical-roofline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profiles", type=Path, nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_online(args.summary, args.output)
    plot_cache(args.summary, args.output)
    if args.profiles:
        plot_roofline(args.profiles, args.output)


if __name__ == "__main__":
    main()
