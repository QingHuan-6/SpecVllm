"""绘制 CUDA 实验汇总表，输出可用于技术报告的 SVG 和 PNG。"""

import argparse
import csv
from pathlib import Path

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_online(args.summary, args.output)
    plot_cache(args.summary, args.output)


if __name__ == "__main__":
    main()
