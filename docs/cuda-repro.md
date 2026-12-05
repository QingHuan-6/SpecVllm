# CUDA 复现步骤

## 环境

实验在 Linux 用户态和 NVIDIA CUDA 驱动上运行。本机使用 WSL2 Ubuntu，GPU 为 RTX 5070 Ti Laptop。保存 `nvidia-smi -q`、Python、PyTorch、Triton、Transformers、FlashAttention 与 CUDA 工具链版本。12 GB 的配置从目标 Qwen3-1.7B 和草稿 Qwen3-0.6B 起步，两者的 token ID 与停止规则须匹配。4B 权重量化与 YaRN 实验使用独立模型路径。

```bash
python -m venv .venv
source .venv/bin/activate
# 在此环境中先安装与 GPU、驱动兼容的 CUDA PyTorch 和 FlashAttention。
pip install -e '.[structured]'
pip install 'pyarrow==20.0.0' matplotlib
python -m unittest discover -s tests -v
```

Qwen3-4B AWQ 需要 `.[awq]`，固定 PyTorch 与 vLLM 的兼容版本后再装。当前实验机的 vLLM 为 0.34，AWQ 只借用其 Triton 矩阵乘与解包。FlashAttention 正式数据用 2.8.3.post2 的官方源码构建，针对 SM120 并以 C++20 编译。AWQ 和原生 FlashAttention 各自第一次运行会编译内核。用本地模型快照复跑可以开启 `TRANSFORMERS_OFFLINE=1`。 [FlashAttention 安装说明](https://github.com/Dao-AILab/flash-attention#installation-and-features) · [vLLM AWQ 后端](https://docs.vllm.ai/en/v0.34.0/api/vllm/model_executor/layers/quantization/auto_awq/)

如需重编本次 SM120 wheel，在单独目录解开 PyPI 的 `flash_attn` 2.8.3.post2 源码，确保 `CUDA_HOME` 目录中的 `bin/nvcc` 和 CUDA 头文件同属 13.5。在与目标 PyTorch 相同的 Python 环境中，把该源码副本 `setup.py` 的 C++17 编译选项改成 C++20，再执行以下命令。`MAX_JOBS` 可按主机内存调整，CUDA 大型模板编译的内存占用较高。

```bash
cd /path/to/flash-attn-source
FLASH_ATTN_CUDA_ARCHS=120 FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=4 NVCC_THREADS=2 \
  python -m pip wheel --no-build-isolation --no-deps --wheel-dir ./wheels .
python -m pip install --no-deps ./wheels/flash_attn-*.whl
```

## 原版与当前实现

原版目录用 `git archive` 导出固定上游提交。计时入口取 `ad36f55`，在原版目录调用。保存两份独立结果以便分析 CUDA Graph。

```bash
original=$(mktemp -d)
git archive bb823b3 | tar -x -C "$original"
git show ad36f55:bench_decode.py > "$original/bench_decode.py"
target="$HOME/huggingface/Qwen3-1.7B"
draft="$HOME/huggingface/Qwen3-0.6B"
(cd "$original" && python bench_decode.py --model "$target" \
  --batch-sizes 1 4 16 --context-lengths 512 2048 8192 --output-tokens 128 --repetitions 3)
(cd "$original" && python bench_decode.py --model "$target" --eager \
  --batch-sizes 1 4 16 --context-lengths 512 2048 8192 --output-tokens 128 --repetitions 3)
```

当前目录的投机消融使用 `benchmarks/workloads.jsonl`。普通自回归、不同草稿长度及其他策略都用同温度、同输出上限和同 JSON Schema 设置。

```bash
python bench_workloads.py --model "$target" --fp32-logits --constrained-json --temperature 0.6
for k in 1 2 4 8; do
  python bench_workloads.py --model "$target" --draft-model "$draft" --speculative-tokens "$k" \
    --fp32-logits --constrained-json --temperature 0.6
done
python bench_workloads.py --model "$target" --draft-model "$draft" --speculative-tokens 4 \
  --adaptive-speculation --fp32-logits --constrained-json --temperature 0.6
python bench_workloads.py --model "$target" --speculative-tokens 4 --speculation-method ngram_tree \
  --fp32-logits --constrained-json --temperature 0.6
python bench_verify_logits.py --model "$target" --fp32-logits
```

4B 融合对照使用本地稠密 Qwen3-4B 检查点和相同的 0.6B 草稿。三组都打开相同融合项，并记录重复次数与 FP32 logits 设置。

```bash
target4="$HOME/huggingface/Qwen3-4B"
for k in 0 4 8; do
  draft_args=()
  if [ "$k" != 0 ]; then draft_args+=(--draft-model "$draft" --speculative-tokens "$k"); fi
  python bench_workloads.py --model "$target4" --fp32-logits --fuse-qk-rope --fuse-kv-write \
    --fuse-mlp-activation --compile-shape-limit 48 --temperature 0.6 --constrained-json \
    --output-tokens 96 --repetitions 3 --max-kv-cache-blocks 12 --gpu-memory-utilization 0.94 \
    "${draft_args[@]}"
done
```

## KV、在线服务与长上下文

```bash
for cache in auto int8 fp8 int4; do
  python bench_decode.py --model "$target" --kv-cache-dtype "$cache" --max-kv-cache-blocks 128 \
    --batch-sizes 1 4 --context-lengths 2048 8192 32768 --output-tokens 32 --repetitions 3 --temperature 0
done
python bench_retrieval.py --model "$target" --contexts 8192 32768 --kv-sparse-mode quest --kv-sparse-pages 16

for policy in prefill decode slo mixed; do
  for seed in 42 43 44; do
    python bench_online.py --model "$target" --policy "$policy" --request-rate 5 15 25 40 \
      --request-count 96 --output-tokens 64 --long-input-tokens 2048 --ttft-ms 500 --tpot-ms 50 --seed "$seed"
  done
done

python bench_profile.py --model "$target" --input-tokens 2048 --steps 16 --trace graph.trace.json

ncu --profile-from-start off --launch-count 2 --clock-control none --cache-control none \
  --kernel-name-base demangled --kernel-name 'regex:.*(gemm|gemv|xmma|cutlass|flash_fwd).*' \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum --csv \
  python bench_profile.py --model "$target" --eager --input-tokens 2048 --hardware-range

awq="$HOME/huggingface/Qwen3-4B-AWQ"
python bench_decode.py --model "$awq" --yarn-factor 4 --batch-sizes 1 --context-lengths 40960 \
  --output-tokens 768 --repetitions 3 --max-num-batched-tokens 1024 --max-kv-cache-blocks 160 \
  --gpu-memory-utilization 0.86 --temperature 0
python bench_retrieval.py --model "$awq" --yarn-factor 4 --contexts 40976 --output-tokens 32 \
  --gpu-memory-utilization 0.88
```

五样例 MMLU 使用 Hugging Face `cais/mmlu` 的 `all` 分区，在固定 revision `c30699e8356da336a370243923dbaf21066bb9fe` 取 `test` 和 `dev` Parquet。针对量化配置的选择使用独立 `validation`，再用相同的 test 题目比较准确率与配对差。保存每题 ID、预测、正误与 A–D 分数。`--per-subject 8` 组成 456 题，`--per-subject 0` 使用完整 split。[数据集与分区](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe/all)

```bash
python bench_mmlu.py --model "$awq" --model-dtype float16 \
  --test /path/to/test.parquet --dev /path/to/dev.parquet --shots 5 --per-subject 8
```

实验报告中的数据按原始文件命名约定汇总。图表中容量测试、任务精度和吞吐使用不同轴或独立表格。`skipped` 行保留显存或模型容量原因。

```bash
pip install 'jsonschema==4.25.1'
python benchmarks/check_json.py --output json-validity.csv /path/to/workloads-*.jsonl
python benchmarks/pack_cuda_evidence.py /path/to/experiments SpecVllm-cuda-evidence.zip
```
