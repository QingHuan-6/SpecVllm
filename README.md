<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## SpecVllm 毕业设计

- [设计计划](plan.md) 包含任务范围、模型显存预算和实现参考。
- [CUDA 复现步骤](docs/cuda-repro.md) 包含原版基线、投机解码、SLO、低比特和长上下文的命令。
- [CUDA 实验报告](docs/cuda-report.md) 与 [论文材料](docs/thesis-material.md) 收录结果、消融、局限和参考文献。

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

For this fork on NVIDIA, install from the checkout with `pip install -e '.[cuda]'`.
For the Ascend reference backend, install a compatible CANN, PyTorch, and
TorchNPU stack, then run `pip install -e .` in that environment. See
[Ascend reference and smoke tests](docs/ascend.md) for the device checks and commands.

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Fixed-length speculative decoding

Use local Qwen3 checkpoints with matching token IDs and EOS. The target and
draft models share one CUDA device budget and maintain separate KV caches.

```python
from nanovllm import LLM, SamplingParams

llm = LLM(
    "/path/to/Qwen3-1.7B",
    draft_model="/path/to/Qwen3-0.6B",
    num_speculative_tokens=4,
    tensor_parallel_size=1,
)
outputs = llm.generate(["Explain why the sky looks blue."], SamplingParams(temperature=0.6))
```

Use `temperature=0` to compare greedy output IDs with the baseline. Use
`num_speculative_tokens=0` to run ordinary autoregressive decoding. This
implementation supports batches on one CUDA device. It falls back to ordinary
decoding if there is insufficient KV capacity for the candidates.

Set `adaptive_speculation=True` to choose the length online up to
`num_speculative_tokens`. The controller learns per-shape timing and accepted
prefix lengths, and can choose zero candidates on expensive or low-acceptance
workloads. It periodically retries candidates when the workload changes.

For a draft-model-free comparison, set `speculation_method="ngram"` and
`num_speculative_tokens=4`. The engine proposes from repeats in the request's own
token history.

Use `speculation_method="ngram_tree"` to verify up to four historical
continuations in one model forward for a request. The reference tree attention
uses an explicit ancestor mask and commits KV for only the selected path.

Install the JSON Schema support with `pip install '.[structured]'` and pass
`SamplingParams(json_schema={"type": "object"})`. Ordinary generation and
speculative generation apply the same request grammar. Each proposal round
works on a copy of the accepted grammar state.

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)
