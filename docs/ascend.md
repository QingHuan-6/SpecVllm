# 昇腾单卡参考后端

入口与 CUDA 版相同。设置 `backend="ascend"` 后，模型通过 TorchNPU 加载到当前进程可见的第一张卡。分页缓存沿用 `[物理页, 页内 token, KV 头, 头维度]`，块分配、前缀复用、调度、投机采样和 KV 提交复用同一套 Python 实现。参考 attention 使用 PyTorch 的分组批量矩阵乘和显式因果掩码。树分支先计算临时 KV，选路后写入提交的节点。JSON Schema 约束通过 CPU 上的 XGrammar 应用位图，计时包含这段数据搬运。

## 环境与验证

用服务器卡型、驱动和 CANN 版本选择兼容的 PyTorch 和 TorchNPU。安装这三项后，在同一环境中执行以下命令。Qwen3 使用本地目录，目标和草稿必须有相同词表和停止 token。[TorchNPU 安装说明](https://github.com/Ascend/pytorch) · [Qwen3 支持矩阵](https://docs.vllm.ai/projects/ascend/en/v0.18.0/user_guide/support_matrix/supported_models.html)

```bash
npu-smi info
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__); print(torch.npu.is_available(), torch.npu.device_count())'
pip install -e '.[structured]'

target="$HOME/huggingface/Qwen3-1.7B"
draft="$HOME/huggingface/Qwen3-0.6B"

python bench_decode.py --backend ascend --model "$target" \
  --model-dtype float16 --batch-sizes 1 --context-lengths 512 --output-tokens 32 \
  --max-num-batched-tokens 512 --max-kv-cache-blocks 16 --repetitions 3 --temperature 0

python bench_workloads.py --backend ascend --model "$target" \
  --output-tokens 64 --repetitions 3 --temperature 0 --constrained-json

python bench_workloads.py --backend ascend --model "$target" --draft-model "$draft" \
  --speculative-tokens 4 --adaptive-speculation --output-tokens 64 \
  --repetitions 3 --temperature 0 --constrained-json

python bench_online.py --backend ascend --model "$target" --policy slo \
  --request-rate 2 5 --request-count 24 --output-tokens 32 --long-input-tokens 512
```

在同一张卡上保存每组 JSONL、`npu-smi info` 和依赖版本。使用相同模型 revision、tokenizer、精度、输入、输出上限及采样参数跑 CUDA 对照。核对首 token、生成长度、greedy token ID 以及 JSON Schema 合法率，分别计算两端相对各自自回归基线的 TPOT 和吞吐。

## 验证覆盖与后端限制

当前开发机的 WSL 中没有 TorchNPU、`npu-smi` 或可见的 `/dev/davinci0`。CPU 对照覆盖了分块 prefill、跨页验证、树掩码和路径提交。端到端测试从一个小型 Qwen3 检查点加载权重，经正常 LLM 入口完成投机生成，10 个 greedy 输出与 Transformers 一致。真机测量需要可用的昇腾卡与匹配环境。参考模式使用单卡和未压缩 KV。

取得真机后，先和参考路径对照分页 attention、KV 写入和输入布局，再替换为对应卡型的 CANN 算子。稠密 Qwen3 的 W8A8、W4A16 与融合项按具体卡型、CANN 版本、检查点布局和算子支持分别验收。vLLM-Ascend 的 W4A16 量化设计还包含面向 MoE 专家层的实现，需要确认稠密投影支持。[vLLM-Ascend 后端](https://github.com/vllm-project/vllm-ascend) · [Ascend 量化设计文档](https://docs.vllm.ai/projects/ascend/en/main/developer_guide/Design_Documents/quantization.html)
