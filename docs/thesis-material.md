# 毕业论文写作材料

## 题目

轻量大模型推理引擎中的投机解码与缓存优化研究

## 中文摘要草稿

大语言模型逐 token 自回归生成时，每一步都要访问权重和历史 KV 缓存。小批次下，CUDA kernel 提交和采样同步也会拉长输出间隔。本设计基于 nano-vLLM 实现固定长度、自适应和历史 n-gram 投机解码，支持多分支验证与 JSON Schema 约束，并将候选验证、分页缓存预留和回滚接入统一调度。CUDA 端实现低比特 KV、页级稀疏选择、权重量化和注意力子图融合，在一张 12 GB RTX 5070 Ti Laptop 上对延迟、达标吞吐、显存与输出质量进行消融。Qwen3-1.7B 用 FP32 输出 logits 时，828 个同前缀验证位置的最大 KL 散度为 0.00665。Qwen3-4B AWQ 在同一 2K 负载下降低峰值显存 56.7%，配对 MMLU 子集准确率下降 2.41 个百分点。AWQ 与 YaRN 的组合在该设备上完成 40,960 token 生成实验。实验也显示低比特缓存、激进调度和部分融合形状可能增加延迟或损失质量。单独报告各项优化与同机基线之差，可以定位收益及其适用条件。

用相同融合配置对照时，4B 目标与 0.6B 草稿在 k=8 下使代码和 JSON 样本的 TPOT 分别获得 1.75× 和 2.37× 加速。在每秒 25 个请求的在线负载下，混合批结合短请求优先使达标吞吐提高 1.63×，同时将 P99 TPOT 降低约 41%。这些结果受实验输入、模型比例与显存约束影响。昇腾部分已完成后端实现与 CPU 对照，真机数据仍待补充。

**关键词**　大型语言模型，投机解码，分页 KV 缓存，推理调度，低比特量化

## English abstract draft

Autoregressive large language model generation repeatedly accesses weights and the history of keys and values. At small batch sizes, kernel dispatch and sampling synchronization also affect output latency. This project extends nano-vLLM with fixed-length and adaptive draft proposals, historical n-gram proposals, tree verification, and JSON Schema constraints. It integrates candidate verification and rollback with paged KV management and deadline-aware scheduling. CUDA experiments on a 12 GB RTX 5070 Ti Laptop compare latency, SLO-compliant throughput, memory use, and output quality. For Qwen3-1.7B, FP32 output logits yielded a maximum KL divergence of 0.00665 across 828 matched-prefix verification positions. On a matched 2K workload, Qwen3-4B AWQ reduced peak allocated memory by 56.7%, with a 2.41 percentage-point decline on a paired MMLU subset. The AWQ and YaRN configuration also completed generation at a total context of 40,960 tokens. The ablations expose trade-offs across sparse KV selection, cache precision, batching, and numerical fidelity.

## 章节组织

| 章节 | 可直接使用的材料 | 主要证据 |
|---|---|---|
| 1 绪论 | 描述 decode 串行、权重与 KV 访存、短批发射开销和输出服务目标。 | 任务书及 `plan.md` 中的验收表。 |
| 2 相关技术 | 解释 prefill、decode、CUDA Graph、PagedAttention、拒绝采样、AWQ 和页相关度。 | 原论文、维护者文档与已选高星仓库。 |
| 3 投机解码与调度设计 | 固定候选、在线 k 控制、约束状态、树候选、页预留和提交、双截止时间与混合批。 | `speculative_decoder.py`、`speculative_tree.py`、`scheduler.py` 与 CPU/GPU 测试。 |
| 4 缓存和算子实现 | 说明 KV 格式、比例、注意力累加、Quest 页摘要、权重量化、RoPE/MLP 融合及 YaRN。 | `quantized_kv.py`、`sparse_kv.py`、`quantized_linear.py`、`int8_linear.py`、`fused.py`。 |
| 5 实验 | 先固定原版和模型，再按组件逐项消融。展示分布、服务质量、显存、检索、精度和内核时间。 | `cuda-report.md`、配对汇总 CSV、PNG/SVG 和原始 JSONL。 |
| 6 可移植性与讨论 | 汇总设备层、分页布局、公用调度与采样。说明可用卡型、CANN 路径和已取得的实机证据。 | `ascend-reference` 的 `docs/ascend.md`。 |
| 7 总结 | 按任务书逐条给出通过、未达目标和待真机验证的结果。 | 同一模型、负载、测量口径下的对应数据。 |

## 方法图

```mermaid
flowchart LR
    A[请求进入等待队列] --> B[分块 prefill 和分页 KV]
    B --> C[双截止时间调度选择 decode 批次]
    C --> D{本轮启用投机}
    D -->|启用| E[草稿模型或历史 n-gram 提案]
    D -->|关闭| F[目标模型生成一个 token]
    E --> G[目标模型线性或树式验证]
    G --> H[采样校正并提交通过的前缀]
    H --> I[回收未提交缓存页]
    F --> J[更新输出时间与请求状态]
    I --> J
    J -->|请求继续| C
    J -->|达到停止条件| K[返回结果]
```

## 结果图建议与图注

- **在线负载图**。横轴是计划到达率，左图显示同时满足 TTFT 和 TPOT 的请求吞吐，右图显示 P99 TPOT。每个点聚合三个种子。固定阈值为 TTFT 500 ms 和 TPOT 50 ms。
- **32K 缓存图**。用同一模型、相同页数报告 KV 池与 TPOT，在同图给出十题编号检索的通过比例。试验只评价这一类检索能力。
- **分布对照表**。报告样本数、KL 均值与最大值、greedy 一致率，保留 BF16/FP32 logits 和 INT8 KV 行。引用拒绝采样定理时写明同一目标分布和同一约束是前提。
- **40K 实验表**。把容量测试、完整编号检索和指令格式遵循分开。记录总上下文、输入、输出预算、运行峰值和实际符合格式的答案数。

## 基础参考文献

- Yaniv Leviathan、Matan Kalman 和 Yossi Matias，*Fast Inference from Transformers via Speculative Decoding*，ICML 2023。[论文](https://proceedings.mlr.press/v202/leviathan23a.html)
- Woosuk Kwon 等，*Efficient Memory Management for Large Language Model Serving with PagedAttention*，SOSP 2023。[论文](https://doi.org/10.1145/3600006.3613165)
- Amey Agrawal 等，*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*，OSDI 2024。[论文](https://www.usenix.org/conference/osdi24/presentation/agrawal)
- Ji Lin 等，*AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*。[论文](https://arxiv.org/abs/2306.00978)
- Jiaming Tang 等，*Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*，ICML 2024。[论文](https://proceedings.mlr.press/v235/tang24l.html)
- Bowen Peng 等，*YaRN: Efficient Context Window Extension of Large Language Models*。[论文](https://arxiv.org/abs/2309.00071)
