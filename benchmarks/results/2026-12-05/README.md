# 本机 CUDA 实验汇总

设备为 RTX 5070 Ti Laptop，显存 12,227 MiB。表格由原始 JSONL 生成，复现步骤和结论分别见 [CUDA 复现](../../../docs/cuda-repro.md) 与 [实验报告](../../../docs/cuda-report.md)。

| 表 | 内容 |
|---|---|
| [decode.csv](decode.csv) | 固定批次的 TTFT、TPOT、吞吐、有效显存，以及跳过的容量组合。 |
| [workloads.csv](workloads.csv) | 对话、代码、JSON 分组的 TPOT、提案接受率和每轮提交长度。 |
| [online.csv](online.csv) | 三种随机种子的试验中位数，包括达标吞吐与 P99 指标。 |
| [verification.csv](verification.csv) | 相同历史的 KL 均值、最大值、超阈值位置和 greedy 一致性。 |
| [json-validity.csv](json-validity.csv) | 逐条检查 JSON 语法和 Schema 约束。 |
| [mmlu.csv](mmlu.csv) | 固定测试集子集上的配对准确率与置信区间。 |
| [retrieval.csv](retrieval.csv) | 长文本中完整编号的检出数和仅返回编号的样本数。 |

TPOT 和 TTFT 的单位为毫秒。显存以 MiB 表示。在线表的三次重复使用相同到达率和不同固定种子。CUDA 性能计数器在 WSL 上返回 `ERR_NVGPUCTRPERM`，显存流量在报告中按模型载荷估算。昇腾真机结果另待验证。
