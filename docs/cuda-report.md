# SpecVllm CUDA 实验报告

## 设备、模型与计量

实测设备是 RTX 5070 Ti Laptop，`nvidia-smi` 可见 12,227 MiB 显存，运行环境为 WSL2、PyTorch 2.14.0+cu130、Triton 3.8.0、Transformers 5.22.2。正式实验使用从 FlashAttention 2.8.3.post2 源码编译的 SM120 内核。为匹配该版本的 PyTorch，编译使用 C++20 与 CUDA 13.5 工具链。原版基线固定在 `bb823b3`，测量入口固定在 `ad36f55`。早期 vLLM 兼容内核的预实验仅用于定位问题。 [Nano-vLLM 基线源码](https://github.com/GeeeekExplorer/nano-vllm/commit/bb823b3e06983d71485a8e1f23715ebd87d98ef8) · [FlashAttention 源码](https://github.com/Dao-AILab/flash-attention)

主线模型是 Qwen3-1.7B 目标和 Qwen3-0.6B 草稿。目标模型固定在 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。Qwen3-4B 用于较大目标、权重量化和 40K 的补充实验。稠密 4B revision 为 `1cfa9a7208912126459214e8b04321603b3df60c`，官方 AWQ revision 为 `74d4bd2bd4bff9cafc9345221320bffb08b406a3`。[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) · [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) · [Qwen3-4B-AWQ](https://huggingface.co/Qwen/Qwen3-4B-AWQ)

TTFT 从请求到达到第一个输出计算。TPOT 是首末输出的时间差除以生成 token 数减一。在线实验还记录实际输出事件之间的间隔。一次投机可以同时提交多个 token，所以 TPOT 与输出间隔各自保留。显存统计包括权重、分页池和运行峰值，显存降幅按相同工作量和相同预分配页数计算。合成 E2E benchmark 的上下文长度包括输入和输出。

## CUDA 基线与剖析

原版 Qwen3-1.7B 在 batch 1、2K 上下文下，eager TPOT 中位数 25.62 ms/token，CUDA Graph 为 8.63 ms/token。8K CUDA Graph 为 10.25 ms/token。batch 16 × 8K 超过测试窗口内的可分配容量。批次、上下文和图开关的原始记录包含三轮重复。

在开发版相同模型的单请求、2,048 输入 token 观测点，CUDA Events 与 PyTorch Profiler 分别测量设备区间和 kernel 时长。eager 和 Graph 的 host step 中位数为 21.73 和 8.90 ms。Graph 采集的 16 步中，按 kernel 名归类的 linear 累计 117.91 ms，attention 累计 12.58 ms。可见权重线性投影是该形状的主要设备开销。CUDA Events 的整个 step 包含排队和提交间隙。Profiler 统计时间只用于该轮归因。

`bench_profile.py` 额外实测显存复制和 BF16 GEMM 的参考速度。模型估算为 `线性 FLOPs≈2 × batch × 矩阵权重数`，`注意力 FLOPs≈4 × batch × 层数 × 查询头数 × head_dim × 历史长度`。KV 的最低有效读取量为 `2 × 层数 × KV 头数 × head_dim × 历史长度 × 元素字节数`。本机已安装 Nsight Compute 2026.1.1，采集分页 attention 的物理 DRAM 流量时，WSL 驱动返回 `ERR_NVGPUCTRPERM`。报告中的 roofline 使用活动轨迹、有效载荷估算和参考实测速率，硬件计数需要 Windows 主机授权。[NVIDIA Roofline 指南](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) · [WSL 性能计数器要求](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html)

在 2K 观测点，Graph 同一轮测得 D2D copy 参考速度 599.79 GB/s，BF16 GEMM 参考速度 65.16 TFLOP/s。估算每步读取 3,441 MB 矩阵与 235 MB KV，计算量约 3.91 GFLOP。将模型流量与经验速度组合，得到内存项 6.13 ms、计算项 0.060 ms。经验带宽与权重流量模型给出延迟量级，profile 中按名称归类的 linear 时长进一步支持权重访问在短批 decode 中占主导的判断。

## 投机解码与分布检验

固定草稿时，0.6B 逐 token 提案，1.7B 一次前向验证多个位置。随机采样的接受概率为 `min(1,p/q)`。首次拒绝时对目标与草稿概率的正残差采样。接受完全部候选时，目标额外采样一个 token。自适应策略按请求批次和上下文区间估计投机轮次的单位 token 成本，接受率较低时选择 k=0，并通过周期试探恢复。分页管理器只注册已提交的前缀，拒绝的候选页可回收。n-gram 从已提交历史查候选。多分支树按显式祖先掩码验证，进入下一轮的 KV 只来自选中的分支。[投机采样](https://proceedings.mlr.press/v202/leviathan23a.html) · [SpecInfer](https://arxiv.org/abs/2305.09781)

XGrammar 让普通生成和投机路径使用同一 Schema。约束前向只修改分支状态。正式 1.7B 工作负载中，自回归、四种固定长度、自适应、n-gram 和树式验证各有 12/12 个输出通过独立 JSON Schema 检验，共 96 个。纳入 4B、轻量化草稿和融合对照后，共 240/240 个输出通过独立检验。逐条记录见 `json-validity.csv`。该统计检查 JSON 语法与字段约束。

分布检验采用对话、代码和 JSON 的固定样例，用目标模型生成的 token 作为已知后续，再对相同历史比较逐步 decode 与 qlen 2、3、5、9 的验证 logits。两路径先用相同 prefill 和逐 token 运行重建已验证历史。温度固定 0.6。下表每组含 828 个位置。

| KV 与 logits | KL 均值 | KL 最大值 | greedy 一致 |
|---|---:|---:|---:|
| BF16 KV、模型 dtype 写出 logits | 0.000649 | 0.021882 | 828 / 828 |
| BF16 KV、FP32 logits 写出 | 0.000126 | 0.006651 | 828 / 828 |
| INT8 KV、模型 dtype 写出 logits | 0.000906 | 0.085570 | 826 / 828 |

FP32 方案在本次样本内每个位置的 KL 都小于 0.01。实验比较的是有限前缀上的数值误差。INT8 行比较的是同一 INT8 后端的自回归和投机验证，因此需另看低比特 KV 相对 BF16 的任务结果。

正式 CUDA Graph 工作负载每个类型四个提示、各重复三次，温度 0.6，最多 96 个输出 token。下表的 JSON 启用 Schema，所有配置用 FP32 logits。数字为 TPOT 中位数，单位 ms/token。

| Qwen3-1.7B 方案 | 对话 | 代码补全 | JSON |
|---|---:|---:|---:|
| 自回归 | 9.89 | 10.00 | 9.92 |
| 0.6B 固定 k=1 | 26.08 | 29.09 | 31.76 |
| 0.6B 固定 k=2 | 16.74 | 18.37 | 19.49 |
| 0.6B 固定 k=4 | 13.09 | 12.46 | 15.20 |
| 0.6B 固定 k=8 | 16.80 | 12.05 | 9.68 |
| 0.6B 自适应 | 12.06 | 11.13 | 11.50 |
| n-gram | 9.60 | 9.12 | 9.60 |
| 多分支 n-gram 树 | 11.58 | 12.85 | 14.84 |

在这批输入上，表中代码补全的最高加速约 1.10×，JSON 约 1.03×，对话约 1.03×。固定 k=8 的 JSON 平均每轮验证提交 7.63 token，草稿与验证开销抵消了大部分收益。部分双模型运行触发了 TorchDynamo 的形状重编译上限。单独启用 W8A8 草稿后，1.7B 的 k=4 三种负载都变慢。组合启用目标与草稿的融合、将形状重编译上限从 8 提到 48，并用 W8A8 草稿做 k=8 时，代码从配对基线的 9.76 ms 降至 8.30 ms，约 **1.18×**。同一组合的对话从 9.74 上升至 13.99 ms，JSON 从 9.95 降至 9.48 ms。组合结果保留在独立实验行。

用相同负载把目标换为稠密 Qwen3-4B，继续使用 0.6B 草稿。固定 k=4 时，对话、代码及 JSON 的 TPOT 中位数为 18.55、16.76 和 17.29 ms/token，各自的自回归对照为 22.49、22.74 和 22.93 ms/token。自适应 JSON 降到 16.11 ms/token，约 **1.42×**。代码最高约 **1.36×**，对话最高约 **1.21×**。4B 自适应 JSON 达到了这组结构化样本的 1.4× 指标。

本机 12 GB 显卡上，1.7B + 0.6B 在 k=4 与 k=8 的短请求矩阵中，PyTorch 监测到的峰值分别为 7,485 MiB 和 7,494 MiB。4B BF16 + 0.6B 在短负载、目标与草稿各限 12 页的配置中，k=4 峰值为 9,897 MiB。4B 更长的上下文按单独的量化容量实验验收。

4B 的配对复测同时启用 Q/K、KV 写入和 MLP 融合，并将两组 TorchDynamo 重编译上限设为 48。启用 0.6B 固定 k=4 后，对话从 20.43 降至 12.77 ms/token，代码从 17.15 降至 11.26，JSON 从 17.87 降至 11.41。相应加速为 **1.60×、1.52× 和 1.57×**。代码与 JSON 的点估计均达到 1.4×，本组结果来自每类四个固定提示、各三次重复。

保持相同融合配置和测试输入，把固定草稿改为 k=8 后，对话、代码和 JSON 的 TPOT 分别为 **15.96、9.80 和 7.55 ms/token**，相对同一自回归对照加速 **1.28×、1.75× 和 2.37×**。对话在已测配置里以 k=4 更快，代码和 JSON 以 k=8 更快。1.8× 的单请求指标在这组 JSON 样本中达到，对话与本组代码样本的最佳结果仍低于 1.8×。

## KV 页压缩与稀疏

每个 token、每个 KV 头分别写入比例。INT4 两个值写入一个字节。Triton 解码按页读取压缩值，在 kernel 内解量化并用 FP32 做 softmax 累加。分块 prefill 将分段历史 KV 解量化给 FlashAttention varlen。下表是 Qwen3-1.7B 单请求、32K、固定 128 页的三轮中位数。检索是合成档案中的单条六位编号，五个位置各两题，以完整编号是否出现在回答中评分。[KIVI](https://proceedings.mlr.press/v235/liu24bz.html) · [RULER](https://arxiv.org/abs/2404.06654)

| KV | 预留池 MiB | 运行峰值 MiB | TPOT ms/token | 检索通过 |
|---|---:|---:|---:|---:|
| BF16 | 3,584 | 7,062 | 13.04 | 10 / 10 |
| INT8 | 1,848 | 5,658 | 20.05 | 10 / 10 |
| FP8 E4M3FN | 1,848 | 5,658 | 18.35 | 10 / 10 |
| INT4 | 952 | 4,794 | 32.83 | 0 / 10 |

低比特 KV 的容量收益明确。当前 INT4 量化轴与内核在这组长文实验的输出质量和延迟都较差，只作为参考消融。稀疏方案保留首块和尾块。固定窗口直接保留近期页。Quest 变体额外维护每个物理页的 K 最小值和最大值，在线按查询页分数选择其余页。32K 下 16 页覆盖约 12.5% 的 KV 主体字节，另需读取 Quest 页统计。此处是逻辑读取估算，4K 有效页也可能在其他内存层次命中。[Quest](https://proceedings.mlr.press/v235/tang24l.html)

INT8 的并行分段数从 4 增到 32 后，32K 调参实验的 TPOT 从 25.61 降至 12.00 ms/token。使用独立种子 73 和相同的 128 页预算再配对，BF16 为 **12.93 ms/token、3,584 MiB KV 池**，32 分段 INT8 为 **11.97 ms/token、1,848 MiB KV 池**。本次配对的 TPOT 降低约 **7.5%**，缓存池减少 **48.4%**。最初的 4 分段延迟保留在上表，便于查看内核调参的影响。

| 32K 稀疏配置 | TPOT ms/token | 六位编号检索 |
|---|---:|---:|
| 稠密对照 | 13.50 | 10 / 10 |
| 固定窗口 16 页 | 9.49 | 2 / 10 |
| Quest 16 页 | 8.60 | 10 / 10 |
| Quest 32 页 | 9.39 | 10 / 10 |

## 权重量化、融合与 40K

W4A16 加载 AWQ GEMM 格式，用 vLLM 的 Triton 内核在小批 decode 内解包，较大 prefill 可直接复用反量化后的 FP16 矩阵乘。W8A8 将权重按输出通道量化，运行时逐 token 量化激活，用 Triton INT8 矩阵乘和 INT32 累加，再恢复为模型 dtype。输入 embedding 和输出 head 保持 16 位。[AWQ 论文](https://arxiv.org/abs/2306.00978) · [vLLM AWQ 内核](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/awq_triton.py)

| Qwen3-4B 同负载，batch 1 × 2K | 权重 MiB | 运行峰值 MiB | TPOT ms/token | 五样例 MMLU |
|---|---:|---:|---:|---:|
| 稠密 FP16 | 7,672 | 9,045 | 18.32 | 348 / 456 |
| 本地 AWQ（W4A16） | 2,542 | 3,913 | 13.92 | 337 / 456 |
| 本地 AWQ + INT8 KV | 2,542 | 3,355 | 14.68 | — |
| 官方 AWQ 复核 | 2,542 | — | — | 337 / 456 |
| AWQ，4 层恢复 FP16 | 3,112 | 4,519 | 13.94 | 335 / 456 |
| W8A8 | — | — | — | 344 / 456 |

W4A16 的同载峰值降低 **56.7%**，叠加 INT8 KV 时降低 **62.9%**。MMLU 从 76.32% 到 73.90%，变化是 **−2.41 个百分点**，相对损失 **3.16%**。固定种子每主题八题，估计的配对 95% 区间为 −5.35 到 +0.53 个百分点。当前点估计超过任务书的精度损失限额。本地和官方 AWQ 权重文件的 SHA-256 均为 `a7043493ebd993f5fea18794ad7b5b3e064a52023f392a7fcce7ce0984c341f0`，两次结果是同一份权重的复跑。[MMLU 原项目](https://github.com/hendrycks/test) · [固定测试集 revision](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe/all)

混合精度实验尝试恢复四层到 FP16。初版只恢复投影，两个层组合在独立 validation 上均明显下降。读取检查点发现 AWQ 把激活缩放折进归一化参数，第 35 层 post-attention RMSNorm 的权重相对差异中位数约 117%。改为恢复整层后，在 228 条 validation 样例中，第 0、1、34、35 层组合答对 167 题，原 AWQ 为 165 题，均匀选层组合为 164 题。验证集上胜出的组合在 456 条 test 样例中答对 335 题，原 AWQ 为 337 题。峰值约降低 50.0%，测试集精度仍超过允许损失。

Qwen3-1.7B 的 Q/K RMSNorm + RoPE 合并为一条 Triton 路径，可同时写入 K/V 页。MLP 手写 SiLU 乘法内核与原版 TorchInductor 对照。2K 的单请求实验，Q/K 融合 TPOT 8.06 ms，对照 9.00 ms。4 并发时相同开关的 TPOT 是 13.92 ms，对照 13.27 ms。性能受 batch 和缓存布局影响，保持为可独立开启的实验配置。完整融合的 2K trace 中，累计设备 kernel 记录为 4,800 条，对照为 6,592 条，包含采样和内存操作。

Qwen3-4B AWQ + 静态 YaRN 在本机通过三轮 40,192 输入 + 768 输出的容量实验。运行峰值 8,523 MiB，TPOT 中位数 24.54 ms/token。YaRN 旋转系数与 Transformers 对照至位置 40,959。在 40,944 输入 token 的编号检索中，16 个输出 token 时只找到 1/10 个完整编号。用同样输入和 32 个输出 token 上限复测，本地与官方路径各找到 10/10 个完整编号，回答恰好只有编号的各为 1/10。[Qwen3-4B 长上下文说明](https://huggingface.co/Qwen/Qwen3-4B#processing-long-texts)

## 双 SLO 调度

在线负载每次回放 96 个请求，采用 3 个固定随机种子，设置 TTFT ≤ 500 ms、TPOT ≤ 50 ms，以计划到达时间测量排队。双 SLO 路径跟踪首 token 和下一次输出的截止时间，按估计工作量裁剪 prefill chunk，临近 KV 边界的运行请求保留一页。显存不足时以可释放页与重算开销选择抢占对象。结果给出同时达标请求的速率、P99 TTFT、P99 TPOT、P99 输出间隔及重算计数。

| 25 请求/秒，三种种子中位数 | 达标请求/秒 | P99 TPOT ms | P99 输出间隔 ms |
|---|---:|---:|---:|
| prefill 优先 | 2.92 | 74.47 | 2,185.56 |
| decode 优先 | 0.03 | 9.21 | 9.59 |
| 双 SLO | 0.09 | 82.10 | 158.01 |
| 自适应投机 | 1.59 | 41.70 | 339.83 |
| 双 SLO + 自适应 | 0.19 | 44.65 | 279.93 |
| 混合批 | 0.59 | 27.74 | 46.04 |
| 混合批，短 prefill 优先与老化 | 4.77 | 43.91 | 46.28 |

原始双 SLO 缩短了长输出间隔，P99 TPOT 比基线高约 10.2%。混合批把两个阶段放进一次 varlen 前向，降低了 P99 TPOT 和输出间隔。短 prefill 方案优先处理仍可能按时完成且剩余工作量小的请求，每八个 prefill 批次按最早截止时间推进一次，给较早到达的长请求留出处理机会。25 请求/秒下，达标吞吐提升至 **1.63×**，P99 TPOT 降低约 **41%**。同负载的 P99 TTFT 为 **8.19 秒**。短请求优先提高了达标请求数，较长请求的排队仍是有效吞吐的主要限制，距离 2× 还有差距。[Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) · [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

## 复现入口

`bench_decode.py` 测固定 batch、上下文、缓存和融合开关。`bench_workloads.py` 测对话、代码和结构化 JSON。`bench_online.py` 重放带准确到达时间的请求。`bench_verify_logits.py` 比较同历史的投机验证和逐 token 分布。`bench_retrieval.py` 测合成档案位置及输出预算。`bench_mmlu.py` 使用固定的 Parquet 测试集与 dev 集。`bench_profile.py` 同时保存概要和可打开的 Chrome Trace。

```bash
python -m unittest discover -s tests -v
python benchmarks/summarize_cuda.py /path/to/experiments /path/to/summary
python benchmarks/plot_cuda.py /path/to/summary /path/to/figures
```

## 验收对照

| 任务书指标 | 已取得的证据 |
|---|---|
| 单请求加速 ≥1.8× | 4B 固定 k=8 的 JSON 样本达到 2.37×。4B 对话和代码最佳分别为 1.60×、1.75×，1.7B 本组样本未达 1.8×。 |
| 代码、结构化输出加速 ≥1.4× | 4B 固定 k=8 在本组样本上分别达到 1.75×、2.37×。1.7B 的结果低于阈值。 |
| KL <0.01 | BF16 KV、FP32 logits 在 828 个验证位置的最大 KL 是 0.00665。 |
| 固定 SLO 下吞吐 ≥2×，P99 TPOT 退化 ≤10% | 25 请求/秒下达标吞吐为 1.63×，P99 TPOT 降低约 41%。 |
| W4 峰值显存降低 ≥50%，精度损失 ≤1% | AWQ 同负载峰值降低 56.7%，MMLU 下降 2.41 个百分点。混合精度验证仍超过精度损失限额。 |
| 超过 32K | 4B AWQ + YaRN 完成 40,960 token 生成和独立的合成编号检索。 |
| 昇腾真机与物理 DRAM 流量 | 昇腾参考实现已做 CPU 对照，待可访问的真机。CUDA 驱动在 WSL 返回 `ERR_NVGPUCTRPERM`，物理流量待授权。 |
