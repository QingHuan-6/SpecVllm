# nano-vLLM 解码加速毕业设计实施计划

建议题目为《基于 nano-vLLM 的自适应投机解码与推理引擎优化研究》。本项目以完成任务书规定的推理工程目标为导向，优先复用成熟算法和算子，在同一引擎内完成集成、正确性验证和可复现实验。论文围绕三个问题展开：何时值得投机，长上下文如何改变解码瓶颈，以及固定延迟约束下能处理多少请求。

- **任务依据**：《推理引擎中的解码加速优化研究》设计任务书 ENGINE-DECODE-2026-03，V1.0，2026-10-31。已与导师确认，任务书各研究内容及交付物均在项目范围内。本计划按项目调整采用 NVIDIA CUDA 与华为昇腾 NPU 作为双后端，其他性能目标沿用任务书。
- **源码基线**：[GeeeekExplorer/nano-vllm `bb823b3`](https://github.com/GeeeekExplorer/nano-vllm/commit/bb823b3e06983d71485a8e1f23715ebd87d98ef8)。原版已支持分页 KV、前缀缓存、分块 prefill 和 CUDA Graph。调度采用 prefill 优先，decode 每条序列每步推进一个 token。
- **代码仓库**：[QingHuan-6/SpecVllm](https://github.com/QingHuan-6/SpecVllm)。保留上游历史和 MIT 许可。各优化通过显式配置启用，以便回归和逐项消融。
- **完成口径**：主体形成端到端可运行版本。扩展项继续完成任务书指定的能力、至少一项实测和对应报告。任务书的性能目标作为验收线，实测逐项登记达标或差距。以下周次为初始排期。
- **实施顺序**：先在 NVIDIA CUDA 上从上游基线做到可复现的优化版，冻结接口、测试和实验基线。通过 CUDA 阶段验收后，再启动华为昇腾 NPU 的环境适配、移植和实测。

## 一、主体实现

### 1. 固定基线与刻画瓶颈

1. 在单卡 CUDA 上固定依赖、模型 revision、数据和随机种子。先跑通 Qwen3-0.6B、`example.py` 和 `bench.py`，再分别记录 CUDA Graph 与 eager 基线。本机为 RTX 5070 Ti Laptop（约 12 GiB），优先用 WSL2 Ubuntu。若 FlashAttention 或 profiler 在本机环境受限，在 Linux CUDA 机器上补齐相同配置的验证。
2. 从 `nanovllm/engine/llm_engine.py` 的 `add_request()` 和 `step()` 采集请求到达、入队、首 token、每次输出提交和结束时间。记录每步 prefill/decode 类型、实际 batch、上下文、缓存命中、抢占和有效输出 token 数。在线压测按预定时间注入请求，并保留到达与实际提交时间，避免队列阻塞掩盖过载。
3. 用 CUDA Events 计 GPU 阶段时间，结合 Nsight Systems/Compute 或可用计数器分别归因 CPU 调度、kernel launch、权重 GEMM、KV attention 和采样同步。计时热身后重复至少三次，聚合统计。对具备计数器的代表性点做 roofline，使用 `max(FLOPs / 峰值算力, DRAM 字节 / 峰值带宽)` 作为理想下界，与实际耗时分开报告。KV 最低读取量按 `2 × 层数 × KV 头数 × head_dim × 上下文 token 数 × 元素字节数` 估算，与实际 DRAM 流量区分。
4. 先测 batch `{1, 4, 16}` × 上下文 `{512, 2K, 8K}`，加入 CUDA Graph 开关。量化阶段补 BF16/FP16、W4A16、W8A8 和 KV 位宽，长上下文阶段补 16K、32K 及以上。记录无法运行的配置和原因。

### 2. 固定长度投机解码与正确性

1. 先实现单请求草稿链。用 Qwen3-0.6B 草稿和 Qwen3-1.7B 目标模型做起点，核对词表、token ID、EOS 和提示模板。显存允许时加入 4B 目标模型对照。
2. 在 `model_runner.py` 增加一次验证多个位置的入口，在 `layers/embed_head.py` 显式选择验证所需的多个 logits。使用小序列对照逐 token 前向，检查 causal mask、位置编码和 logits 偏移。目标与草稿模型各自维护 KV。
3. 在 `sequence.py` 和 `block_manager.py` 区分已提交、已写 KV 与暂存候选。验证前预留块，提交时更新长度、哈希和引用，拒绝时丢弃候选 KV 并让两侧都恢复到正确前缀。仅将已确认的块加入前缀缓存。试验覆盖首次拒绝、全部接受、跨块、EOS、输出上限、抢占和显存不足。
4. 先增加显式 greedy 测试入口并逐 token 对齐。随机模式复用原版的温度分布。按目标分布 `p` 与实际草稿分布 `q` 的比率接受，拒绝时从归一化后的 `(p-q)_+` 采样，整段接受时从目标分布采样一个后续 token，受 EOS 和长度限制。用小词表精确概率测试与重复采样确认校正，再将实际模型接入压测。
5. 实现多请求验证批次和逐序列提交。先使用 eager 验证正确性，再对验证形状做分桶，测定是否值得加 CUDA Graph。所有数据保留对生产基线的对照。同一运行模式下的额外对照用于解释图捕获和执行路径自身带来的差异。

### 3. 自适应草稿长度与动态回退

1. 支持 `k ∈ {0, 1, 2, 4, 8}`，`k=0` 进入原版自回归执行路径。按 batch、上下文长度和后端实测草稿、目标验证、缓存提交和输出成本。记录各候选位置的尝试次数、接受次数和每轮实际提交 token 数。
2. 在线估计各位置的接受情况，并以 `预计整轮耗时 / 预计提交 token 数` 选 `k`。低接受率、高负载、剩余输出短、块不足或预计不能满足延迟预算时允许回退。使用短窗口和平滑切换，安排低频探测使回退后的策略能在负载恢复时重新启用投机。
3. 对比 `k=0`、各固定 `k`、只看接受率的自适应和成本感知自适应。报告稳态收益和对话、代码、JSON 相互切换时的恢复时间。采用现有方法作为工程参考，毕业论文以实现、对照和失败场景分析为主要贡献。[投机采样原论文](https://proceedings.mlr.press/v202/leviathan23a.html) · [TableTune](https://arxiv.org/abs/2610.38968)

### 4. 双 SLO 调度

1. 在 `scheduler.py` 先实现 decode 优先对照，再实现双 SLO 策略。等待队列以到达时间加 TTFT 预算形成首 token 截止时间。运行队列使用下一次输出截止时间作为调度近似。用实测的 prefill chunk 和 decode 批次耗时估计余量，选择优先级与 token budget，并用老化机制保护长等待请求。
2. 给运行序列保留必要的 KV 余量。显存压力下根据可释放块、重算成本和请求余量选择抢占对象，记录抢占次数和重算 token。首版沿用单步 prefill/decode 分离路径。如果剖析表明阶段切换开销显著，再接入混合批作为调度消融。
3. 评估原版 prefill 优先、decode 优先、双 SLO、自适应投机，以及双 SLO + 自适应投机。调度策略先在 `k=0` 下验收，再联调批量验证与回退。请求级 SLO 以实际 TTFT 和 TPOT 评定，连续输出间隔另行统计。[Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) · [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

## 二、扩展实现

| 模块 | 实现路线 | 交付证据 |
| --- | --- | --- |
| 多候选树式验证 | 将草稿候选组织为有深度和宽度上限的 token 树。为节点生成祖先可见 mask 与深度位置编码，先用显式 mask 的参考 attention 验证，再按剖析结果接优化算子。先完成 greedy 树验证，随机模式采用已有树采样方案并验证分布后启用。回收未提交分支的 KV。 | 逐路径对齐、分支回收测试，比较等预算的线性草稿与树式草稿的接受长度、验证时间和吞吐。[SpecInfer](https://arxiv.org/abs/2305.09781) |
| 结构化草稿生成 | 将 JSON Schema 或简化语法编译为可增量更新的状态和 token mask。草稿每步按约束后分布采样，验证使用实际 `q`。若服务启用约束输出，目标和自回归对照应用同一约束，拒绝后同步恢复语法状态。 | 对比无约束和受约束工作负载的接受率、TPOT、JSON 可解析率和 schema 通过率。分别注明各自的对照基线。 |
| 分页 attention 与低比特 KV | 复用现有分页 KV 和 block table，先做 FP16/BF16 与 INT8 KV 参考对比。将 scale 存入块元数据，在 attention 内按块解量化，保留高精度注意力累加，避免全量 KV 解压到显存。接着实现 FP8 与一种更低位宽 KV 配置，并复用布局、装载和测试。 | 报告有效 KV 字节、实际读量、解量化成本、峰值占用、不同上下文的 TPOT 与质量变化。覆盖分页边界、前缀缓存命中和抢占重算。 |
| 解码期 KV 稀疏 | 先实现保留近期窗口和固定起始位置的简单策略，再实现基于块相关度的选择。通过索引只读取选中块，观察筛选开销和实际字节变化。 | 在长上下文检索和常规负载上报告质量、召回、选择开销、读量和速度，绘制保留比例与质量的曲线。 |
| W4A16 与 W8A8 | 接入兼容的低比特 GEMM。W4A16 使用分组打包权重和 scale，执行中解量化并维持 16 位激活。W8A8 实现权重量化、逐 token 或逐行激活量化和缩放累加。先接 FFN 和 QKV 投影，再按访存贡献扩展覆盖率。 | 核对内核数值、存储和计算 dtype，测单算子及端到端的耗时、显存、精度、支持的上下文和 batch。[TorchAO 量化接口](https://docs.pytorch.org/ao/stable/api_reference/api_ref_quantization.html) |
| RMSNorm、RoPE 与 MLP 融合 | 根据数据依赖按子图做融合。注意力侧实测 Q/K RMSNorm + RoPE，并评估与 KV 写入融合。MLP 侧优化 RMSNorm 与可融合的投影准备阶段，以及 gate/SiLU/up 的激活子图。昇腾端优先复用 CANN 算子，缺少相应融合算子时在目标卡型验证 Ascend C 或 Triton-Ascend 实现。 | 对齐各组输出，记录 kernel 数、临时张量、设备内存流量和整体 TPOT，分别给出 CUDA 与昇腾测量。[Triton-Ascend](https://github.com/Ascend/triton-ascend) |
| CUDA 与昇腾 NPU | 将设备初始化、attention、KV 读写、低比特 linear、采样、计时和同步封装为后端接口。CUDA 使用原有 Triton、FlashAttention 和 CUDA Graph 路径。昇腾通过 TorchNPU 加载模型，先用 PyTorch NPU 算子跑通参考路径，再接入目标卡型支持的 CANN 分页 attention、KV 写入、W4A16/W8A8 和融合算子。逐项校验块布局、数据类型与量化格式，显式隔离原有的 `torch.cuda`、NCCL 初始化与 CUDA 专用依赖。调度和投机采样共用上层逻辑。 | 两端真机运行同一复现入口与可比模型和输入，验证模型加载、prefill、分页 decode、采样、投机验证和调度。报告各自同机基线、算子覆盖、回退路径与数据搬运开销。昇腾 W4A16 等算子能力按实际卡型和稠密 Qwen3 的实测确认。[TorchNPU](https://github.com/Ascend/pytorch) · [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) |

树验证、约束草稿、KV 优化和低比特算子先在 CUDA 上实现并实测。量化与稀疏会改变目标分布，分别对比各自的自回归版本和原始高精度版本。前者验证投机采样等价，后者衡量量化和稀疏的质量损失。

进入昇腾阶段后，确定卡型和显存，锁定驱动、固件、CANN、PyTorch 与 TorchNPU 的兼容版本。先建立单卡 eager 基线，再复用冻结的 CUDA 测试验证移植版本。使用 `torch.npu.Event` 计设备时间，用 `msprof` 采集算子与内存数据。沿用相同工作负载，按实际卡型建立带宽和算力上界。[TorchNPU](https://github.com/Ascend/pytorch) · [昇腾 msprof 指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1/devaids/Profiling/atlasprofiling_16_0010.html)

## 三、实验与验收

对话采用多轮提示，代码采用代码补全，JSON 采用带 schema 的工具调用。三类保留固定输入和公开可复现的来源或生成脚本。使用固定输出预算的性能集，以及保留 EOS 的质量集。在线压力测试用同一到达轨迹扫负载，并加一组突发混合流量。只执行模型推理和结果校验，工具调用文本按 schema 检查。报告输入长度、输出长度、基础模型、采样参数、硬件、运行版本、图捕获设置和前缀缓存条件。

| 验收项 | 任务书目标 | 复现与对照口径 |
| --- | --- | --- |
| 单请求解码速度 | 相对基线 ≥1.8×，代码和结构化输出 ≥1.4× | 相同目标模型、输入、采样规则和输出预算。以首 token 后提交的实际输出 tokens/s 计算，单独报告三类负载及完整请求时延。 |
| 输出等价 | 接受率校正后 KL < 0.01 | Greedy 对齐 token 序列。随机模式固定评估前缀与解码约束，用小词表精确分布验证算法，并在实际模型上测相同前缀的目标条件分布及采样校正，注明估计方法、样本量和置信区间。 |
| 系统吞吐和 P99 TPOT | 固定双 SLO 下系统吞吐 ≥2×，P99 TPOT 相对基线劣化 ≤10% | 在预实验后冻结绝对 TTFT/TPOT 阈值、达标率以及尾延迟对照负载。报告同一到达率下的 P99、可持续请求率、输出 tokens/s 和 goodput，绘制到达率与吞吐、达标率、尾延迟曲线。 |
| 4 bit 质量与显存 | 基准任务精度损失 ≤1%，显存占用降低 ≥50% | 固定非量化基线及模型 revision，使用同一评测集。精度同时给绝对百分点与相对变化。显存同时报告常驻权重、KV 实占、预留池及同工作量峰值，避免因预分配淹没差异。W4 单项和 W4 + KV 组合分别报告。 |
| 上下文 | 稳定支持 32K 以上 | 固定总长度口径，至少验证 32,768 token 以上的代表配置及多次连续生成，记录输入与输出各自长度、峰值显存、EOS、回收状态和 TPOT。依据模型的位置编码能力配置上下文，并为需要的配置落实足够内存。 |
| 可移植实现 | 按项目调整，CUDA 与昇腾 NPU 各至少一条完整路径 | 记录两端真机从模型加载到最终 token 的完整执行日志、自动验证结果和至少一组对话、代码、JSON 实验。用同精度模型对照 logits 误差和 greedy 输出，并报告各端相对同机基线的速度、低比特与融合算子的覆盖及性能。 |

TTFT 取请求到达至首次输出的时间。TPOT 取首末输出时间差除以首 token 之后的输出 token 数，单 token 请求单列。goodput 按每秒同时满足 TTFT 和 TPOT 的完成请求数统计。投机多 token 一次提交时保留实际提交时间，另报相邻输出事件间隔的 P99，识别平均 TPOT 掩盖的停顿。

实验按原版、自适应投机、双 SLO、二者组合和各量化配置逐项消融。不同设备分别计算相对各自基线的收益。

### 显存怎么算

本机是 RTX 5070 Ti Laptop，`nvidia-smi` 测得总显存 12,227 MiB（约 11.94 GiB），空闲显存随系统负载变化。表中 “8 / 12 / 16 / 24 / 32 / 48 GiB” 为单卡规格。BF16 权重按模型参数量乘 2 字节估算。BF16 KV 每 token 为 `2 × 层数 × KV 头数 × head_dim × 2 字节`，最前面的 2 对应 K 和 V。

| Qwen3 模型 | BF16 权重约占 | BF16 KV 每 token | 8K / 32K 单请求 BF16 KV |
| --- | ---: | ---: | ---: |
| 0.6B | 1.12 GiB | 112 KiB | 0.88 / 3.50 GiB |
| 1.7B | 3.17 GiB | 112 KiB | 0.88 / 3.50 GiB |
| 4B | 7.45 GiB | 144 KiB | 1.13 / 4.50 GiB |
| 8B（8.2B 参数） | 15.27 GiB | 144 KiB | 1.13 / 4.50 GiB |

表中上下文按输入与输出的总 token 数计算，实际显存还需给候选 token、分页块取整、模型加载峰值、prefill 临时张量、算子 workspace 与 CUDA Graph 预留空间。做容量估算时假定同时运行的请求都达到给定长度，且前缀没有共享。双模型的两套 KV 都要计入。0.6B 草稿的 KV 每 token 与 1.7B 目标相同，长上下文里它会占掉相当多的显存。[0.6B 配置](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json) · [1.7B 配置](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json) · [4B 配置](https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json) · [8B 配置](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json)

### 显存档位与投机实验

| 单卡显存 | 目标模型 ← 草稿 | 建议先跑的配置与容量判断 | 实验用途 |
| --- | --- | --- | --- |
| **8 GiB** | 0.6B ← 无草稿或 n-gram，1.7B ← 0.6B | 0.6B 在 batch 4 × 2K 的权重加 KV 约 **1.99 GiB**。双模型从 batch 1 × 2K 起步，约 **4.72 GiB**。 | 跑通 CUDA、自回归和 n-gram 验证。双模型只做短上下文的固定草稿与回滚正确性。 |
| **12 GiB，本机主线** | 1.7B ← 0.6B，另设 n-gram 对照 | batch 1 × 8K 约 **6.03 GiB**。多请求从 batch 4 × 4K 或 batch 8 × 2K 起步，两者均约 **7.78 GiB**。batch 16 先用 512 token。 | 全量跑对话、代码补全、JSON，做固定及自适应草稿、树式验证、结构化草稿、双 SLO 的核心实验。 |
| **12 GiB，本机补充** | 4B ← n-gram，4B ← 0.6B，1.7B ← 无草稿 | 4B + n-gram 在 batch 1 × 16K 约 **9.70 GiB**。4B + 0.6B 在 2K、4K、8K 依次约 **9.07 / 9.57 / 10.57 GiB**，先测 2K，4K 和 8K 视峰值扩展。32K 优先用 1.7B 单模型约 **6.67 GiB**，1.7B + 0.6B 约 **11.28 GiB**，留给运行时的空间不足。 | 4B 短上下文用来检查 0.6B 草稿相对目标更小时的加速潜力。1.7B 单模型跑 32K 稳定性、KV 量化与稀疏消融。4B W4A16 接通后再尝试长上下文 n-gram。 |
| **16 GiB** | 4B ← 0.6B | batch 2 × 8K 或 batch 4 × 4K 均约 **12.57 GiB**。双模型单请求 32K 已约 **16.57 GiB**。 | 做 4B 双模型的多请求、固定/自适应草稿和在线调度对照。 |
| **24 GiB** | 4B ← 0.6B，8B ← 0.6B | 4B 双模型 batch 1 × 32K 约 **16.57 GiB**。8B 双模型 batch 1 × 8K 约 **18.39 GiB**，batch 2 × 8K 约 **20.39 GiB**，先从 batch 1 验证峰值。 | 补充 4B 双模型长上下文、同卡高精度/量化对照，以及 8B 的短上下文投机性能。 |
| **32–48 GiB** | 8B ← 0.6B | 8B 双模型 batch 1 × 32K 约 **24.39 GiB**，可在 32 GiB 档验证。batch 2 × 32K 或 batch 4 × 16K 均约 **32.39 GiB**，安排在 48 GiB 档。 | 验证更大目标模型的投机收益，以及长上下文多请求下受 KV 带宽限制的情况。 |

以上数字是权重与有效 KV 的估算。12 GiB 卡初期留约 2 GiB 给运行时，先跑 eager、batch 1、最多 128 个输出 token，用分块 prefill 控制峰值，再逐步打开 CUDA Graph、增加并发和上下文。每个配置记录 GPU 可用显存、权重加载峰值、prefill 峰值、decode 峰值、缓存预留与实际使用量。现在的 `allocate_kv_cache()` 会按显存预算预分配池。双模型首版应共用设备初始化，统一扣除两份权重和运行时开销，再给目标与草稿分配各自的块池。可按每条请求的剩余 token 和 draft 上限控制准入。用保守的实际空闲显存验证表中的边界配置。

### 能跑与能加速分别验证

1. **不买新卡即可启动。** 在本机先做 **Qwen3-1.7B ← Qwen3-0.6B**，加上同目标模型的自回归和 n-gram 对照。从 batch 1、上下文 512/2K、输出 128 token 开始，固定草稿 `k ∈ {1, 2, 4, 8}`，跑通后扩到 8K、batch 4 × 4K 和 batch 8 × 2K。n-gram 从已有文本里找候选，只用一套模型和 KV。对话、代码、JSON 分开标记 n-gram 命中率、草稿接受率、平均提交长度和 TPOT。greedy 用于正确性对齐，随机性能/分布实验用同一采样配置和一致的 tokenizer、EOS、模板。[vLLM n-gram 说明](https://docs.vllm.ai/en/stable/features/speculative_decoding/n_gram/)
2. **先做加速可行性预实验。** 每种工作负载分别测目标模型普通 decode 的单步时间 `T_base`、投机整轮时间 `T_round`（含草稿生成、目标验证、采样与 KV 提交），以及平均提交 token 数 `E[M]`。在相同负载下估算加速比 `E[M] × T_base / T_round`。例如投机一轮耗时是普通一步的 1.6 倍，要达到 1.8× 就要平均提交至少 2.88 个 token。1.7B 目标较小，0.6B 草稿生成开销和上下文较长时的双 KV 读取都可能压低收益。先在同卡用 4B 短上下文交叉检查，再用 24 GiB 档的 8B 配置补充验证。系统 2× 目标另用固定 SLO 的到达率扫描验证。
3. **本机先完成 32K，再做超过 32K。** 32K 用 1.7B 单模型，示例为输入 32,000 + 输出 768。超过 32K 优先用 Qwen3-4B 的官方 YaRN 方案，示例为输入 40,192 + 输出 768。当前 nano-vLLM 的 RoPE 代码只读取频率基数，需接入并对照验证 YaRN 后再把该配置用于质量验收。40K 的 4B BF16 权重加 KV 约 **13.08 GiB**，安排在 24 GiB 卡做 BF16 对照。本机可用 W4A16 4B + n-gram 补测 40K，理想权重加 BF16 KV 约 **7.49 GiB**，另外计入量化元数据、保留的高精度层和运行时。0.6B 和 1.7B 默认按官方 32K 范围使用。[Qwen3-4B 长上下文说明](https://huggingface.co/Qwen/Qwen3-4B#processing-long-texts) · [Qwen3-0.6B 模型卡](https://huggingface.co/Qwen/Qwen3-0.6B) · [Qwen3-1.7B 模型卡](https://huggingface.co/Qwen/Qwen3-1.7B)
4. **显存降低 50% 有长度依赖。** 以 4B、32K 单请求为例，BF16 权重与 KV 粗算 **11.95 GiB**。理想 W4 权重加 BF16 KV 约 **6.36 GiB**，降幅约 **47%**。理想 W4 加 INT8 KV 约 **4.11 GiB**，降幅约 **66%**。最终在同一卡、同模型和相同工作负载下报告 W4 单项与 W4 + KV 组合的实际峰值、质量和速度。32K 下仅做 W4 的验收线需要结合实测解释，性能和精度目标采用任务书口径。
5. **昇腾按实卡容量复用矩阵。** CUDA 阶段通过后，先在昇腾单卡上依次跑通 0.6B 和 1.7B 的自回归，再跑 1.7B ← 0.6B 的 batch 1、512/2K 固定草稿。更长上下文和 4B 配置按可用显存、CANN 算子支持及昇腾的实测峰值扩展。

## 四、里程碑和交付

### 阶段一　NVIDIA CUDA

| 周次 | 工作与完成标志 |
| --- | --- |
| 1–2 | 在本机 NVIDIA GPU 跑通上游 CUDA 示例、Qwen3-0.6B 和原版 benchmark。建立 JSONL 指标和复现脚本，绘出第一张 batch × 上下文 TPOT 图，并确认长上下文所需的 CUDA 显存资源。 |
| 3–5 | 完成固定草稿、批量验证、KV 提交与回滚，跑过 greedy 对齐和随机采样校正测试。 |
| 6–7 | 完成自适应草稿和双 SLO 调度，验证两项优化的独立收益与组合效果。 |
| 8–12 | 在 CUDA 上完成树式验证、约束草稿、低比特与稀疏 KV、W4A16、W8A8 和融合，验证 32K 以上上下文。完成 roofline、吞吐–时延曲线与逐项消融。 |

**转入昇腾的条件**：CUDA 上有可复现的原版和优化版，能端到端跑通对话、代码和 JSON。正确性检查、性能数据、配置和复现脚本齐备，形成可用于移植对照的固定提交。每条任务书性能线登记实测结果和差距。

### 阶段二　华为昇腾 NPU

| 周次 | 工作与完成标志 |
| --- | --- |
| 13–14 | 落实昇腾真机，验证设备与基础算子。从稳定的 CUDA 版本提取公共接口，接入 TorchNPU，跑通模型加载、prefill、分页 KV 和单卡自回归。 |
| 15–16 | 复用 CUDA 版的调度、投机验证和采样逻辑。接入实际卡型支持的量化与融合算子，完成双后端对照、昇腾性能归因和验收数据，整理复现包、技术报告和投稿材料。 |

最终交付包含支持 CUDA 与昇腾 NPU 的可配置引擎、基准套件、两套环境锁定与复现脚本、原始结果和绘图脚本、含 roofline 与逐项消融的技术报告 1 份。形成论文投稿 1 篇，按任务书选择 MLSys、ICML、ASPLOS 类会议或 arXiv，关键模块可在本独立开源仓库发布，并视成熟度向上游提交 PR。论文围绕统一基线、工程实现、可复现实验与适用边界展开。

## 五、按模块查找成熟实现

仓库 Star 数于 2026-12-03 用 GitHub API 核验，本节推荐的代码仓库均超过 100 Star。每项给出适合从哪里读，以及在 SpecVllm 里接到哪里。优先复用可独立调用的算子和库。参考完整引擎时，提取算法、数据结构与测试思路。正式接入时固定版本或提交，核对许可证，并在目标卡型上先跑数值和形状验证。

### NVIDIA 阶段

| 技术 | 论文、文档与源码 | 在 SpecVllm 中怎么用 |
| --- | --- | --- |
| **Roofline、kernel launch 与 CUDA Graph** | [Roofline 原论文](https://doi.org/10.1145/1498765.1498785) · [Nsight Compute 分析指南](https://docs.nvidia.com/nsight-compute/ComputeTriage/) · [NVIDIA CUDA Graph 技术博客](https://developer.nvidia.com/blog/cuda-graphs/) · [NVBench，956 Star](https://github.com/NVIDIA/nvbench) | 用 Nsight Systems 定位 CPU 提交、同步和设备时间，再用 Nsight Compute 抽查 GEMM 与 attention 的实际带宽。现有 `ModelRunner.capture_cudagraph()` 可直接做开关消融。NVBench 用于需要独立计时的 CUDA 算子。 |
| **固定草稿与精确拒绝采样** | [Leviathan 等人的投机采样论文](https://proceedings.mlr.press/v202/leviathan23a.html) · [vLLM，98,121 Star](https://github.com/vllm-project/vllm) · [拒绝采样源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py) · [测试](https://github.com/vllm-project/vllm/blob/main/tests/v1/spec_decode/test_rejection_sampler_utils.py) · [官方配置](https://docs.vllm.ai/en/latest/features/speculative_decoding/) | 先读论文 Algorithm 1，再看 target/draft 概率的对齐、拒绝时的残差分布和补发 token。把验证入口落在 `model_runner.py`，用已有状态和块表实现 KV 提交与回滚。以标准概率校正路径做等价性验证。 |
| **自适应草稿长度、在线接受率和回退** | [TableTune 预印本](https://arxiv.org/abs/2610.38968) · [vLLM 按 batch 选 K](https://docs.vllm.ai/en/stable/features/speculative_decoding/dynamic_speculative_decoding/) · [vLLM 自适应验证](https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/) · [接受率估计源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py) | 先用分段表完成 `k=0` 回退和固定长度对照，再按 TableTune 思路用实测整轮成本与在线接受率选 `k`。vLLM 的自适应验证控制的是送审 token 数，可借鉴其成本建模。用每请求接受长度、回退比例和负载切换恢复时间做消融。 |
| **多候选树式验证** | [SpecInfer 论文](https://arxiv.org/abs/2305.09781) · [EAGLE 论文](https://arxiv.org/abs/2401.15077) · [EAGLE，2,587 Star](https://github.com/SafeAILab/EAGLE) · [SGLang，39,349 Star](https://github.com/sgl-project/sglang) · [SGLang 树验证工具代码](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/eagle_utils.py) | 从小树的父节点索引、祖先 mask、验证后的路径收集开始。复用现有外置草稿模型，先做 greedy 树验证。接入随机树采样前按采用的树采样算法做独立分布测试。 |
| **结构化草稿与 JSON Schema** | [XGrammar 论文](https://arxiv.org/abs/2411.15100) · [XGrammar，2,036 Star](https://github.com/mlc-ai/xgrammar) · [GrammarCompiler](https://github.com/mlc-ai/xgrammar/blob/main/python/xgrammar/compiler.py) · [GrammarMatcher](https://github.com/mlc-ai/xgrammar/blob/main/python/xgrammar/matcher.py) | 直接复用语法编译和 matcher。为请求保存语法状态，验证后只提交有效前缀并回滚候选状态。以加 mask 后的实际采样分布做校正，分别评估接受率、可解析率与 schema 通过率。 |
| **分页 attention 与前缀缓存** | [PagedAttention，SOSP 2023](https://doi.org/10.1145/3600006.3613165) · [vLLM KV cache manager](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py) · [FlashAttention，25,382 Star](https://github.com/Dao-AILab/flash-attention) · [FlashInfer，7,054 Star](https://github.com/flashinfer-ai/flashinfer) · [FlashInfer 论文](https://arxiv.org/abs/2501.01005) · [分页读写 API](https://docs.flashinfer.ai/api/page.html) | 保留 nano-vLLM 已有的 `BlockManager` 和 FlashAttention 分页路径作为基线。用 FlashInfer 对照批量 decode 和 KV 写入，重点检查块索引、有效长度、块大小和内存布局。 |
| **INT8、FP8 与更低位宽 KV** | [vLLM KV dtype 接口](https://docs.vllm.ai/en/stable/api/vllm/v1/kv_cache_interface/) · [vLLM FP8 KV 校准指南](https://docs.vllm.ai/en/v0.15.0/features/quantization/quantized_kvcache/) · [FlashInfer RoPE + FP8 KV 写入 API](https://docs.flashinfer.ai/generated/flashinfer.rope.rope_quantize_fp8_append_paged_kv_cache.html) · [KIVI，ICML 2024](https://proceedings.mlr.press/v235/liu24bz.html) · [KIVI CUDA 量化代码，443 Star](https://github.com/jy-yuan/KIVI/tree/main/quant) | INT8 对照 vLLM 的 token/head 量化粒度，FP8 对照 scale 校准与分页写入，2-bit 对照 KIVI 的 K/V 不同量化轴和打包。首版验收 cache 写入、scale 索引与 attention 读取，再测真实字节量和端到端 TPOT。按目标设备验证具体 dtype 与 attention 后端的组合。 |
| **解码期 KV 稀疏** | [Quest，ICML 2024](https://proceedings.mlr.press/v235/tang24l.html) · [Quest，415 Star](https://github.com/mit-han-lab/Quest) · [页相关度估计](https://github.com/mit-han-lab/Quest/blob/main/quest/ops/csrc/estimate.cu) · [稀疏注意力](https://github.com/mit-han-lab/Quest/blob/main/quest/ops/csrc/approx_attn.cu) | 先做固定窗口对照，再接每页的 K 最小值与最大值、查询相关度估计及 Top-K 页选择。将选中页交给 attention，只读取对应 KV。测选择开销、读量、检索质量和最终 TPOT。 |
| **W4A16 权重量化** | [AWQ 论文](https://arxiv.org/abs/2306.00978) · [LLM Compressor，4,008 Star](https://github.com/vllm-project/llm-compressor) · [AWQ 导出示例](https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/awq/) · [Marlin CUDA 代码，1,188 Star](https://github.com/IST-DASLab/marlin/tree/master/marlin) | 优先用 LLM Compressor 生成带 scale 与打包权重的模型，按 CUDA 卡型和打包格式选择内核。Marlin 用于研究 INT4 权重读取与执行中反量化。先测一个投影层的 dtype、分组大小、布局和误差，再接 QKV/FFN。 |
| **W8A8 权重与激活量化** | [SmoothQuant，ICML 2023](https://proceedings.mlr.press/v202/xiao23c.html) · [SmoothQuant，1,708 Star](https://github.com/mit-han-lab/smoothquant) · [TorchAO，3,043 Star](https://github.com/pytorch/ao) · [TorchAO 量化 API](https://docs.pytorch.org/ao/stable/api_reference/api_ref_quantization.html) · [LLM Compressor 压缩方案](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/compression_schemes/) | 可从 TorchAO 的动态 INT8 激活 + INT8 权重路径做对照，也可用 LLM Compressor 导出量化权重配置。测逐 token 量化与缩放开销，确认 GEMM 确实以 INT8 执行后再比较吞吐。 |
| **RMSNorm、RoPE 与 MLP 子图融合** | [vLLM 的 QK Norm + RoPE 融合](https://github.com/vllm-project/vllm/blob/main/vllm/compilation/passes/fusion/qk_norm_rope_fusion.py) · [FlashInfer RMSNorm](https://docs.flashinfer.ai/api/norm.html) · [FlashInfer SiLU 与逐元素乘法融合](https://docs.flashinfer.ai/api/activation.html) · [Liger 技术报告](https://arxiv.org/abs/2410.10989) · [Liger Kernel，6,722 Star](https://github.com/linkedin/Liger-Kernel) | 优先试 vLLM 的注意力侧融合与 FlashInfer 的残差归一化、`silu_and_mul`。Liger 的 Triton 代码适合参考实现细节。按实际小 batch 形状核对算子覆盖、舍入顺序、kernel 数和显存流量。 |
| **分块 prefill、抢占、双 SLO 与压测** | [Sarathi-Serve，OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal) · [Sarathi-Serve 源码，542 Star](https://github.com/microsoft/sarathi-serve) · [DistServe，OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) · [DistServe 作者博客](https://haoailab.com/blogs/distserve/) · [vLLM 调度器](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) · [vLLM 压测代码](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) · [goodput 参数说明](https://docs.vllm.ai/en/v0.32.0/cli/bench/serve/) | 用 Sarathi 对照 token budget 与分块策略，用 vLLM 对照抢占、请求到达率和计时口径，用 DistServe 的 TTFT/TPOT 定义计算 goodput。本文的单卡双截止时间策略沿用计划中的调度结构。 |
| **32K 以上上下文与质量回归** | [Qwen3-1.7B 模型卡](https://huggingface.co/Qwen/Qwen3-1.7B) · [Qwen3，27,796 Star](https://github.com/QwenLM/Qwen3) · [LongBench，1,254 Star](https://github.com/THUDM/LongBench) · [HumanEval，3,434 Star](https://github.com/openai/human-eval) | 依据指定模型的官方配置确定位置编码和总长度。用长上下文样本检查质量，用固定长度输入检查显存和稳定性。HumanEval 的题面可用于代码补全质量对照，评测脚本中的生成代码执行需要独立隔离。 |

### 昇腾阶段

| 技术 | 官方文档与源码 | 在 SpecVllm 中怎么用 |
| --- | --- | --- |
| **设备适配、分页 KV 与投机执行** | [TorchNPU，614 Star](https://github.com/Ascend/pytorch) · [vLLM-Ascend，3,199 Star](https://github.com/vllm-project/vllm-ascend) · [attention 后端源码](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/attention_v1.py) · [投机解码指南](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/speculative_decoding.html) | CUDA 阶段验收后，先按 TorchNPU 的兼容矩阵安装环境。参考 vLLM-Ascend 接入 NPU 分页 attention、缓存更新和投机验证，复用 SpecVllm 在 CUDA 上已验收的调度逻辑与测试。 |
| **NPU 量化与融合** | [vLLM-Ascend 量化指南](https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/quantization.html) · [NPU 量化代码](https://github.com/vllm-project/vllm-ascend/tree/main/vllm_ascend/quantization/methods) · [卡型与功能矩阵](https://docs.vllm.ai/projects/ascend/en/main/user_guide/support_matrix/feature_matrix.html) · [Triton-Ascend，130 Star](https://github.com/Ascend/triton-ascend) | 从指南的稠密模型 W8A8 示例入手。W4A16、KV dtype、融合算子和编译方式逐项按具体昇腾卡型、CANN 版本与 Qwen3 张量形状核验。已有成熟算子优先接入，缺口再尝试 Ascend C 或 Triton-Ascend。 |

### 任务书补充文献

- [MoE 投机解码的带宽与草稿长度分析](https://arxiv.org/abs/2610.34440) 用于参考字节量、实测带宽和验证成本的建模方法。
- [Multi-Token Prediction Done Right](https://arxiv.org/abs/2610.38331) 用于对照模型内多 token 草稿与外置小模型草稿的设计差异。
- [SPECMEM](https://arxiv.org/abs/2610.31840) 用于参考结构化工具调用的投机负载与接受率分析。
