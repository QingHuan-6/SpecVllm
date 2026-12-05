import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.speculative_tree import TokenTree
from nanovllm.engine.structured import mask_logits
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import TreeContext, set_context, get_context, reset_context
from nanovllm.utils.device import open_device
from nanovllm.utils.loader import load_mixed_awq, load_model


# 把一批请求变成 GPU 能处理的张量，运行 Qwen3，并把采样到的 token 交回引擎。
class ModelRunner:

    def __init__(
        self,
        config: Config,
        rank: int,
        event: Event | list[Event],
        draft_config: Config | None = None,
        *,
        initialize_process_group: bool = True,
    ):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.draft_runner = None
        self.verification_graphs = {}
        self.verification_graph_pool = None
        self.runtime = open_device(config.backend, rank)
        self.device = self.runtime.device
        self.accelerator = self.runtime.api

        # 每个 rank 对应一张卡。昇腾参考模式以单卡使用 Gloo 初始化公共并行层。
        if initialize_process_group:
            dist.init_process_group(self.runtime.distributed_backend, "tcp://localhost:2333",
                                    world_size=self.world_size, rank=rank)
        default_dtype = torch.get_default_dtype()
        default_device = torch.get_default_device()
        try:
            torch.set_default_dtype(hf_config.dtype)
            torch.set_default_device(self.device)
            self.accelerator.reset_peak_memory_stats()
            self.model = Qwen3ForCausalLM(
                hf_config, w8a8=config.weight_quantization == "w8a8",
                fp32_logits=config.fp32_logits,
                fuse_qk_rope=config.fuse_qk_rope, fuse_kv_write=config.fuse_kv_write,
                fuse_mlp_activation=config.fuse_mlp_activation,
                backend=config.backend,
                ascend_attention=config.ascend_attention,
                ascend_awq=config.ascend_awq,
                ascend_fused_ops=config.ascend_fused_ops,
                awq_dense_layers=config.awq_dense_layers,
            )
            if config.awq_dense_layers:
                load_mixed_awq(self.model, config.model, config.awq_dense_model, config.awq_dense_layers)
            else:
                load_model(self.model, config.model)
            if config.ascend_awq == "cann":
                for layer in self.model.modules():
                    if hasattr(layer, "awq_weights"):
                        layer.awq_weights.prepare_cann(layer)
            self.sampler = Sampler(compiled=config.backend == "cuda")
            load_peak = self.accelerator.max_memory_allocated()
            # 先测预热时的显存峰值，再决定给 KV 池留多少显存。
            self.warmup_model()
            warmup_peak = self.accelerator.max_memory_allocated()
            self.warmup_workspace = warmup_peak - self.accelerator.memory_allocated()
            if draft_config is not None:
                self.draft_runner = ModelRunner(draft_config, rank, [], initialize_process_group=False)
                self.allocate_shared_kv_cache()
                if not self.draft_runner.enforce_eager:
                    self.draft_runner.capture_cudagraph()
            elif initialize_process_group:
                self.allocate_kv_cache()
            if initialize_process_group and not self.enforce_eager:
                self.capture_cudagraph()
            draft_peak = self.draft_runner.startup_peak_bytes if self.draft_runner is not None else 0
            self.startup_peak_bytes = max(load_peak, warmup_peak, draft_peak, self.accelerator.max_memory_allocated())
        except BaseException:
            if initialize_process_group and self.world_size == 1:
                dist.destroy_process_group()
            raise
        finally:
            torch.set_default_device(default_device)
            torch.set_default_dtype(default_dtype)

        # 多卡时，主进程用共享内存发送方法名和参数，通过 Event 唤醒工作进程。
        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        self.accelerator.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        # 共享消息的前 4 字节表示消息长度，后面是序列化后的方法名和参数。
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        self.accelerator.empty_cache()
        self.accelerator.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        self.accelerator.synchronize()
        self.accelerator.empty_cache()

    def kv_block_shape(self):
        hf_config = self.config.hf_config
        # KV 池形状为 [K/V, 层, 物理块, 块内位置, 当前 GPU 的 KV 头, 头维度]。
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        return self.block_size, num_kv_heads, head_dim

    def kv_block_bytes(self):
        block_size, num_kv_heads, head_dim = self.kv_block_shape()
        hf_config = self.config.hf_config
        cache_format = self.config.kv_cache_dtype
        cache_dtype, width = self.kv_storage(head_dim)
        payload_bytes = width * cache_dtype.itemsize
        if cache_format != "auto":
            payload_bytes += torch.float32.itemsize
        block_bytes = 2 * hf_config.num_hidden_layers * block_size * num_kv_heads * payload_bytes
        if self.config.kv_sparse_mode == "quest":
            block_bytes += 2 * hf_config.num_hidden_layers * num_kv_heads * head_dim * cache_dtype.itemsize
        return block_bytes

    def kv_storage(self, head_dim):
        cache_format = self.config.kv_cache_dtype
        if cache_format == "auto":
            return self.config.hf_config.dtype, head_dim
        from nanovllm.layers.quantized_kv import KV_STORAGE_DTYPES, storage_width

        return KV_STORAGE_DTYPES[cache_format], storage_width(head_dim, cache_format)

    def kv_budget(self, workspace: int):
        free, total = self.accelerator.mem_get_info()
        return int(total * self.config.gpu_memory_utilization - (total - free) - workspace)

    def allocate_shared_kv_cache(self):
        # 两模型权重已同时驻留。每个物理块预算同时包含目标和草稿各一个块。
        draft = self.draft_runner
        budget = self.kv_budget(max(self.warmup_workspace, draft.warmup_workspace))
        num_blocks = budget // (self.kv_block_bytes() + draft.kv_block_bytes())
        self.allocate_kv_cache(num_blocks)
        draft.allocate_kv_cache(num_blocks)

    def allocate_kv_cache(self, num_blocks: int | None = None):
        config = self.config
        hf_config = config.hf_config
        if num_blocks is None:
            num_blocks = self.kv_budget(self.warmup_workspace) // self.kv_block_bytes()
        if config.max_kv_cache_blocks is not None:
            num_blocks = min(num_blocks, config.max_kv_cache_blocks)
        if num_blocks <= 0:
            raise RuntimeError("GPU memory budget leaves no KV cache blocks")
        config.num_kvcache_blocks = num_blocks
        block_size, kv_heads, head_dim = self.kv_block_shape()
        cache_format = config.kv_cache_dtype
        cache_dtype, width = self.kv_storage(head_dim)
        shape = (2, hf_config.num_hidden_layers, num_blocks, block_size, kv_heads)
        self.kv_cache = torch.empty(
            *shape, width, dtype=cache_dtype, device=self.device,
        )
        self.kv_scales = torch.empty(*shape, dtype=torch.float32, device=self.device) if cache_format != "auto" else None
        if config.kv_sparse_mode == "quest":
            self.kv_bounds = torch.empty(2, hf_config.num_hidden_layers, num_blocks, kv_heads, head_dim,
                                         dtype=cache_dtype, device=self.device)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                module.cache_format = cache_format
                module.kv_attention_splits = config.kv_attention_splits
                if self.kv_scales is not None:
                    module.k_scale = self.kv_scales[0, layer_id]
                    module.v_scale = self.kv_scales[1, layer_id]
                if config.kv_sparse_mode == "quest":
                    module.page_minima = self.kv_bounds[0, layer_id]
                    module.page_maxima = self.kv_bounds[1, layer_id]
                    module.quest_budget = config.kv_sparse_pages
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence], selected_tables=None):
        # 每条请求的块表长度不同，用 -1 补齐成矩阵，供 GPU 按请求查找物理块。
        tables = selected_tables if selected_tables is not None else [seq.block_table for seq in seqs]
        max_len = max(map(len, tables))
        block_tables = [table + [-1] * (max_len - len(table)) for table in tables]
        block_tables = self.runtime.tensor(block_tables, torch.int32)
        return block_tables

    def cache_slots(self, seq: Sequence, start: int, end: int) -> list[int]:
        slots = []
        for block in range(start // self.block_size, (end + self.block_size - 1) // self.block_size):
            logical_start = block * self.block_size
            physical_start = seq.block_table[block] * self.block_size
            slot_start = physical_start + max(0, start - logical_start)
            slot_end = physical_start + min(self.block_size, end - logical_start)
            slots.extend(range(slot_start, slot_end))
        return slots

    # 把多条请求本轮要处理的片段接成一维数组，用累积长度标明各请求边界。
    # 例如 Q 长度为 3 和 2，cu_seqlens_q 就是 [0, 3, 5]。
    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        cache_read_slots = None
        completed_page_slots = None
        for seq in seqs:
            # Q 只来自这一步的新 token。K/V 还要覆盖前面已经写入缓存的 token。
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            # 块表把序列内块号转换为显存中的物理块号，再加块内偏移得到写入位置。
            # 例如物理块号为 6，块大小为 256，块内偏移为 3，slot 就是 6 × 256 + 3。
            slot_mapping.extend(self.cache_slots(seq, start, end))
        # K 比 Q 长，表示某些请求需要读之前缓存的前缀或 prefill 分块，因此要用块表。
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            if self.config.kv_cache_dtype == "auto":
                block_tables = self.prepare_block_tables(seqs)
            else:
                # 分块 prefill 将历史 KV 展开给高精度 varlen 内核。decode 直接读压缩的分页 KV。
                read_slots = [
                    slot for seq in seqs
                    for slot in self.cache_slots(seq, 0, seq.num_cached_tokens + seq.num_scheduled_tokens)
                ]
                cache_read_slots = self.runtime.tensor(read_slots, torch.int64)
        if self.config.kv_sparse_mode == "quest":
            completed = [slot for slot in slot_mapping if slot % self.block_size == self.block_size - 1]
            if completed:
                completed_page_slots = self.runtime.tensor(completed, torch.int32)
        input_ids = self.runtime.tensor(input_ids, torch.int64)
        positions = self.runtime.tensor(positions, torch.int64)
        cu_seqlens_q = self.runtime.tensor(cu_seqlens_q, torch.int32)
        cu_seqlens_k = self.runtime.tensor(cu_seqlens_k, torch.int32)
        slot_mapping = self.runtime.tensor(slot_mapping, torch.int32)
        # 把这一步的索引交给 Context，所有 attention 层都会读取同一份索引。
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping,
                    block_tables=block_tables, cache_read_slots=cache_read_slots,
                    completed_page_slots=completed_page_slots)
        return input_ids, positions

    # 普通解码输入最后一个 token。验证批次按相同长度输入最后一个 token 和候选序列。
    def prepare_decode(self, seqs: list[Sequence], query_len: int = 1):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        tables = [] if self.config.kv_sparse_mode == "window" else None
        if tables is not None:
            from nanovllm.layers.sparse_kv import window_table

        for seq in seqs:
            start = len(seq) - query_len
            input_ids.extend([seq.last_token] if query_len == 1 else seq[start:])
            positions.extend(range(start, len(seq)))
            length = len(seq)
            if tables is not None:
                table = window_table(seq.block_table, self.config.kv_sparse_pages)
                tables.append(table)
                length -= (len(seq.block_table) - len(table)) * self.block_size
            context_lens.append(length)
            # 绝对位置用于 RoPE，slot_mapping 用于写显存，二者在分页布局下通常不同。
            for position in range(start, len(seq)):
                logical_block, offset = divmod(position, self.block_size)
                slot_mapping.append(seq.block_table[logical_block] * self.block_size + offset)
        input_ids = self.runtime.tensor(input_ids, torch.int64)
        positions = self.runtime.tensor(positions, torch.int64)
        slot_mapping = self.runtime.tensor(slot_mapping, torch.int32)
        context_lens = self.runtime.tensor(context_lens, torch.int32)
        block_tables = self.prepare_block_tables(seqs, tables)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables,
                    decode_query_len=query_len)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        return self.runtime.tensor(temperatures, torch.float32)

    @torch.inference_mode()
    def run_prefill_logits(self, seqs: list[Sequence], *, all_positions: bool = False):
        # 通过已有的分块 prefill 入口，一次前向读取历史 KV 并验证多个候选位置。
        input_ids, positions = self.prepare_prefill(seqs)
        try:
            hidden_states = self.model(input_ids, positions)
            return self.model.compute_logits(hidden_states, all_positions=all_positions)
        finally:
            reset_context()

    def run_decode_logits(self, seqs: list[Sequence]):
        try:
            input_ids, positions = self.prepare_decode(seqs)
            return self.run_model(input_ids, positions, False)
        finally:
            reset_context()

    @torch.inference_mode()
    def run_tree_logits(self, seq: Sequence, tree: TokenTree):
        prefix_length = seq.num_cached_tokens
        prefix_blocks = (prefix_length + self.block_size - 1) // self.block_size
        prefix_slots = None
        if self.config.kv_cache_dtype != "auto":
            prefix_slots = self.runtime.tensor(self.cache_slots(seq, 0, prefix_length), torch.int64)
        tree_context = TreeContext(
            self.runtime.tensor(seq.block_table[:prefix_blocks], torch.int64),
            prefix_length,
            tree.attention_mask(prefix_length).to(self.device),
            prefix_slots,
        )
        ids = self.runtime.tensor(tree.token_ids, torch.int64)
        positions = self.runtime.tensor([prefix_length + depth for depth in tree.depths], torch.int64)
        set_context(False, tree=tree_context)
        try:
            hidden = self.model(ids, positions)
            return self.model.compute_logits(hidden), tree_context
        finally:
            reset_context()

    @torch.inference_mode()
    def store_tree_cache(self, seq: Sequence, tree: TreeContext, nodes: list[int]):
        indices = self.runtime.tensor(nodes, torch.int64)
        slots = self.cache_slots(seq, seq.num_cached_tokens, seq.num_cached_tokens + len(nodes))
        mapping = self.runtime.tensor(slots, torch.int32)
        for k, v, write_cache in tree.updates:
            write_cache(k.index_select(0, indices), v.index_select(0, indices), mapping)

    @torch.inference_mode()
    def run_verification_logits(self, seqs: list[Sequence]):
        query_len = seqs[0].num_scheduled_tokens
        if (self.enforce_eager or len(seqs) > 16 or query_len not in (2, 3, 5, 9)
                or any(seq.num_scheduled_tokens != query_len for seq in seqs)):
            return self.run_prefill_logits(seqs, all_positions=True)

        batch_size = len(seqs)
        graph_batch = 1 << (batch_size - 1).bit_length()
        key = (graph_batch, query_len)
        if key not in self.verification_graphs:
            self.capture_verification_graph(graph_batch, query_len)
        graph, buffers = self.verification_graphs[key]
        try:
            input_ids, positions = self.prepare_decode(seqs, query_len)
            size = input_ids.size(0)
            context = get_context()
            buffers["input_ids"][:size] = input_ids
            buffers["positions"][:size] = positions
            buffers["slot_mapping"].fill_(-1)
            buffers["slot_mapping"][:size] = context.slot_mapping
            buffers["context_lens"].fill_(query_len)
            buffers["context_lens"][:batch_size] = context.context_lens
            buffers["block_tables"][:batch_size, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(buffers["outputs"][:size])
        finally:
            reset_context()

    def capture_verification_graph(self, batch_size: int, query_len: int):
        config = self.config
        num_tokens = batch_size * query_len
        max_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        buffers = {
            "input_ids": torch.zeros(num_tokens, dtype=torch.int64, device="cuda"),
            "positions": torch.zeros(num_tokens, dtype=torch.int64, device="cuda"),
            "slot_mapping": torch.full((num_tokens,), -1, dtype=torch.int32, device="cuda"),
            "context_lens": torch.full((batch_size,), query_len, dtype=torch.int32, device="cuda"),
            "block_tables": torch.zeros(batch_size, max_blocks, dtype=torch.int32, device="cuda"),
            "outputs": torch.empty(num_tokens, config.hf_config.hidden_size, dtype=config.hf_config.dtype, device="cuda"),
        }
        graph = torch.cuda.CUDAGraph()
        # 捕获时用有效的长度和块号，但禁止写入真实缓存。
        set_context(False, slot_mapping=buffers["slot_mapping"], context_lens=buffers["context_lens"],
                    block_tables=buffers["block_tables"], decode_query_len=query_len)
        try:
            self.model(buffers["input_ids"], buffers["positions"])
            with torch.cuda.graph(graph, self.verification_graph_pool):
                buffers["outputs"].copy_(self.model(buffers["input_ids"], buffers["positions"]))
            if self.verification_graph_pool is None:
                self.verification_graph_pool = graph.pool()
            self.verification_graphs[batch_size, query_len] = (graph, buffers)
        finally:
            reset_context()

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        # eager 是直接执行前向。常用 decode 批次则复用已录制的 GPU 操作，减少 CPU 提交开销。
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            # 选一个能够装下当前批次的图。写入固定地址的输入张量，给补齐行设置无效 slot。
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        try:
            input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
            # 多卡一起做前向，只有 rank 0 拿到完整词表的分数并完成采样。
            temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
            logits = self.run_model(input_ids, positions, is_prefill)
            if self.rank != 0:
                return None
            mask_logits(logits, [seq.grammar for seq in seqs])
            greedy = [seq.temperature == 0 for seq in seqs]
            if all(greedy):
                return logits.argmax(dim=-1).tolist()
            if any(greedy):
                mask = temperatures == 0
                sampled = self.sampler(logits, temperatures.masked_fill(mask, 1))
                return torch.where(mask, logits.argmax(dim=-1), sampled).tolist()
            return self.sampler(logits, temperatures).tolist()
        finally:
            reset_context()

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        # 图重放要求输入张量地址稳定，先为最大批次分配缓冲区，各批次使用它的切片。
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.full((max_bs,), -1, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size, dtype=hf_config.dtype)
        candidates = [1, 2, 4, 8] + list(range(16, max_bs, 16))
        self.graph_bs = [size for size in candidates if size < max_bs] + [max_bs]
        self.graphs = {}
        self.graph_pool = None

        # 从最大的批次开始录制，共用图内存池。这里捕获模型主体，词表投影在重放之后做。
        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
