from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


# 显存中一个 KV 块的 CPU 侧记录。ref_count 表示有多少条序列正在引用它。
class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


# 本类管理块号与引用关系。实际的 K/V 张量由 ModelRunner 分配，attention 负责读写。
class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        # 哈希包含上一个块的前缀哈希。同一段 token 接在不同前缀后，计算出的 K/V 可能不同。
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        # 这个空闲块即将装入新内容。如果旧哈希仍指向它，就移除旧索引。
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        # 无引用的块可以重新使用。旧 K/V 和哈希暂时保留，覆盖前还可能命中前缀缓存。
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence, reserve_blocks: int = 0) -> int:
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        # 按顺序查可复用的连续前缀，并比对 token 防止哈希碰撞。至少留下末块给本轮前向。
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1
            # 已经在用的块可以共享，不消耗空闲块。空闲但命中的块也要占用空闲名额。
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        if max(0, len(self.free_block_ids) - reserve_blocks) < num_new_blocks:
            return -1
        return num_cached_blocks

    def releasable_blocks(self, seq: Sequence) -> int:
        return sum(self.blocks[block_id].ref_count == 1 for block_id in seq.block_table)

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        h = -1
        # 前缀命中时把原有物理块写入该请求的块表，其余位置分配新块。
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            # 只有最后一个引用释放后，这个块才重新进入空闲队列。
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        # 例如块大小为 256，序列长度为 257 时，待处理的最后一个 token 是新块的第一格。
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def reserve(self, seq: Sequence, token_count: int) -> bool:
        """预留写入指定长度所需的物理块，显存不足时保持原块表。"""
        required_blocks = (token_count + self.block_size - 1) // self.block_size
        extra_blocks = required_blocks - len(seq.block_table)
        if len(self.free_block_ids) < extra_blocks:
            return False
        for _ in range(extra_blocks):
            seq.block_table.append(self._allocate_block())
        return True

    def trim_reserved(self, seq: Sequence, token_count: int):
        """回收暂存候选占用的整块，部分块内的过期内容由有效长度屏蔽。"""
        if token_count < seq.num_cached_tokens:
            raise ValueError("Cannot release blocks belonging to the committed prefix")
        keep_blocks = (token_count + self.block_size - 1) // self.block_size
        while len(seq.block_table) > keep_blocks:
            block_id = seq.block_table.pop()
            block = self.blocks[block_id]
            assert block.ref_count == 1 and block.hash == -1
            block.ref_count = 0
            self._deallocate_block(block_id)

    def commit_reserved(self, seq: Sequence, cached_tokens: int):
        self.trim_reserved(seq, cached_tokens)
        seq.num_scheduled_tokens = cached_tokens - seq.num_cached_tokens
        self.hash_blocks(seq)
        seq.num_cached_tokens = cached_tokens
        seq.num_scheduled_tokens = 0

    def hash_blocks(self, seq: Sequence):
        # 只把这一步刚写满的整块加入前缀索引。尾部没写满的块留给当前请求继续使用。
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
