import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from nanovllm.layers.quantized_linear import AWQConfig
from nanovllm.layers.rotary_embedding import YarnScaling, get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from nanovllm.utils.context import get_context


# Qwen3 的注意力子层，负责生成 Q/K/V、加入位置编码，再调用 attention 内核。
class Qwen3Attention(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: dict | None = None,
        awq: AWQConfig | None = None,
        w8a8: bool = False,
        fuse_qk_rope: bool = False,
        fuse_kv_write: bool = False,
        backend: str = "cuda",
        ascend_attention: str = "reference",
        ascend_fused_ops: bool = False,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.qkv_bias = qkv_bias
        self.fuse_qk_rope = fuse_qk_rope and not qkv_bias and (self.head_dim & (self.head_dim - 1)) == 0
        self.fuse_kv_write = fuse_kv_write

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
            awq=awq,
            w8a8=w8a8,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            awq=awq,
            w8a8=w8a8,
        )
        if isinstance(rope_scaling, dict):
            rope_theta = rope_scaling.get("rope_theta", rope_theta)
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
            yarn=YarnScaling.from_config(rope_scaling, max_position),
            compiled=backend == "cuda",
            cann=ascend_fused_ops,
        )
        if backend == "cuda":
            from nanovllm.layers.attention import Attention
        elif ascend_attention == "cann":
            from nanovllm.layers.reference_attention import CannPagedAttention as Attention
        else:
            from nanovllm.layers.reference_attention import ReferenceAttention as Attention

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        if not self.qkv_bias:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps, compiled=backend == "cuda", cann=ascend_fused_ops)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps, compiled=backend == "cuda", cann=ascend_fused_ops)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # 一次矩阵乘法计算 Q、K、V。随后按各自宽度拆分，再变成 [token, 头, 头维度]。
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        cache = None
        # Q/K 的相对匹配受位置影响。attention 层同时处理缓存写入和历史读取。
        if self.fuse_qk_rope:
            from nanovllm.layers.fused import qk_norm_rope

            context = get_context()
            if self.fuse_kv_write and context.tree is None and self.attn.k_cache.numel():
                cache = (self.attn.k_cache, self.attn.v_cache, context.slot_mapping)
            q, k = qk_norm_rope(q, k, v, self.q_norm.weight, self.k_norm.weight, positions,
                               self.rotary_emb.cos_sin_cache, self.q_norm.eps, cache)
        else:
            if not self.qkv_bias:
                q, k = self.q_norm(q), self.k_norm(k)
            q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v, cache_written=cache is not None)
        # 把各查询头的结果拼回一个特征向量，再投影回模型的隐藏维度。
        output = self.o_proj(o.flatten(1, -1))
        return output


# 前馈子层对每个 token 的向量做变换，先投影到更宽的空间，门控后再投影回来。
class Qwen3MLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        awq: AWQConfig | None = None,
        w8a8: bool = False,
        fuse_activation: bool = False,
        compiled: bool = True,
        ascend_fused_ops: bool = False,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            awq=awq,
            w8a8=w8a8,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            awq=awq,
            w8a8=w8a8,
        )
        assert hidden_act == "silu"
        if fuse_activation:
            from nanovllm.layers.fused import silu_and_mul

            self.act_fn = silu_and_mul
        else:
            self.act_fn = SiluAndMul(compiled=compiled, cann=ascend_fused_ops)

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x


# 一个 Decoder 层由注意力、MLP、归一化和残差连接组成。
class Qwen3DecoderLayer(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
        *, w8a8: bool = False, fuse_qk_rope: bool = False, fuse_kv_write: bool = False,
        fuse_mlp_activation: bool = False,
        backend: str = "cuda",
        ascend_attention: str = "reference",
        ascend_awq: str = "reference",
        ascend_fused_ops: bool = False,
        use_awq: bool = True,
    ) -> None:
        super().__init__()
        awq = None
        if use_awq:
            awq = AWQConfig.from_checkpoint(getattr(config, "quantization_config", None), cann=ascend_awq == "cann")
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None),
            awq=awq,
            w8a8=w8a8,
            fuse_qk_rope=fuse_qk_rope,
            fuse_kv_write=fuse_kv_write,
            backend=backend,
            ascend_attention=ascend_attention,
            ascend_fused_ops=ascend_fused_ops,
        )
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            awq=awq,
            w8a8=w8a8,
            fuse_activation=fuse_mlp_activation,
            compiled=backend == "cuda",
            ascend_fused_ops=ascend_fused_ops,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, compiled=backend == "cuda",
                                       cann=ascend_fused_ops)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, compiled=backend == "cuda",
                                                cann=ascend_fused_ops)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 残差保存未归一化的主分支。第一层从 embedding 初始化，后面的层在 RMSNorm 中合并。
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3Model(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
        *, awq_dense_layers: tuple[int, ...] = (),
        **layer_options,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            Qwen3DecoderLayer(config, use_awq=index not in awq_dense_layers, **layer_options)
            for index in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps,
                            compiled=layer_options.get("backend", "cuda") == "cuda",
                            cann=layer_options.get("ascend_fused_ops", False))

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        # token ID 先变成向量，再逐层处理。最后的 norm 也负责合入最后一次残差。
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3ForCausalLM(nn.Module):
    # 把检查点里的独立投影名称映射到引擎合并后的权重名称与切片。
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3Config,
        *, fp32_logits: bool = False,
        **layer_options,
    ) -> None:
        super().__init__()
        self.model = Qwen3Model(config, **layer_options)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, fp32_logits=fp32_logits)
        # 模型配置允许时，输入的词表查表和输出的词表投影共享同一份权重。
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        *,
        all_positions: bool = False,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states, all_positions=all_positions)
