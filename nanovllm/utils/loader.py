import os
import re
from collections.abc import Callable
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


# 逐个读取模型目录中的 safetensors 权重文件，将张量放入对应层。
def load_model(model: nn.Module, path: str, include: Callable[[str], bool] | None = None):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                if include is not None and not include(weight_name):
                    continue
                # 检查点可能分别保存 Q/K/V，运行时将它们装在一个参数中，再按各自的偏移加载。
                for k in packed_modules_mapping:
                    if k in weight_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                # 这里的 else 属于 for。循环没找到可合并的名称时，按原参数名加载。
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))


_LAYER_PROJECTION = re.compile(r"^model\.layers\.(\d+)\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.")


def load_mixed_awq(model, quantized_checkpoint, dense_checkpoint, dense_layers):
    retained = set(dense_layers)

    def retained_projection(name):
        match = _LAYER_PROJECTION.match(name)
        return match is not None and int(match.group(1)) in retained

    load_model(model, quantized_checkpoint, lambda name: not retained_projection(name))
    load_model(model, dense_checkpoint, retained_projection)
