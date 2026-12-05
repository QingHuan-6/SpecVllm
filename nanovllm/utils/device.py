from dataclasses import dataclass
from types import ModuleType

import torch


@dataclass(frozen=True)
class DeviceRuntime:
    device: torch.device
    api: ModuleType
    distributed_backend: str

    def tensor(self, values, dtype):
        pinned = self.device.type == "cuda"
        host = torch.tensor(values, dtype=dtype, device="cpu", pin_memory=pinned)
        return host.to(self.device, non_blocking=pinned)


def open_device(backend: str, rank: int) -> DeviceRuntime:
    if backend == "cuda":
        api, device_type, distributed = torch.cuda, "cuda", "nccl"
    else:
        try:
            import torch_npu
        except ImportError as exc:
            raise RuntimeError("Ascend requires TorchNPU and its matching installed CANN runtime") from exc
        api, device_type, distributed = torch_npu.npu, "npu", "gloo"
    if not api.is_available() or rank >= api.device_count():
        raise RuntimeError(f"Device {device_type}:{rank} is unavailable")
    api.set_device(rank)
    return DeviceRuntime(torch.device(device_type, rank), api, distributed)
