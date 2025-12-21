from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DeviceInfo:
    device: torch.device
    use_amp: bool
    amp_dtype: torch.dtype


def resolve_device(device_cfg: str, precision_cfg: str) -> DeviceInfo:
    if device_cfg == "cpu":
        device = torch.device("cpu")
    elif device_cfg == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if precision_cfg == "fp32" or device.type == "cpu":
        return DeviceInfo(device=device, use_amp=False, amp_dtype=torch.float32)

    if precision_cfg == "bf16":
        return DeviceInfo(device=device, use_amp=True, amp_dtype=torch.bfloat16)
    if precision_cfg == "fp16":
        return DeviceInfo(device=device, use_amp=True, amp_dtype=torch.float16)

    # auto
    if device.type == "cuda":
        # Prefer bf16 if supported (Ampere+ typically).
        bf16_ok = torch.cuda.is_bf16_supported()
        return DeviceInfo(
            device=device,
            use_amp=True,
            amp_dtype=torch.bfloat16 if bf16_ok else torch.float16,
        )

    return DeviceInfo(device=device, use_amp=False, amp_dtype=torch.float32)


