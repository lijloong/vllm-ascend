# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Compatibility imports for the device-neutral LWD host transport."""

from vllm.distributed.lwd.host.ucx_io import (
    LwdBaseUcxChannelIo,
    LwdBaseUcxChannelIoConfig,
)

LwdNpuUcxChannelIo = LwdBaseUcxChannelIo
LwdNpuUcxChannelIoConfig = LwdBaseUcxChannelIoConfig

__all__ = [
    "LwdBaseUcxChannelIo",
    "LwdBaseUcxChannelIoConfig",
    "LwdNpuUcxChannelIo",
    "LwdNpuUcxChannelIoConfig",
]
