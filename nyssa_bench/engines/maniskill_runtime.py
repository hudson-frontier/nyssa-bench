"""Validate recorded ManiSkill GPU physics and rendering evidence."""

from collections.abc import Mapping
from typing import Any


class ManiSkillDeviceError(ValueError):
    def __init__(self, message: str, configuration: Any) -> None:
        super().__init__(message)
        self.configuration = configuration


def require_maniskill_gpu_configuration(configuration: Any) -> None:
    if not isinstance(configuration, Mapping):
        raise ManiSkillDeviceError("ManiSkill GPU evidence lacks a live simulator configuration", configuration)
    devices = configuration.get("runtime_devices")
    if not isinstance(devices, Mapping):
        raise ManiSkillDeviceError("ManiSkill GPU evidence lacks live device readback", configuration)
    physics = devices.get("physics")
    renderer = devices.get("renderer")
    if not (configuration.get("simulation_backend") == "physx_cuda"
            and devices.get("gpu_physics_enabled") is True and _is_cuda_device(physics)):
        raise ManiSkillDeviceError("ManiSkill GPU evidence requires live PhysX CUDA physics", configuration)
    if not (configuration.get("render_backend") == "sapien_cuda" and _is_cuda_device(renderer)
            and renderer.get("can_render") is True):
        raise ManiSkillDeviceError("ManiSkill GPU evidence requires a live CUDA rendering device", configuration)


def _is_cuda_device(device: Any) -> bool:
    if not isinstance(device, Mapping):
        return False
    index = device.get("cuda_index")
    name = device.get("name")
    return (device.get("is_cuda") is True and device.get("is_cpu") is False
            and type(index) is int and index >= 0 and isinstance(name, str) and bool(name.strip()))
