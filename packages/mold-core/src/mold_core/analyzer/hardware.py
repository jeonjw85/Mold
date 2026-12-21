"""Built-in hardware profiles (Apple Silicon & NVIDIA GPUs) for static fit estimation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class HardwareProfile(BaseModel):
    id: str
    name: str
    vendor: Literal["apple", "nvidia"]
    memory_gb: float
    usable_memory_gb: float
    bf16_tflops: float
    fp32_tflops: float
    memory_bandwidth_gbps: float
    hourly_cloud_usd: float | None = None


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "apple-m5-24gb": HardwareProfile(
        id="apple-m5-24gb",
        name="Apple M5 (24GB Unified)",
        vendor="apple",
        memory_gb=24.0,
        usable_memory_gb=18.0,
        bf16_tflops=18.0,
        fp32_tflops=9.0,
        memory_bandwidth_gbps=153.0,
        hourly_cloud_usd=None,
    ),
    "apple-m4-max-128gb": HardwareProfile(
        id="apple-m4-max-128gb",
        name="Apple M4 Max (128GB Unified)",
        vendor="apple",
        memory_gb=128.0,
        usable_memory_gb=96.0,
        bf16_tflops=32.0,
        fp32_tflops=16.0,
        memory_bandwidth_gbps=546.0,
        hourly_cloud_usd=None,
    ),
    "rtx-4090-24gb": HardwareProfile(
        id="rtx-4090-24gb",
        name="NVIDIA RTX 4090 (24GB)",
        vendor="nvidia",
        memory_gb=24.0,
        usable_memory_gb=23.0,
        bf16_tflops=165.0,
        fp32_tflops=82.6,
        memory_bandwidth_gbps=1008.0,
        hourly_cloud_usd=0.40,
    ),
    "rtx-5090-32gb": HardwareProfile(
        id="rtx-5090-32gb",
        name="NVIDIA RTX 5090 (32GB)",
        vendor="nvidia",
        memory_gb=32.0,
        usable_memory_gb=31.0,
        bf16_tflops=209.5,
        fp32_tflops=104.8,
        memory_bandwidth_gbps=1792.0,
        hourly_cloud_usd=0.75,
    ),
    "a100-80gb": HardwareProfile(
        id="a100-80gb",
        name="NVIDIA A100 80GB SXM",
        vendor="nvidia",
        memory_gb=80.0,
        usable_memory_gb=78.0,
        bf16_tflops=312.0,
        fp32_tflops=156.0,
        memory_bandwidth_gbps=2039.0,
        hourly_cloud_usd=1.50,
    ),
    "h100-80gb": HardwareProfile(
        id="h100-80gb",
        name="NVIDIA H100 80GB SXM",
        vendor="nvidia",
        memory_gb=80.0,
        usable_memory_gb=78.0,
        bf16_tflops=989.0,
        fp32_tflops=494.5,
        memory_bandwidth_gbps=3350.0,
        hourly_cloud_usd=2.50,
    ),
}


def get_hardware_profile(profile_id: str) -> HardwareProfile:
    if profile_id not in HARDWARE_PROFILES:
        valid = ", ".join(HARDWARE_PROFILES)
        raise KeyError(f"Unknown hardware profile '{profile_id}'. Available: {valid}")
    return HARDWARE_PROFILES[profile_id]
