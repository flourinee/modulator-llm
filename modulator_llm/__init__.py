"""Modulator vs Llama+MatFormer bilingual LLM package."""

from .config import ModelConfig, PRESETS, TRAIN_DEFAULTS, get_preset
from .model import (
    CausalWavefrontConv2d,
    DispersiveBandAttention,
    GatedBandRMSNorm,
    LlamaMatFormerBlock,
    LlamaMatFormerLM,
    ModulatorBlock,
    ModulatorLM,
    WaveletOperatorFFN,
    build_model,
)

__all__ = [
    "ModelConfig",
    "PRESETS",
    "TRAIN_DEFAULTS",
    "get_preset",
    "CausalWavefrontConv2d",
    "DispersiveBandAttention",
    "GatedBandRMSNorm",
    "WaveletOperatorFFN",
    "ModulatorBlock",
    "ModulatorLM",
    "LlamaMatFormerBlock",
    "LlamaMatFormerLM",
    "build_model",
]
