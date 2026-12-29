"""Model configurations and Haar-Band aligned bilingual presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Literal

ArchType = Literal["modulator", "llama_matformer"]


@dataclass
class ModelConfig:
    """Shared configuration for both ModulatorLM and parameter-matched LlamaMatFormerLM."""

    arch: ArchType = "modulator"
    vocab_size: int = 49152
    n_layers: int = 10
    n_bands: int = 16
    band_dim: int = 64
    n_waves: int = 3
    conv_hidden_channels: int = 16
    max_seq_len: int = 2048
    rope_base: float = 10000.0
    rms_eps: float = 1e-6
    dispersion_min: float = 0.0005
    dispersion_max: float = 0.08
    use_flex_attention: bool = True
    use_triton_ops: bool = True
    tie_embeddings: bool = True
    gradient_checkpointing: bool = False
    strict_haar_band_align: bool = True
    preset_name: str = "bilingual-185m"

    def __post_init__(self) -> None:
        if self.arch not in ("modulator", "llama_matformer"):
            raise ValueError(f"Unsupported arch: {self.arch!r}. Expected 'modulator' or 'llama_matformer'.")
        if self.band_dim % 2 != 0:
            raise ValueError(f"band_dim must be even for RoPE, got {self.band_dim}.")
        if self.d_full % 16 != 0:
            raise ValueError(f"d_full ({self.d_full}) must be divisible by 16 for 4-level Haar wavelets.")
        if self.strict_haar_band_align:
            g = self.d_full // 16
            if g % self.band_dim != 0:
                raise ValueError(
                    f"Haar group size G=d_full//16 ({g}) must be a multiple of band_dim ({self.band_dim}) "
                    f"so Haar scale boundaries align 100% with frequency bands. "
                    f"Set strict_haar_band_align=False to bypass."
                )
        if self.n_waves < 1:
            raise ValueError(f"n_waves must be >= 1, got {self.n_waves}.")
        if self.dispersion_min <= 0 or self.dispersion_max <= self.dispersion_min:
            raise ValueError("Require 0 < dispersion_min < dispersion_max.")

    @property
    def d_full(self) -> int:
        return self.n_bands * self.band_dim

    @property
    def d_ff(self) -> int:
        """Parameter-matched SwiGLU intermediate width for LlamaMatFormerLM (3 * d_full -> 9 * d_full^2)."""
        return self.n_waves * self.d_full

    @property
    def haar_groups(self) -> int:
        return self.d_full // 16

    def resolve_h_cut(self, keep_ratio: float) -> int:
        if not (0.0 < keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}.")
        return max(1, min(self.n_bands, int(round(self.n_bands * keep_ratio))))

    def resolve_d_cut(self, keep_ratio: float) -> int:
        return self.resolve_h_cut(keep_ratio) * self.band_dim

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_names}
        return cls(**filtered)


PRESETS: Dict[str, Dict[str, Any]] = {
    "tiny-debug": {
        "vocab_size": 512,
        "n_layers": 2,
        "n_bands": 16,
        "band_dim": 16,
        "n_waves": 3,
        "conv_hidden_channels": 8,
        "max_seq_len": 256,
        "preset_name": "tiny-debug",
    },
    "bilingual-185m": {
        "vocab_size": 49152,
        "n_layers": 10,
        "n_bands": 16,
        "band_dim": 64,
        "n_waves": 3,
        "conv_hidden_channels": 16,
        "max_seq_len": 2048,
        "preset_name": "bilingual-185m",
    },
    "bilingual-380m": {
        "vocab_size": 49152,
        "n_layers": 24,
        "n_bands": 16,
        "band_dim": 64,
        "n_waves": 3,
        "conv_hidden_channels": 16,
        "max_seq_len": 2048,
        "preset_name": "bilingual-380m",
    },
    "bilingual-755m": {
        "vocab_size": 49152,
        "n_layers": 12,
        "n_bands": 16,
        "band_dim": 128,
        "n_waves": 3,
        "conv_hidden_channels": 16,
        "max_seq_len": 2048,
        "preset_name": "bilingual-755m",
    },
}

TRAIN_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "tiny-debug": {
        "target_tokens": 200_000,
        "seq_len": 64,
        "micro_bs": 4,
        "grad_accum": 2,
        "peak_lr": 1e-3,
    },
    "bilingual-185m": {
        "target_tokens": 4_000_000_000,
        "seq_len": 1024,
        "micro_bs": 32,
        "grad_accum": 8,
        "peak_lr": 6e-4,
    },
    "bilingual-380m": {
        "target_tokens": 8_000_000_000,
        "seq_len": 1024,
        "micro_bs": 32,
        "grad_accum": 8,
        "peak_lr": 4e-4,
    },
    "bilingual-755m": {
        "target_tokens": 15_000_000_000,
        "seq_len": 1024,
        "micro_bs": 16,
        "grad_accum": 16,
        "peak_lr": 3e-4,
    },
}


def get_preset(name: str, arch: ArchType = "modulator", **overrides: Any) -> ModelConfig:
    if name not in PRESETS:
        raise KeyError(f"Unknown preset {name!r}. Available: {list(PRESETS.keys())}")
    params = dict(PRESETS[name])
    params["arch"] = arch
    params.update(overrides)
    return ModelConfig(**params)
