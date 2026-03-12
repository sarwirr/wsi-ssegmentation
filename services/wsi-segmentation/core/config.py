"""
Configuration management with validation via Pydantic.
Supports loading from YAML with environment variable overrides.
"""
import os
from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class ModelConfig(BaseModel):
    path: Path
    device: Literal["cpu", "cuda"] = "cpu"
    input_size: int = Field(512, gt=0)
    threshold: float = Field(0.5, ge=0.0, le=1.0)  # to explain to wir

    @field_validator("device")  # to explain to wir
    @classmethod
    def validate_device(cls, v: str) -> str:
        if v == "cuda":
            import torch
            if not torch.cuda.is_available():
                import warnings
                warnings.warn(
                    "CUDA requested but not available — falling back to CPU.")
                return "cpu"
        return v


class WSIConfig(BaseModel):
    target_mpp: float = Field(0.88, gt=0)
    patch_size: int = Field(512, gt=0)
    overlap: int = Field(64, ge=0)
    batch_size: int = Field(8, gt=0)
    tissue_threshold: float = Field(0.05, ge=0.0, le=1.0)

    @model_validator(mode="after")  # to explain to wir
    def overlap_smaller_than_patch(self) -> "WSIConfig":
        if self.overlap >= self.patch_size // 2:
            raise ValueError(
                f"overlap ({self.overlap}) must be less than half patch_size ({self.patch_size // 2})"
            )
        return self


class OutputConfig(BaseModel):
    dir: Path = Path("outputs/")
    format: Literal["tiff", "png"] = "tiff"
    downsample_factor: int = Field(1, ge=1)
    save_overlay: bool = False


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_file: Optional[Path] = Path("logs/pipeline.log")


class PipelineConfig(BaseModel):
    model: ModelConfig
    wsi: WSIConfig = WSIConfig()
    output: OutputConfig = OutputConfig()
    logging: LoggingConfig = LoggingConfig()

    @classmethod  # to explain to wir
    def from_yaml(cls, path: Union[str, Path]) -> "PipelineConfig":
        """Load config from a YAML file, with optional env var overrides."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as f:
            data = yaml.safe_load(f)

        if device := os.environ.get("MODEL_DEVICE"):
            data.setdefault("model", {})["device"] = device
        if model_path := os.environ.get("MODEL_PATH"):
            data.setdefault("model", {})["path"] = model_path

        return cls(**data)

    def prepare_dirs(self) -> None:
        """Ensure output and log directories exist."""
        self.output.dir.mkdir(parents=True, exist_ok=True)
        if self.logging.log_file:
            self.logging.log_file.parent.mkdir(parents=True, exist_ok=True)
