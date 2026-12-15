"""Resolve a propagation backend only when inference is requested."""

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from .base import PropagationModel
from .sam2 import SAM2Config


@dataclass(frozen=True)
class AdapterConfig:
    backend: str
    checkpoint: Path
    options: dict

    def __post_init__(self):
        module, _, factory = self.backend.partition(":")
        if not factory.isidentifier() or not all(p.isidentifier() for p in module.split(".")):
            raise ValueError("A custom propagation backend requires module:factory.")
        if not isinstance(self.options, dict):
            raise ValueError("Propagation adapter options must be a mapping.")


def parse_model(settings: dict) -> SAM2Config | AdapterConfig:
    if "backend" in settings:
        return AdapterConfig(**settings)
    return SAM2Config(**settings)


def build_model(config: SAM2Config | AdapterConfig) -> PropagationModel:
    if isinstance(config, SAM2Config):
        from .sam2 import SAM2Propagator

        return SAM2Propagator(config)
    module, factory = config.backend.split(":")
    return getattr(import_module(module), factory)(config.checkpoint, config.options)
