# Public API of the protein_gpt package.
# Exposes the model class and the training entry point for programmatic use.
from .model import GPTTransformer
from .train import train_from_config

__all__ = ["GPTTransformer", "train_from_config"]
