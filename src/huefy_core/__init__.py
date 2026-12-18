"""huefy_core — чистая логика без сетевого I/O и ML."""

from huefy_core.config import DatasetConfig
from huefy_core.dataset import (
    ChatSample,
    PhraseGenerator,
    dataset_meta_path,
    generate_dataset,
)
from huefy_core.morphology import has_juicy_word
from huefy_core.phonetics import huefy

__version__ = "0.1.0"

__all__ = [
    "ChatSample",
    "DatasetConfig",
    "PhraseGenerator",
    "__version__",
    "dataset_meta_path",
    "generate_dataset",
    "has_juicy_word",
    "huefy",
]
