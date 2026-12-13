"""huefy — фонетическая редупликация русских слов: SFT + LoRA -> GGUF."""

from huefy.phonetics import huefy

__version__ = "0.1.0"

__all__ = ["huefy", "__version__"]