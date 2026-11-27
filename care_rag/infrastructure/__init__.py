"""Infrastructure layer: Concrete PyTorch, Transformers, FAISS, and Dataset adapters."""

import os

# Prevent huggingface_hub hf_xet Windows download stalls and symlink warnings
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
