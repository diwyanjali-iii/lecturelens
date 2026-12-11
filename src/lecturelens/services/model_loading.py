"""Coordinate initialization of local Hugging Face models across worker threads."""

from threading import Lock

# Lazy imports and checkpoint loading use shared Transformers state.
MODEL_LOAD_LOCK = Lock()
