from typing import List
import numpy as np
import requests
from .config import EmbeddingConfig


class EmbeddingModel:
    def __init__(self, cfg: EmbeddingConfig):
        self.cfg = cfg

    def embed(self, texts: List[str]) -> np.ndarray:
        url = f"{self.cfg.ollama_base_url}/api/embeddings"
        vectors: List[List[float]] = []
        for t in texts:
            resp = requests.post(url, json={"model": self.cfg.ollama_model, "prompt": t}, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            vectors.append(data["embedding"])  # Ollama returns { embedding: [...] }
        arr = np.array(vectors, dtype="float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return (arr / norms).astype("float32")


