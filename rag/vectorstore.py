import json
import os
from typing import List, Tuple, Dict, Any
import faiss
import numpy as np


def load_index(index_dir: str) -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    index_path = os.path.join(index_dir, "index.faiss")
    meta_path = os.path.join(index_dir, "metadata.jsonl")
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"Missing index at {index_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing metadata at {meta_path}")
    index = faiss.read_index(index_path)
    metadata: List[Dict[str, Any]] = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            metadata.append(json.loads(line))
    return index, metadata


def search(index: faiss.Index, query_vec: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
    scores, idxs = index.search(query_vec.astype("float32"), top_k)
    return scores[0], idxs[0]


