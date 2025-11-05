from typing import Dict, Any, List
from .config import RAGConfig
from .embeddings import EmbeddingModel
from .vectorstore import load_index, search


class Retriever:
    def __init__(self, cfg: RAGConfig, embedder: EmbeddingModel):
        self.cfg = cfg
        self.embedder = embedder
        self.index, self.metadata = load_index(cfg.index_dir)

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        qvec = self.embedder.embed([query])
        scores, idxs = search(self.index, qvec, self.cfg.top_k)
        results: List[Dict[str, Any]] = []
        for s, i in zip(scores, idxs):
            if int(i) == -1:
                continue
            m = self.metadata[int(i)]
            results.append({
                "score": float(s),
                "text": m["text"],
                "page": m.get("page"),
                "start": m.get("start"),
                "end": m.get("end"),
            })
        return results

    def build_context(self, retrieved: List[Dict[str, Any]]) -> str:
        context_parts: List[str] = []
        used = 0
        for r in retrieved:
            t = r["text"].strip().replace("\n", " ")
            if used + len(t) > self.cfg.max_context_chars:
                break
            context_parts.append(t)
            used += len(t)
        return "\n\n".join(context_parts)


