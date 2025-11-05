from .config import AppConfig
from .embeddings import EmbeddingModel
from .retriever import Retriever
from .llm import LLM


class RAGPipeline:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.embedder = EmbeddingModel(cfg.embeddings)
        self.retriever = Retriever(cfg.rag, self.embedder)
        self.llm = LLM(cfg.llm)

    def answer(self, question: str) -> str:
        retrieved = self.retriever.retrieve(question)
        context = self.retriever.build_context(retrieved)
        if not context.strip():
            return "I don't know. The answer is not present in the provided context."
        user = (
            "Answer the user's question using the context.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )
        return self.llm.generate(self.cfg.rag.system_prompt, user)


