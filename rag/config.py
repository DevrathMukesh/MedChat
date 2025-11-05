from dataclasses import dataclass, field
import os
from dotenv import load_dotenv


load_dotenv()


@dataclass
class EmbeddingConfig:
    # Embeddings via Ollama
    ollama_model: str = os.environ.get("EMBED_MODEL", "embeddinggemma:latest")
    ollama_base_url: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")


@dataclass
class LLMConfig:
    # MedGemma via Ollama
    ollama_model: str = os.environ.get("LLM_MODEL", "alibayram/medgemma:latest")
    ollama_base_url: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")


@dataclass
class RAGConfig:
    index_dir: str = os.environ.get("RAG_INDEX_DIR", os.path.join(os.getcwd(), "vectordb"))
    top_k: int = int(os.environ.get("RAG_TOP_K", "5"))
    max_context_chars: int = int(os.environ.get("RAG_CONTEXT_CHARS", "6000"))
    system_prompt: str = (
        "You are a helpful medical assistant. Use ONLY the provided context to answer the question. "
        "If the answer is not in the context or context is insufficient, say you don't know. "
        "Do not use prior knowledge or make assumptions. "
        "Be comprehensive and structured: prefer short paragraphs, bullet points, and clear headings. "
        "Cite key facts from the context when relevant."
    )


@dataclass
class AppConfig:
    embeddings: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)


