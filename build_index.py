import os
import json
import argparse
from typing import List
import numpy as np
import faiss
from pypdf import PdfReader
import requests


def read_pdf_text(pdf_path: str) -> List[str]:
    reader = PdfReader(pdf_path)
    pages: List[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return pages


def chunk_text(pages: List[str], chunk_size: int = 800, chunk_overlap: int = 150) -> List[dict]:
    chunks: List[dict] = []
    for page_idx, page_text in enumerate(pages, start=1):
        text = page_text.strip().replace("\r", " ")
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_str = text[start:end]
            if end < len(text):
                last_space = chunk_str.rfind(" ")
                if last_space > 0 and (end - (start + last_space)) < 40:
                    end = start + last_space
                    chunk_str = text[start:end]
            chunks.append({"text": chunk_str, "page": page_idx, "start": start, "end": end})
            if end == len(text):
                break
            start = max(0, end - chunk_overlap)
    return chunks


def ollama_embed(texts: List[str], model: str, base_url: str) -> np.ndarray:
    url = f"{base_url}/api/embeddings"
    vectors = []
    for t in texts:
        resp = requests.post(url, json={"model": model, "prompt": t}, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        vectors.append(data["embedding"])  # { embedding: [...] }
    arr = np.array(vectors, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return (arr / norms).astype("float32")


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine via normalized vectors
    index.add(embeddings)
    return index


def save_index(index: faiss.Index, chunks: List[dict], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(out_dir, "index.faiss")
    meta_path = os.path.join(out_dir, "metadata.jsonl")
    faiss.write_index(index, index_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Saved index -> {index_path}")
    print(f"Saved metadata -> {meta_path}")


def main():
    p = argparse.ArgumentParser(description="Build FAISS index from PDF using Ollama embeddings")
    p.add_argument("--pdf", required=True, help="Path to PDF")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--chunk-size", type=int, default=800)
    p.add_argument("--chunk-overlap", type=int, default=150)
    p.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "embeddinggemma:latest"))
    p.add_argument("--ollama-base-url", default=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"))
    args = p.parse_args()

    print(f"Reading PDF: {args.pdf}")
    pages = read_pdf_text(args.pdf)

    print("Chunking...")
    chunks = chunk_text(pages, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)

    print(f"Embedding {len(chunks)} chunks with {args.embed_model} via Ollama...")
    texts = [c["text"] for c in chunks]
    embs = ollama_embed(texts, model=args.embed_model, base_url=args.ollama_base_url)

    print("Building FAISS index...")
    index = build_faiss_index(embs)

    print("Saving index and metadata...")
    save_index(index, chunks, args.out)


if __name__ == "__main__":
    main()


