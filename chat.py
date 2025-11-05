import argparse
from rich import print
from rag.config import AppConfig
from rag.rag import RAGPipeline


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RAG chatbot over existing FAISS index")
    p.add_argument("--index-dir", default=None, help="Directory containing index.faiss and metadata.jsonl")
    p.add_argument("--top-k", type=int, default=None, help="Top-K retrieved chunks")
    p.add_argument("--once", action="store_true", help="Run a single question passed via --q")
    p.add_argument("--q", default=None, help="Single question when using --once")
    p.add_argument("--debug", action="store_true", help="Print retrieval scores, snippets, and embedding stats")
    return p


def main():
    args = build_arg_parser().parse_args()
    cfg = AppConfig()
    if args.index_dir:
        cfg.rag.index_dir = args.index_dir
    if args.top_k is not None:
        cfg.rag.top_k = args.top_k

    rag = RAGPipeline(cfg)

    if args.once:
        question = args.q or input("Question: ")
        if args.debug:
            # Embedding norm and index dimension
            qvec = rag.embedder.embed([question])
            try:
                index_dim = rag.retriever.index.d
            except Exception:
                index_dim = "?"
            print(f"\n[cyan]Debug: Query vec norm[/cyan]: {float((qvec**2).sum()**0.5):.6f}  [cyan]Index dim[/cyan]: {index_dim}")

            # Retrieved chunks and context size
            retrieved = rag.retriever.retrieve(question)
            context = rag.retriever.build_context(retrieved)
            print("\n[cyan]Debug: Retrieved chunks[/cyan]")
            for i, r in enumerate(retrieved, start=1):
                snippet = (r["text"][:300] + "...") if len(r["text"]) > 300 else r["text"]
                print(f"[{i}] score={r['score']:.4f} page={r.get('page')} len={len(r['text'])}\n{snippet}\n")
            print(f"[cyan]Debug: Context length[/cyan]: {len(context)} characters")
        answer = rag.answer(question)
        print(f"\n[bold]Answer[/bold]:\n{answer}")
        return

    print("[green]RAG chatbot ready. Type 'exit' to quit.[/green]")
    while True:
        q = input("\nYou: ")
        if not q or q.strip().lower() in {"exit", "quit"}:
            break
        if args.debug:
            qvec = rag.embedder.embed([q])
            try:
                index_dim = rag.retriever.index.d
            except Exception:
                index_dim = "?"
            print(f"\n[cyan]Debug: Query vec norm[/cyan]: {float((qvec**2).sum()**0.5):.6f}  [cyan]Index dim[/cyan]: {index_dim}")

            retrieved = rag.retriever.retrieve(q)
            context = rag.retriever.build_context(retrieved)
            print("\n[cyan]Debug: Retrieved chunks[/cyan]")
            for i, r in enumerate(retrieved, start=1):
                snippet = (r["text"][:300] + "...") if len(r["text"]) > 300 else r["text"]
                print(f"[{i}] score={r['score']:.4f} page={r.get('page')} len={len(r['text'])}\n{snippet}\n")
            print(f"[cyan]Debug: Context length[/cyan]: {len(context)} characters")
        a = rag.answer(q)
        print(f"\n[bold]Assistant:[/bold] {a}")


if __name__ == "__main__":
    main()


