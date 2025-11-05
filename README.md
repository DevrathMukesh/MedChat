## RAG Chatbot (FAISS + Ollama)

This project provides a simple, local RAG chatbot over a FAISS index built from PDFs using Ollama models.

### Prerequisites
- macOS (CPU is fine)
- Python 3.10+
- Ollama installed and running (`ollama serve`)

### Setup
```bash
cd /Users/mukeshkumar/Desktop/Faiss
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp env.example .env
```

Edit `.env` if needed:
- `OLLAMA_BASE_URL` (default `http://localhost:11434`)
- `EMBED_MODEL` (default `embeddinggemma:latest`)
- `LLM_MODEL` (default `alibayram/medgemma:latest`)
- `RAG_INDEX_DIR` (defaults to `vectordb`)

### Build an index
```bash
python build_index.py \
  --pdf "/Users/mukeshkumar/Desktop/Faiss/context/The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND.pdf" \
  --out "/Users/mukeshkumar/Desktop/Faiss/vectordb"
```

### Run the chatbot
Interactive:
```bash
python chat.py --index-dir "/Users/mukeshkumar/Desktop/Faiss/vectordb"
```

One-shot:
```bash
python chat.py --index-dir "/Users/mukeshkumar/Desktop/Faiss/vectordb" --once --q "What is anemia?"
```

### Debug mode (retrieval and embedding diagnostics)
Add `--debug` to print:
- Query embedding norm and FAISS index dimension
- Top retrieved chunks with scores, page, and snippet
- Total context length used

Examples:
```bash
python chat.py --index-dir "/Users/mukeshkumar/Desktop/Faiss/vectordb" --once --q "what is fever" --debug
python chat.py --index-dir "/Users/mukeshkumar/Desktop/Faiss/vectordb" --debug
```

### Behavior
- Answers are restricted to the retrieved context. If no relevant context is found, the bot replies: "I don't know. The answer is not present in the provided context."


