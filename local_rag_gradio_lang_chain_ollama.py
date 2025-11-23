"""
Local RAG + Gradio (LangChain + Ollama)
---------------------------------------
Single-file app that:
  • Indexes documents from ./data (recursive) into a FAISS vector store
  • (Optionally) builds a lightweight BM25 index for hybrid search at runtime
  • (Optionally) re-ranks top candidates with a local cross-encoder (bge-reranker)
  • Uses an Ollama-hosted LLM for generation via LangChain's ChatOllama wrapper
  • Presents a Gradio chat UI with adjustable retrieval params and clickable sources

Quickstart
----------
1) Install dependencies (Python 3.10+ recommended):

   pip install -U pip
   pip install -U "langchain>=0.3.0" langchain-community faiss-cpu pypdf python-docx unstructured
   pip install -U sentence-transformers gradio
   # Optional, for PPTX & HTML:
   pip install -U python-pptx beautifulsoup4 lxml html2text
   # Optional, for re-ranking (recommended if you have CPU/GPU headroom):
   pip install -U sentence-transformers  # (already listed) downloads cross-encoder model on first use

2) Make a folder named ./data and drop your PDFs, DOCX, TXT, and MD files there (recursively is fine).

3) Run Ollama locally with a model you like (e.g., Llama 3.1 8B or Qwen 2.5 7B):

   ollama pull llama3.1:8b
   # or
   ollama pull qwen2.5:7b

4) Launch the app (the first run builds the vector store):

   python rag_gradio.py --reindex
   # later runs can be just
   python rag_gradio.py

5) Open the Gradio link shown in the console.

Environment variables (optional)
--------------------------------
  OLLAMA_MODEL:     e.g., "llama3.1:8b" (default) or "qwen2.5:7b"
  EMBED_MODEL:      e.g., "BAAI/bge-base-en-v1.5" (default, upgraded for better retrieval)
  RERANK_MODEL:     e.g., "BAAI/bge-reranker-large" (default)
  CHUNK_SIZE:       Default: 800 (optimized for precise matching)
  CHUNK_OVERLAP:    Default: 200 (increased for better context continuity)
  DEFAULT_TOP_K:    Default: 10 (number of results to return)
  DEFAULT_MMR_K:    Default: 30 (MMR diversity fetch size)
  DEFAULT_HYBRID:   Default: true (enable hybrid vector + BM25 search)
  DEFAULT_RERANK:   Default: true (enable cross-encoder reranking)
  RERANK_POOL_SIZE: Default: 30 (larger pool for better reranking)

Notes
-----
• FAISS store persists to ./vectorstore. Delete that folder or run with --reindex to rebuild.
• BM25 index is built in-memory on startup from the persisted chunks for hybrid retrieval.
• Cross-encoder re-ranking is optional; it can be toggled in the UI.
• This file intentionally avoids heavyweight unstructured-io dependencies for exotic file types; add/loaders as needed.
"""

from __future__ import annotations
import os
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple

import gradio as gr

# LangChain core & community
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# Retrieval helpers
from langchain_community.retrievers import BM25Retriever

# Loaders (minimal set; extend as you wish)
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredMarkdownLoader

# Optional loaders
try:
    from langchain_community.document_loaders import Docx2txtLoader
    HAS_DOCX = True
except Exception:
    HAS_DOCX = False

try:
    from langchain_community.document_loaders import UnstructuredPowerPointLoader
    HAS_PPTX = True
except Exception:
    HAS_PPTX = False

# Optional cross-encoder re-ranker
try:
    from sentence_transformers import CrossEncoder
    HAS_RERANK = True
except Exception:
    HAS_RERANK = False


# -----------------------------
# Configuration
# -----------------------------
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
VS_DIR = ROOT / "vectorstore"

# Configurable via environment variables for easy tuning
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "10"))
DEFAULT_MMR_K = int(os.getenv("DEFAULT_MMR_K", "30"))
DEFAULT_HYBRID = os.getenv("DEFAULT_HYBRID", "true").lower() in ("true", "1", "yes")
DEFAULT_RERANK = os.getenv("DEFAULT_RERANK", "true").lower() in ("true", "1", "yes")
RERANK_POOL_SIZE = int(os.getenv("RERANK_POOL_SIZE", "30"))
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-base-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-large")


# -----------------------------
# Utilities
# -----------------------------

def human_path(p: str | Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except Exception:
        return str(p)


def load_documents(data_dir: Path) -> List[Document]:
    """Recursively load documents from data_dir using basic loaders.
    Extend here for more file types if needed.
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    docs: List[Document] = []

    for path in data_dir.rglob("*"):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        try:
            if ext in [".txt", ".log"]:
                loader = TextLoader(str(path), encoding="utf-8")
            elif ext in [".md", ".markdown"]:
                loader = UnstructuredMarkdownLoader(str(path))
            elif ext == ".pdf":
                loader = PyPDFLoader(str(path))
            elif ext in [".docx", ".doc"] and HAS_DOCX:
                loader = Docx2txtLoader(str(path))
            elif ext in [".pptx", ".ppt"] and HAS_PPTX:
                loader = UnstructuredPowerPointLoader(str(path))
            else:
                # Skip unknown types silently; you can add more loaders here
                continue

            file_docs = loader.load()
            # Attach file path metadata
            for d in file_docs:
                d.metadata = d.metadata or {}
                d.metadata.setdefault("source", human_path(path))
            docs.extend(file_docs)
        except Exception as e:
            print(f"[WARN] Failed to load {path}: {e}")

    return docs


def chunk_documents(docs: List[Document], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Document]:
    """Chunk documents with sentence-aware splitting for better context preservation."""
    # Enhanced separators that respect sentence and paragraph boundaries
    # Prioritizes natural breaks: paragraphs -> sentences -> clauses -> words
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        add_start_index=True,
        separators=[
            "\n\n",          # Paragraph breaks (highest priority)
            "\n",            # Line breaks
            ". ",            # Sentence ends with period
            "! ",            # Sentence ends with exclamation
            "? ",            # Sentence ends with question
            "; ",            # Clause separators
            ", ",            # Comma separators
            " ",             # Word boundaries
            ""               # Character-level fallback
        ],
        length_function=len,
        is_separator_regex=False,
    )
    return splitter.split_documents(docs)


def build_vectorstore(chunks: List[Document], embed_model_name: str = EMBED_MODEL) -> FAISS:
    embeddings = HuggingFaceEmbeddings(model_name=embed_model_name)
    vs = FAISS.from_documents(chunks, embeddings)
    return vs


def save_vectorstore(vs: FAISS, out_dir: Path = VS_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(out_dir))


def load_vectorstore(embed_model_name: str = EMBED_MODEL, in_dir: Path = VS_DIR) -> FAISS:
    embeddings = HuggingFaceEmbeddings(model_name=embed_model_name)
    vs = FAISS.load_local(str(in_dir), embeddings, allow_dangerous_deserialization=True)
    return vs


def reciprocal_rank_fusion(results_lists: List[List[Tuple[int, float]]], k: int = 60) -> Dict[int, float]:
    """Merge ranked lists by RRF. Each list contains tuples of (doc_idx, score).
    Returns dict {doc_idx: fused_score}.
    """
    fused: Dict[int, float] = {}
    for lst in results_lists:
        for rank, (idx, _score) in enumerate(lst, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


def build_bm25(chunks: List[Document]) -> BM25Retriever:
    return BM25Retriever.from_documents(chunks)


# Cache the cross-encoder model to avoid reloading
_cross_encoder_cache = None

def cross_encoder_rerank(query: str, candidates: List[Document], model_name: str = RERANK_MODEL) -> List[Document]:
    if not HAS_RERANK or not candidates:
        return candidates

    global _cross_encoder_cache
    if _cross_encoder_cache is None:
        _cross_encoder_cache = CrossEncoder(model_name)

    pairs = [[query, d.page_content] for d in candidates]
    scores = _cross_encoder_cache.predict(pairs)
    scored = list(zip(candidates, scores))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [d for d, _s in scored]


# -----------------------------
# LLM + Prompt
# -----------------------------
SYSTEM_PROMPT = (
    "You are a precise assistant for document Q&A. "
    "Use the provided context snippets to answer the question. "
    "If the answer isn't explicitly supported by the context, say you don't have enough information. "
    "Cite sources as [file:page_or_idx] inline when relevant."
)

PROMPT_TMPL = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Question: {question}\n\nContext:\n{context}\n\nAnswer concisely and include citations to sources when you use them."),
])


def render_context(docs: List[Document]) -> str:
    out_lines = []
    for i, d in enumerate(docs):
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", d.metadata.get("page_number"))
        tag = f"[{src}:{page}]" if page is not None else f"[{src}:{i}]"
        out_lines.append(f"{tag} {d.page_content}")
    return "\n\n".join(out_lines)


def generate_answer(llm: ChatOllama, question: str, context_docs: List[Document]) -> str:
    context_text = render_context(context_docs)
    messages = PROMPT_TMPL.format_messages(question=question, context=context_text)
    resp = llm.invoke(messages)
    return resp.content if hasattr(resp, "content") else str(resp)


# -----------------------------
# App runtime state
# -----------------------------
class RagApp:
    def __init__(self):
        self.vs: FAISS | None = None
        self.bm25: BM25Retriever | None = None
        self.chunks: List[Document] | None = None
        self.llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.2)

    # Indexing
    def build_or_load(self, reindex: bool = False) -> str:
        VS_DIR.mkdir(parents=True, exist_ok=True)
        state_msg = []

        if reindex or not (VS_DIR / "index.faiss").exists():
            state_msg.append("Indexing documents…")
            docs = load_documents(DATA_DIR)
            self.chunks = chunk_documents(docs)
            self.vs = build_vectorstore(self.chunks)
            save_vectorstore(self.vs)
            state_msg.append(f"Indexed {len(self.chunks)} chunks from {len(docs)} docs.")
        else:
            state_msg.append("Loading existing vector store…")
            self.vs = load_vectorstore()

        # Ensure we have chunks for BM25; if we loaded VS, reconstruct chunks from vector store docs
        if self.chunks is None:
            # FAISS doesn't expose docs directly; but LangChain's FAISS stores them
            try:
                self.chunks = self.vs.docstore._dict.values()  # type: ignore
                self.chunks = list(self.chunks)  # convert to list
            except Exception:
                self.chunks = []

        # Build BM25 in-memory for hybrid search
        if self.chunks:
            self.bm25 = build_bm25(self.chunks)
            state_msg.append("BM25 index ready for hybrid search.")
        else:
            state_msg.append("No chunks available for BM25.")

        return "\n".join(state_msg)

    # Retrieval
    def retrieve(self, query: str, top_k: int, mmr_k: int, use_hybrid: bool, use_rerank: bool) -> List[Document]:
        assert self.vs is not None, "Vector store not ready"
        # Vector search with MMR
        retriever = self.vs.as_retriever(search_type="mmr", search_kwargs={"k": top_k, "fetch_k": mmr_k})
        vec_docs = retriever.invoke(query)

        if use_hybrid and self.bm25 is not None:
            bm25_docs = self.bm25.invoke(query)

            # Build index mapping from doc identity -> int idx (for RRF)
            id_to_idx: Dict[str, int] = {}
            for i, d in enumerate(self.chunks):
                # A naive id key: source + (page or start index)
                src = d.metadata.get("source", "")
                page = d.metadata.get("page", d.metadata.get("page_number", d.metadata.get("start_index", "")))
                key = f"{src}::{page}::{hash(d.page_content[:120])}"
                id_to_idx[key] = i

            def rank_list(ds: List[Document]) -> List[Tuple[int, float]]:
                out = []
                for rank, d in enumerate(ds, start=1):
                    src = d.metadata.get("source", "")
                    page = d.metadata.get("page", d.metadata.get("page_number", d.metadata.get("start_index", "")))
                    key = f"{src}::{page}::{hash(d.page_content[:120])}"
                    idx = id_to_idx.get(key, hash(key) % (10**9))
                    out.append((idx, float(max(0.0, 1.0 - 0.01 * rank))))
                return out

            fused_scores = reciprocal_rank_fusion([rank_list(vec_docs), rank_list(bm25_docs)])
            # Pick top_k unique documents by fused score
            idx_to_doc = {i: self.chunks[i] for i in range(len(self.chunks))}
            fused_sorted = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
            fused_docs = []
            seen = set()
            for idx, _score in fused_sorted:
                d = idx_to_doc.get(idx)
                if d is None:
                    continue
                key = (d.metadata.get("source"), d.metadata.get("page", d.metadata.get("page_number")), hash(d.page_content[:120]))
                if key in seen:
                    continue
                fused_docs.append(d)
                seen.add(key)
                if len(fused_docs) >= top_k:
                    break
            candidates = fused_docs
        else:
            candidates = vec_docs

        if use_rerank and HAS_RERANK:
            # Re-rank a larger pool for better quality
            pool_size = min(len(candidates), max(top_k * 3, RERANK_POOL_SIZE))
            pool = candidates[:pool_size]
            reranked = cross_encoder_rerank(query, pool)
            return reranked[:top_k]
        return candidates[:top_k]

    # QA
    def answer(self, question: str, top_k: int = DEFAULT_TOP_K, mmr_k: int = DEFAULT_MMR_K,
               use_hybrid: bool = DEFAULT_HYBRID, use_rerank: bool = DEFAULT_RERANK) -> Tuple[str, List[Dict[str, Any]]]:
        docs = self.retrieve(question, top_k, mmr_k, use_hybrid, use_rerank)
        answer = generate_answer(self.llm, question, docs)
        sources = []
        for i, d in enumerate(docs, start=1):
            src = d.metadata.get("source", "unknown")
            page = d.metadata.get("page", d.metadata.get("page_number"))
            sources.append({
                "rank": i,
                "source": src,
                "page": page,
                "preview": d.page_content[:280].replace("\n", " ") + ("…" if len(d.page_content) > 280 else ""),
            })
        return answer, sources


# -----------------------------
# Gradio UI
# -----------------------------
app_state = RagApp()

def ui_bootstrap(reindex: bool):
    try:
        msg = app_state.build_or_load(reindex=reindex)
    except Exception as e:
        msg = f"Error: {e}"
    return msg


def ui_chat(history: List[Dict[str, str]], message: str, top_k: int, mmr_k: int, hybrid: bool, rerank: bool):
    if not message or not message.strip():
        return history, gr.update(value="")
    history = history or []
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": "…thinking…"})

    try:
        answer, sources = app_state.answer(message, top_k=top_k, mmr_k=mmr_k, use_hybrid=hybrid, use_rerank=rerank)
        # Format sources as clickable-ish text
        src_lines = [f"{s['rank']}. {s['source']}{(' — p.' + str(s['page'])) if s['page'] is not None else ''}\n   {s['preview']}" for s in sources]
        src_block = "\n\nSources:\n" + "\n\n".join(src_lines) if src_lines else ""
        bot_msg = answer + ("\n\n---\n" + src_block if src_block else "")
    except Exception as e:
        bot_msg = f"Error while answering: {e}"

    history[-1]["content"] = bot_msg
    return history, gr.update(value="")


def build_demo():
    with gr.Blocks(title="Local RAG (LangChain + Ollama)") as demo:
        gr.Markdown("""
        # 🔎 Local RAG (LangChain + Ollama)
        1. Click **Re/Load Index** to build or load the vector store.
        2. Ask a question about the documents in `./data`.
        3. Tweak retrieval knobs for quality/performance tradeoffs.
        """)

        with gr.Row():
            reindex_chk = gr.Checkbox(label="Force reindex on (re)load", value=False)
            load_btn = gr.Button("Re/Load Index", variant="primary")
            status = gr.Markdown("Index not loaded yet.")

        with gr.Row():
            topk = gr.Slider(1, 20, value=DEFAULT_TOP_K, step=1, label="Top-k results")
            mmrk = gr.Slider(4, 64, value=DEFAULT_MMR_K, step=1, label="MMR fetch_k (higher = more diverse)")
        with gr.Row():
            hybrid = gr.Checkbox(label="Hybrid (Vector + BM25)", value=DEFAULT_HYBRID)
            rerank = gr.Checkbox(label="Cross-encoder re-ranking", value=DEFAULT_RERANK)

        chat = gr.Chatbot(height=420, type='messages')
        msg = gr.Textbox(placeholder="Ask about your documents…", lines=2)
        send = gr.Button("Send")

        def _load(reindex):
            return ui_bootstrap(bool(reindex))

        load_btn.click(_load, inputs=[reindex_chk], outputs=[status])
        send.click(ui_chat, inputs=[chat, msg, topk, mmrk, hybrid, rerank], outputs=[chat, msg])
        msg.submit(ui_chat, inputs=[chat, msg, topk, mmrk, hybrid, rerank], outputs=[chat, msg])

    return demo


# -----------------------------
# CLI Entrypoint
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local RAG + Gradio (LangChain + Ollama)")
    parser.add_argument("--reindex", action="store_true", help="Force rebuild of the vector store before starting UI")
    parser.add_argument("--share", action="store_true", help="Gradio share link")
    args = parser.parse_args()

    # Preload index if requested
    msg = ui_bootstrap(args.reindex)
    print(msg)

    demo = build_demo()
    demo.launch(share=args.share)
