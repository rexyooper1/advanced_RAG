"""
Local RAG + Gradio (LangChain + Ollama) with VLM OCR
-----------------------------------------------------
Single-file app that:
  • Indexes documents from ./data (recursive) into a FAISS vector store
  • Uses VLM OCR models for scanned PDFs, images, and complex layouts
  • (Optionally) builds a lightweight BM25 index for hybrid search at runtime
  • (Optionally) re-ranks top candidates with a local cross-encoder (bge-reranker)
  • Uses multimodal embeddings for better semantic understanding
  • Uses an Ollama-hosted LLM for generation via LangChain's ChatOllama wrapper
  • Presents a Gradio chat UI with adjustable retrieval params and clickable sources

Quickstart
----------
1) Install dependencies (Python 3.10+ recommended):

   pip install -U pip
   pip install -U "langchain>=0.3.0" langchain-community faiss-cpu pypdf python-docx unstructured
   pip install -U sentence-transformers gradio
   # For VLM OCR and multimodal embeddings:
   pip install -U transformers torch torchvision Pillow pdf2image
   # Note: pdf2image requires poppler-utils (system dependency)
   #   Windows: Download from https://github.com/oschwartz10612/poppler-windows/releases
   #   Linux: sudo apt-get install poppler-utils
   #   macOS: brew install poppler
   # Optional, for PPTX & HTML:
   pip install -U python-pptx beautifulsoup4 lxml html2text
   # Optional, for re-ranking (recommended if you have CPU/GPU headroom):
   pip install -U sentence-transformers  # (already listed) downloads cross-encoder model on first use

2) Make a folder named ./data and drop your PDFs, DOCX, TXT, MD, and image files (.jpg, .png, etc.) there (recursively is fine).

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
  OLLAMA_MODEL:          e.g., "llama3.1:8b" (default) or "qwen2.5:7b"
  MULTIMODAL_EMBED_MODEL: e.g., "sentence-transformers/clip-ViT-B-32" (default) or "BAAI/bge-m3"
  VLM_MODEL:            e.g., "nanonets/Nanonets-OCR2-3B" (default) or "deepseek-ai/DeepSeek-OCR"
  USE_VLM_FOR_PDF:      "auto" (default, auto-detect), "true" (force), or "false" (disable)
  USE_VLM_FOR_IMAGES:   "true" (default) or "false" to enable/disable image OCR
  VLM_DEVICE:           "cuda" or "cpu" (auto-detected)
  RERANK_MODEL:         e.g., "BAAI/bge-reranker-large"

Notes
-----
• FAISS store persists to ./vectorstore. Delete that folder or run with --reindex to rebuild.
• BM25 index is built in-memory on startup from the persisted chunks for hybrid retrieval.
• Cross-encoder re-ranking is optional; it can be toggled in the UI.
• VLM OCR models require significant memory (4-8GB+ RAM/VRAM). GPU recommended for faster processing.
• Multimodal embeddings improve retrieval quality but may require more memory than text-only embeddings.
• PDFs are auto-detected as scanned vs text-based; images always use VLM OCR when enabled.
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
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.embeddings import Embeddings

# Optional HuggingFace embeddings (for fallback)
try:
    from langchain_huggingface import HuggingFaceEmbeddings
    HAS_HUGGINGFACE_EMBED = True
except ImportError:
    HAS_HUGGINGFACE_EMBED = False
    HuggingFaceEmbeddings = None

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

# VLM OCR components
try:
    from transformers import AutoProcessor, AutoModelForVision2Seq
    from PIL import Image
    import torch
    HAS_VLM = True
except Exception:
    HAS_VLM = False

# PDF to image conversion
try:
    from pdf2image import convert_from_path
    HAS_PDF2IMAGE = True
except Exception:
    HAS_PDF2IMAGE = False

# Multimodal embeddings
try:
    from sentence_transformers import SentenceTransformer
    HAS_MULTIMODAL_EMBED = True
except Exception:
    HAS_MULTIMODAL_EMBED = False


# -----------------------------
# Configuration
# -----------------------------
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
VS_DIR = ROOT / "vectorstore"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180
DEFAULT_TOP_K = 6
DEFAULT_MMR_K = 24
DEFAULT_HYBRID = True
DEFAULT_RERANK = False
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-large")

# VLM OCR configuration
VLM_MODEL = os.getenv("VLM_MODEL", "nanonets/Nanonets-OCR2-3B")
MULTIMODAL_EMBED_MODEL = os.getenv("MULTIMODAL_EMBED_MODEL", "sentence-transformers/clip-ViT-B-32")
USE_VLM_FOR_PDF = os.getenv("USE_VLM_FOR_PDF", "auto")  # "auto", "true", "false"
USE_VLM_FOR_IMAGES = os.getenv("USE_VLM_FOR_IMAGES", "true").lower() in ("true", "1", "yes")
VLM_DEVICE = os.getenv("VLM_DEVICE", "cuda" if (HAS_VLM and torch.cuda.is_available()) else "cpu")


# -----------------------------
# VLM OCR Processor
# -----------------------------

class VLMOCRProcessor:
    """Processor for VLM-based OCR on images and PDFs."""
    
    def __init__(self, model_name: str = VLM_MODEL, device: str = VLM_DEVICE):
        if not HAS_VLM:
            raise ImportError("transformers and torch are required for VLM OCR")
        self.model_name = model_name
        self.device = device
        self.processor = None
        self.model = None
        self._initialized = False
    
    def _initialize(self):
        """Lazy initialization of model to avoid loading if not used."""
        if self._initialized:
            return
        try:
            print(f"[VLM] Loading OCR model: {self.model_name} on {self.device}")
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            self.model.to(self.device)
            self.model.eval()
            self._initialized = True
            print(f"[VLM] Model loaded successfully")
        except Exception as e:
            print(f"[WARN] Failed to load VLM model {self.model_name}: {e}")
            raise
    
    def process_image(self, image_path: str | Path, prompt: str = "Extract all text from this image. Preserve the layout and structure.") -> str:
        """Process a single image file with VLM OCR."""
        if not HAS_VLM:
            raise ImportError("VLM dependencies not available")
        self._initialize()
        
        try:
            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=image, text=prompt, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                generated_ids = self.model.generate(**inputs, max_new_tokens=2048)
            
            generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            return generated_text.strip()
        except Exception as e:
            print(f"[WARN] VLM OCR failed for {image_path}: {e}")
            raise
    
    def process_pdf_pages(self, pdf_path: str | Path, prompt: str = "Extract all text from this page. Preserve the layout, tables, and structure.") -> List[Tuple[int, str]]:
        """Process PDF pages and return list of (page_num, text) tuples."""
        if not HAS_PDF2IMAGE:
            raise ImportError("pdf2image is required for PDF processing")
        if not HAS_VLM:
            raise ImportError("VLM dependencies not available")
        
        self._initialize()
        
        try:
            images = convert_from_path(str(pdf_path))
            results = []
            
            for page_num, image in enumerate(images, start=1):
                try:
                    inputs = self.processor(images=image, text=prompt, return_tensors="pt")
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    
                    with torch.no_grad():
                        generated_ids = self.model.generate(**inputs, max_new_tokens=2048)
                    
                    generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                    results.append((page_num, generated_text.strip()))
                except Exception as e:
                    print(f"[WARN] Failed to process page {page_num} of {pdf_path}: {e}")
                    results.append((page_num, ""))
            
            return results
        except Exception as e:
            print(f"[WARN] VLM OCR failed for PDF {pdf_path}: {e}")
            raise


# Global VLM processor instance (lazy-loaded)
_vlm_processor: VLMOCRProcessor | None = None

def get_vlm_processor() -> VLMOCRProcessor | None:
    """Get or create the global VLM processor instance."""
    global _vlm_processor
    if not HAS_VLM:
        return None
    if _vlm_processor is None:
        try:
            _vlm_processor = VLMOCRProcessor(model_name=VLM_MODEL, device=VLM_DEVICE)
        except Exception as e:
            print(f"[WARN] Could not initialize VLM processor: {e}")
            return None
    return _vlm_processor


# -----------------------------
# Utilities
# -----------------------------

def human_path(p: str | Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except Exception:
        return str(p)


def is_scanned_pdf(pdf_path: str | Path) -> bool:
    """Detect if PDF is scanned/image-based (requires VLM) vs text-based.
    Returns True if likely scanned, False if text-based, None if can't determine.
    """
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf_path))
        if len(reader.pages) == 0:
            return False
        
        # Check first page for text content
        first_page = reader.pages[0]
        text = first_page.extract_text().strip()
        
        # If very little text extracted, likely scanned
        if len(text) < 50:
            return True
        
        # Check if text extraction seems reasonable (has spaces, reasonable length)
        if len(text.split()) < 5:
            return True
        
        return False
    except Exception:
        # If we can't determine, assume it might need VLM
        return True


def load_with_vlm_ocr(path: Path, processor: VLMOCRProcessor) -> List[Document]:
    """Load document using VLM OCR. Handles both images and PDFs."""
    docs = []
    ext = path.suffix.lower()
    source_path = human_path(path)
    
    try:
        if ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]:
            # Single image file
            if not USE_VLM_FOR_IMAGES:
                print(f"[SKIP] Image VLM processing disabled for {path}")
                return []
            
            print(f"[VLM] Processing image: {path}")
            text = processor.process_image(path)
            if text:
                doc = Document(
                    page_content=text,
                    metadata={"source": source_path, "page": 0, "processing": "vlm_ocr"}
                )
                docs.append(doc)
        
        elif ext == ".pdf":
            # PDF file - process each page
            print(f"[VLM] Processing PDF with OCR: {path}")
            page_results = processor.process_pdf_pages(path)
            for page_num, text in page_results:
                if text:  # Only add non-empty pages
                    doc = Document(
                        page_content=text,
                        metadata={"source": source_path, "page": page_num, "processing": "vlm_ocr"}
                    )
                    docs.append(doc)
        
        return docs
    except Exception as e:
        print(f"[WARN] VLM OCR failed for {path}: {e}")
        return []


def load_documents(data_dir: Path) -> List[Document]:
    """Recursively load documents from data_dir using hybrid approach:
    - Text files (.txt, .md, .log) → traditional text loaders
    - PDFs → try text extraction first, fallback to VLM OCR if scanned/image-based
    - Images (.jpg, .png, etc.) → VLM OCR only
    - DOCX/PPTX → traditional loaders (may add VLM option later)
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    docs: List[Document] = []
    vlm_processor = get_vlm_processor() if (HAS_VLM and (USE_VLM_FOR_PDF or USE_VLM_FOR_IMAGES)) else None
    
    # Track processing stats
    stats = {"text": 0, "vlm": 0, "failed": 0}

    for path in data_dir.rglob("*"):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        
        try:
            # Image files - use VLM OCR
            if ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]:
                if vlm_processor and USE_VLM_FOR_IMAGES:
                    file_docs = load_with_vlm_ocr(path, vlm_processor)
                    if file_docs:
                        docs.extend(file_docs)
                        stats["vlm"] += 1
                    else:
                        stats["failed"] += 1
                else:
                    print(f"[SKIP] Image file {path} - VLM not available or disabled")
                    stats["failed"] += 1
            
            # Text files - traditional loaders
            elif ext in [".txt", ".log"]:
                loader = TextLoader(str(path), encoding="utf-8")
                file_docs = loader.load()
                for d in file_docs:
                    d.metadata = d.metadata or {}
                    d.metadata.setdefault("source", human_path(path))
                    d.metadata.setdefault("processing", "text_loader")
                docs.extend(file_docs)
                stats["text"] += 1
            
            elif ext in [".md", ".markdown"]:
                loader = UnstructuredMarkdownLoader(str(path))
                file_docs = loader.load()
                for d in file_docs:
                    d.metadata = d.metadata or {}
                    d.metadata.setdefault("source", human_path(path))
                    d.metadata.setdefault("processing", "text_loader")
                docs.extend(file_docs)
                stats["text"] += 1
            
            # PDFs - hybrid approach
            elif ext == ".pdf":
                use_vlm = False
                
                # Determine if we should use VLM
                pdf_vlm_setting = USE_VLM_FOR_PDF.lower() if isinstance(USE_VLM_FOR_PDF, str) else str(USE_VLM_FOR_PDF)
                if pdf_vlm_setting == "auto":
                    # Auto-detect: try text extraction first, fallback to VLM if scanned
                    try:
                        loader = PyPDFLoader(str(path))
                        test_docs = loader.load()
                        # Check if text extraction worked well
                        if test_docs and any(len(d.page_content.strip()) > 50 for d in test_docs):
                            # Text extraction worked, use it
                            file_docs = test_docs
                            use_vlm = False
                        else:
                            # Likely scanned, use VLM
                            use_vlm = True if vlm_processor else False
                    except Exception:
                        # Text extraction failed, try VLM
                        use_vlm = True if vlm_processor else False
                elif pdf_vlm_setting in ("true", "1", "yes"):
                    # Force VLM
                    use_vlm = True if vlm_processor else False
                else:
                    # Force text extraction
                    use_vlm = False
                
                if use_vlm and vlm_processor:
                    # Use VLM OCR
                    file_docs = load_with_vlm_ocr(path, vlm_processor)
                    if file_docs:
                        docs.extend(file_docs)
                        stats["vlm"] += 1
                    else:
                        # Fallback to text extraction
                        try:
                            loader = PyPDFLoader(str(path))
                            file_docs = loader.load()
                            for d in file_docs:
                                d.metadata = d.metadata or {}
                                d.metadata.setdefault("source", human_path(path))
                                d.metadata.setdefault("processing", "text_loader_fallback")
                            docs.extend(file_docs)
                            stats["text"] += 1
                        except Exception as e:
                            print(f"[WARN] Both VLM and text extraction failed for {path}: {e}")
                            stats["failed"] += 1
                else:
                    # Use traditional text extraction
                    loader = PyPDFLoader(str(path))
                    file_docs = loader.load()
                    for d in file_docs:
                        d.metadata = d.metadata or {}
                        d.metadata.setdefault("source", human_path(path))
                        d.metadata.setdefault("processing", "text_loader")
                    docs.extend(file_docs)
                    stats["text"] += 1
            
            # DOCX/PPTX - traditional loaders
            elif ext in [".docx", ".doc"] and HAS_DOCX:
                loader = Docx2txtLoader(str(path))
                file_docs = loader.load()
                for d in file_docs:
                    d.metadata = d.metadata or {}
                    d.metadata.setdefault("source", human_path(path))
                    d.metadata.setdefault("processing", "text_loader")
                docs.extend(file_docs)
                stats["text"] += 1
            
            elif ext in [".pptx", ".ppt"] and HAS_PPTX:
                loader = UnstructuredPowerPointLoader(str(path))
                file_docs = loader.load()
                for d in file_docs:
                    d.metadata = d.metadata or {}
                    d.metadata.setdefault("source", human_path(path))
                    d.metadata.setdefault("processing", "text_loader")
                docs.extend(file_docs)
                stats["text"] += 1
            
            else:
                # Skip unknown types silently
                continue

        except Exception as e:
            print(f"[WARN] Failed to load {path}: {e}")
            stats["failed"] += 1

    # Print summary
    print(f"[INFO] Document loading summary: {stats['text']} text-loaded, {stats['vlm']} VLM-processed, {stats['failed']} failed")
    return docs


def chunk_documents(docs: List[Document], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Document]:
    """Chunk documents while preserving VLM-extracted structure metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        add_start_index=True,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    
    # Preserve processing metadata from VLM OCR
    for chunk in chunks:
        # If source document had VLM processing, preserve that info
        if "processing" not in chunk.metadata:
            chunk.metadata.setdefault("processing", "text_loader")
    
    return chunks


class MultimodalEmbeddings:
    """Wrapper for multimodal embeddings that supports both text queries and document embeddings."""
    
    def __init__(self, model_name: str = MULTIMODAL_EMBED_MODEL):
        if not HAS_MULTIMODAL_EMBED:
            # Fallback to text-only embeddings
            if HAS_HUGGINGFACE_EMBED and HuggingFaceEmbeddings:
                print("[WARN] Multimodal embeddings not available, falling back to text-only")
                self.embedder = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
                self.is_multimodal = False
            else:
                raise ImportError(
                    "Neither multimodal embeddings nor HuggingFace embeddings are available. "
                    "Please install: pip install sentence-transformers langchain-huggingface"
                )
        else:
            try:
                # Use CLIP-based model from sentence-transformers
                print(f"[EMBED] Loading multimodal embedding model: {model_name}")
                self.embedder = SentenceTransformer(model_name)
                self.is_multimodal = True
                print(f"[EMBED] Multimodal embeddings loaded successfully")
            except Exception as e:
                print(f"[WARN] Failed to load multimodal model {model_name}, falling back to text-only: {e}")
                self.embedder = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
                self.is_multimodal = False
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents (text). For multimodal, this embeds the text content."""
        if self.is_multimodal:
            # CLIP can embed text directly
            embeddings = self.embedder.encode(texts, convert_to_numpy=True)
            return embeddings.tolist()
        else:
            # Text-only fallback
            return self.embedder.embed_documents(texts)
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a query text."""
        if self.is_multimodal:
            embedding = self.embedder.encode([text], convert_to_numpy=True)[0]
            return embedding.tolist()
        else:
            # Text-only fallback
            return self.embedder.embed_query(text)


class LangChainMultimodalEmbeddings(Embeddings):
    """LangChain-compatible wrapper for multimodal embeddings."""
    
    def __init__(self, wrapper: MultimodalEmbeddings):
        super().__init__()
        self.wrapper = wrapper
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple documents."""
        return self.wrapper.embed_documents(texts)
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        return self.wrapper.embed_query(text)


def build_vectorstore(chunks: List[Document], embed_model_name: str = MULTIMODAL_EMBED_MODEL) -> FAISS:
    """Build FAISS vector store with multimodal embeddings."""
    embeddings_wrapper = MultimodalEmbeddings(model_name=embed_model_name)
    embeddings = LangChainMultimodalEmbeddings(embeddings_wrapper)
    vs = FAISS.from_documents(chunks, embeddings)
    return vs


def save_vectorstore(vs: FAISS, out_dir: Path = VS_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(out_dir))


def load_vectorstore(embed_model_name: str = MULTIMODAL_EMBED_MODEL, in_dir: Path = VS_DIR) -> FAISS:
    """Load FAISS vector store with multimodal embeddings."""
    embeddings_wrapper = MultimodalEmbeddings(model_name=embed_model_name)
    embeddings = LangChainMultimodalEmbeddings(embeddings_wrapper)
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


def cross_encoder_rerank(query: str, candidates: List[Document], model_name: str = RERANK_MODEL) -> List[Document]:
    if not HAS_RERANK:
        return candidates
    cross = CrossEncoder(model_name)
    pairs = [[query, d.page_content] for d in candidates]
    scores = cross.predict(pairs)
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


def get_filename(path: str) -> str:
    """Extract just the filename from a path."""
    return Path(path).name if path else "unknown"


def render_context(docs: List[Document]) -> str:
    out_lines = []
    for i, d in enumerate(docs):
        src = d.metadata.get("source", "unknown")
        filename = get_filename(src)
        page = d.metadata.get("page", d.metadata.get("page_number"))
        tag = f"[{filename}:{page}]" if page is not None else f"[{filename}:{i}]"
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
            if HAS_VLM and (USE_VLM_FOR_PDF != "false" or USE_VLM_FOR_IMAGES):
                state_msg.append("VLM OCR enabled for images and scanned PDFs")
            docs = load_documents(DATA_DIR)
            
            # Count VLM vs text processed (count unique sources)
            vlm_sources = set(d.metadata.get("source") for d in docs if d.metadata.get("processing") == "vlm_ocr")
            all_sources = set(d.metadata.get("source") for d in docs)
            text_sources = all_sources - vlm_sources
            if vlm_sources:
                state_msg.append(f"Processing: {len(vlm_sources)} files with VLM-OCR, {len(text_sources)} files text-loaded")
            
            self.chunks = chunk_documents(docs)
            state_msg.append("Building vector store with multimodal embeddings…")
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
            # Re-rank a slightly larger pool (cap at 24 for speed)
            pool = candidates[: min(len(candidates), max(top_k * 3, 24))]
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
        # Format sources as clickable-ish text (show only filename)
        src_lines = [f"{s['rank']}. {get_filename(s['source'])}{(' — p.' + str(s['page'])) if s['page'] is not None else ''}\n   {s['preview']}" for s in sources]
        src_block = "\n\nSources:\n" + "\n\n".join(src_lines) if src_lines else ""
        bot_msg = answer + ("\n\n---\n" + src_block if src_block else "")
    except Exception as e:
        bot_msg = f"Error while answering: {e}"

    history[-1]["content"] = bot_msg
    return history, gr.update(value="")


def build_demo():
    with gr.Blocks(title="Local RAG (LangChain + Ollama)") as demo:
        gr.Markdown("""
        # 🔎 Local RAG with VLM OCR (LangChain + Ollama)
        Enhanced with Visual Language Models for OCR and multimodal embeddings.
        
        1. Click **Re/Load Index** to build or load the vector store.
        2. Ask a question about the documents in `./data`.
        3. Tweak retrieval knobs for quality/performance tradeoffs.
        
        **Features:**
        - VLM OCR for scanned PDFs and images (.jpg, .png, etc.)
        - Hybrid document loading (auto-detect text vs scanned)
        - Multimodal embeddings for better semantic understanding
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
