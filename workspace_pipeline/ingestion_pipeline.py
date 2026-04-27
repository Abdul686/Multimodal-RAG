"""
Optimized Multi-PDF RAG Ingestion Pipeline
==========================================
Integrations:
  - LLaVA (ollama) for image captioning
  - nomic-embed-text (ollama) for ALL embeddings (text + image captions)
  - pdfplumber for clean text + table extraction
  - PyMuPDF for image extraction with smart filtering

Fixes over v1:
  1. t.bbox  (not t._bbox) -- pdfplumber API fix
  2. ASCII separators in logs -- fixes Windows cp1252 UnicodeEncodeError
  3. Ollama LLaVA image captioning
  4. Ollama nomic-embed-text embeddings (replaces SentenceTransformer)
"""

import os
import io
import re
import json
import uuid
import base64
import hashlib
import logging
import requests
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple

import fitz           # PyMuPDF
import pdfplumber
import numpy as np
from PIL import Image
import faiss

# ==============================================================================
# CONFIGURATION
# ==============================================================================

BASE_DIR  = Path(__file__).parent
PDF_DIR   = BASE_DIR / "input" / "pdf"
OUT_DIR   = BASE_DIR / "output"

CHUNK_DIR     = OUT_DIR / "chunks"
IMAGE_DIR     = OUT_DIR / "images"
EMBEDDING_DIR = OUT_DIR / "embeddings"
VECTOR_DIR    = OUT_DIR / "vectorstore"
LOG_DIR       = OUT_DIR / "logs"

for d in [CHUNK_DIR, IMAGE_DIR, EMBEDDING_DIR, VECTOR_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# -- Chunking ------------------------------------------------------------------
CHUNK_SIZE    = 600   # target characters per text chunk
CHUNK_OVERLAP = 100   # overlap between consecutive chunks

# -- Image filtering -----------------------------------------------------------
MIN_IMAGE_WIDTH   = 100    # px
MIN_IMAGE_HEIGHT  = 100    # px
MIN_IMAGE_BYTES   = 5_000  # raw bytes
ENTROPY_THRESHOLD = 3.5    # bits; logos/blanks score < 3, real diagrams > 4

# -- Ollama endpoints ----------------------------------------------------------
OLLAMA_BASE_URL = "http://localhost:11434"
EMBED_MODEL     = "nomic-embed-text"   # ollama pull nomic-embed-text
CAPTION_MODEL   = "llava:latest"       # ollama pull llava

# -- Global dedup set for images -----------------------------------------------
_seen_image_hashes: set = set()

# ==============================================================================
# LOGGING  (ASCII-only separators to avoid Windows cp1252 crash)
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "pipeline.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("rag_pipeline")

SEP = "-" * 60   # ASCII only, safe on all platforms

# ==============================================================================
# UTILITIES
# ==============================================================================

def save_json(data, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def image_entropy(img_bytes: bytes) -> float:
    """Shannon entropy of pixel histogram. Low = mostly blank/white."""
    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("L")
        hist = img.histogram()
        total = sum(hist)
        probs = [h / total for h in hist if h > 0]
        return -sum(p * np.log2(p) for p in probs)
    except Exception:
        return 0.0


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def image_to_base64(img_bytes: bytes) -> str:
    return base64.b64encode(img_bytes).decode("utf-8")


# ==============================================================================
# OLLAMA: EMBEDDINGS  (nomic-embed-text)
# ==============================================================================

def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Embed a list of strings using nomic-embed-text via Ollama.
    Returns float32 array of shape (N, dim).
    """
    vectors = []
    for i, text in enumerate(texts):
        if not text.strip():
            text = " "  # Ollama rejects empty strings
        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/embeddings",
                json={"model": EMBED_MODEL, "prompt": text},
                timeout=60,
            )
            resp.raise_for_status()
            vec = resp.json()["embedding"]
            vectors.append(vec)
        except Exception as e:
            log.error(f"Embedding failed for chunk {i}: {e}")
            # Zero-vector fallback; scores near 0 at retrieval so effectively ignored
            vectors.append([0.0] * 768)

        if (i + 1) % 20 == 0:
            log.info(f"  Embedded {i + 1}/{len(texts)} chunks ...")

    return np.array(vectors, dtype="float32")


# ==============================================================================
# OLLAMA: IMAGE CAPTIONING  (LLaVA)
# ==============================================================================

def generate_caption(img_bytes: bytes, page: int, source_pdf: str) -> str:
    """
    Send an image to LLaVA via Ollama and return a descriptive caption.
    """
    b64 = image_to_base64(img_bytes)
    prompt = (
        "You are analyzing an image extracted from a corporate PDF document. "
        "Describe what you see concisely and accurately in 2-4 sentences. "
        "Focus on any text, data, UI elements, diagrams, or charts visible."
    )
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model":  CAPTION_MODEL,
                "prompt": prompt,
                "images": [b64],
                "stream": False,
            },
            timeout=120,
        )
        resp.raise_for_status()
        caption = resp.json().get("response", "").strip()
        if caption:
            return caption
    except Exception as e:
        log.warning(f"LLaVA caption failed (page {page}, {source_pdf}): {e}")

    return f"[Image on page {page} of {source_pdf} - captioning unavailable]"


# ==============================================================================
# TEXT EXTRACTION  (pdfplumber)
# ==============================================================================

def extract_text_and_tables(pdf_path: Path) -> Tuple[List[Dict], List[Dict]]:
    """
    Returns:
        page_texts   : [{page, text}, ...]
        table_chunks : [{id, source_pdf, page, chunk_type, text}, ...]

    Tables are extracted first; their bounding boxes are excluded from
    body-text extraction to prevent content duplication.
    """
    page_texts:   List[Dict] = []
    table_chunks: List[Dict] = []

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):

            # -- tables first -------------------------------------------------
            raw_tables   = page.extract_tables()
            found_tables = page.find_tables()          # TableFinder objects
            table_bboxes = [t.bbox for t in found_tables]  # FIX: .bbox not ._bbox

            for table_data in raw_tables:
                if not table_data:
                    continue

                md_rows = []
                for row in table_data:
                    cells = [str(c).strip() if c else "" for c in row]
                    md_rows.append(" | ".join(cells))
                table_text = "\n".join(md_rows).strip()

                # Skip empty tables (whitespace / pipe chars only)
                if len(re.sub(r"[\s|]", "", table_text)) < 10:
                    continue

                table_chunks.append({
                    "id":         str(uuid.uuid4()),
                    "source_pdf": pdf_path.name,
                    "page":       page_num,
                    "chunk_type": "table",
                    "text":       table_text,
                })

            # -- body text: exclude table regions ----------------------------
            body_page = page
            for bbox in table_bboxes:
                try:
                    body_page = body_page.outside_bbox(bbox)
                except Exception:
                    pass  # graceful fallback for older pdfplumber versions

            body_text = (
                body_page.extract_text(x_tolerance=2, y_tolerance=2) or ""
            ).strip()

            if body_text:
                page_texts.append({"page": page_num, "text": body_text})

    return page_texts, table_chunks


# ==============================================================================
# SEMANTIC TEXT CHUNKING
# ==============================================================================

_SENTENCE_END = re.compile(r'(?<=[.!?])\s+')


def _split_sentences(text: str) -> List[str]:
    parts = _SENTENCE_END.split(text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text_semantic(
    page_texts:  List[Dict],
    source_pdf:  str,
    chunk_size:  int = CHUNK_SIZE,
    overlap:     int = CHUNK_OVERLAP,
) -> List[Dict]:
    """
    Sentence-aware chunking.
    Accumulates sentences until chunk_size is reached, then starts a new chunk
    carrying an overlap window for context continuity.
    """
    chunks: List[Dict] = []

    for page in page_texts:
        sentences = _split_sentences(page["text"])
        if not sentences:
            continue

        current_sents: List[str] = []
        current_len = 0

        for sent in sentences:
            sent_len = len(sent)

            if current_len + sent_len > chunk_size and current_sents:
                chunks.append({
                    "id":         str(uuid.uuid4()),
                    "source_pdf": source_pdf,
                    "page":       page["page"],
                    "chunk_type": "text",
                    "text":       " ".join(current_sents),
                })

                # Roll back to overlap window
                overlap_sents: List[str] = []
                overlap_len = 0
                for s in reversed(current_sents):
                    if overlap_len + len(s) > overlap:
                        break
                    overlap_sents.insert(0, s)
                    overlap_len += len(s) + 1

                current_sents = overlap_sents
                current_len   = overlap_len

            current_sents.append(sent)
            current_len += sent_len + 1

        if current_sents:
            chunks.append({
                "id":         str(uuid.uuid4()),
                "source_pdf": source_pdf,
                "page":       page["page"],
                "chunk_type": "text",
                "text":       " ".join(current_sents),
            })

    return chunks


# ==============================================================================
# IMAGE EXTRACTION  (PyMuPDF with smart filtering)
# ==============================================================================

def extract_meaningful_images(pdf_path: Path) -> List[Dict]:
    """
    Extracts only content-rich images. Skips:
      - Images below MIN pixel dimensions
      - Near-blank images (low Shannon entropy) -> blank table borders, lines
      - Duplicate images (same MD5 hash)        -> repeated logos / headers

    Raw bytes are kept in the dict (key '_bytes') for captioning,
    but stripped before JSON serialisation.
    """
    doc = fitz.open(str(pdf_path))
    image_meta: List[Dict] = []

    for page_index in range(len(doc)):
        page   = doc[page_index]
        images = page.get_images(full=True)

        for img in images:
            xref = img[0]
            try:
                base_image = doc.extract_image(xref)
            except Exception as e:
                log.debug(f"Cannot extract xref={xref}: {e}")
                continue

            img_bytes = base_image["image"]
            img_ext   = base_image["ext"]
            width     = base_image.get("width",  0)
            height    = base_image.get("height", 0)

            # -- size filter --------------------------------------------------
            if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                continue
            if len(img_bytes) < MIN_IMAGE_BYTES:
                continue

            # -- entropy filter -----------------------------------------------
            entropy = image_entropy(img_bytes)
            if entropy < ENTROPY_THRESHOLD:
                log.debug(
                    f"Skip low-entropy image ({entropy:.2f}) p{page_index+1}"
                )
                continue

            # -- dedup filter -------------------------------------------------
            img_hash = md5(img_bytes)
            if img_hash in _seen_image_hashes:
                log.debug(f"Skip duplicate image p{page_index+1}")
                continue
            _seen_image_hashes.add(img_hash)

            # -- save to disk -------------------------------------------------
            image_id   = str(uuid.uuid4())
            image_name = f"{image_id}.{img_ext}"
            image_path = IMAGE_DIR / image_name
            image_path.write_bytes(img_bytes)

            image_meta.append({
                "image_id":   image_id,
                "source_pdf": pdf_path.name,
                "page":       page_index + 1,
                "width":      width,
                "height":     height,
                "entropy":    round(entropy, 3),
                "path":       str(image_path),
                "_bytes":     img_bytes,   # in-memory only; stripped before JSON
            })
            log.info(
                f"  Saved image {image_name} "
                f"({width}x{height}, entropy={entropy:.2f})"
            )

    return image_meta


# ==============================================================================
# IMAGE CAPTIONING  (LLaVA via Ollama)
# ==============================================================================

def caption_images(image_meta: List[Dict], source_pdf: str) -> List[Dict]:
    caption_chunks: List[Dict] = []

    for img in image_meta:
        log.info(
            f"  Captioning {img['image_id'][:8]}... (page {img['page']})"
        )
        caption = generate_caption(img["_bytes"], img["page"], source_pdf)

        caption_chunks.append({
            "id":         str(uuid.uuid4()),
            "source_pdf": source_pdf,
            "page":       img["page"],
            "chunk_type": "image_caption",
            "image_id":   img["image_id"],
            "image_path": img["path"],
            "text":       caption,
        })
        log.info(f"    -> {caption[:120]}...")

    return caption_chunks


# ==============================================================================
# BUILD VECTORSTORE  (nomic-embed-text + FAISS)
# ==============================================================================

def build_vectorstore(all_chunks: List[Dict]) -> None:
    """
    Embed all chunks with nomic-embed-text and write a single FAISS index.
    Uses IndexFlatIP with L2-normalised vectors for cosine similarity.
    """
    log.info(
        f"Embedding {len(all_chunks)} total chunks with [{EMBED_MODEL}] ..."
    )
    texts   = [c["text"] for c in all_chunks]
    vectors = embed_texts(texts)

    # Normalise for cosine similarity via inner product
    faiss.normalize_L2(vectors)
    dim   = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    faiss.write_index(index, str(VECTOR_DIR / "index.faiss"))

    # Strip raw bytes before persisting
    clean_chunks = [
        {k: v for k, v in c.items() if k != "_bytes"}
        for c in all_chunks
    ]
    save_json(clean_chunks, EMBEDDING_DIR / "chunks_with_text.json")

    meta_only = [
        {k: v for k, v in c.items() if k not in ("text", "_bytes")}
        for c in all_chunks
    ]
    save_json(meta_only, EMBEDDING_DIR / "metadata.json")

    log.info(f"FAISS index saved: {index.ntotal} vectors, dim={dim}")


# ==============================================================================
# RETRIEVAL  (query-time helper)
# ==============================================================================

def retrieve(
    query:       str,
    top_k:       int = 5,
    filter_pdf:  str = None,
    filter_type: str = None,
) -> List[Dict]:
    """
    Semantic search against the stored FAISS index.

    Args:
        query       : natural-language question
        top_k       : results to return
        filter_pdf  : restrict to a specific PDF filename
        filter_type : 'text', 'table', or 'image_caption'
    """
    index_path = VECTOR_DIR / "index.faiss"
    meta_path  = EMBEDDING_DIR / "chunks_with_text.json"

    if not index_path.exists():
        raise FileNotFoundError(
            "Run run_pipeline() first to build the vectorstore."
        )

    index  = faiss.read_index(str(index_path))
    chunks = json.loads(meta_path.read_text(encoding="utf-8"))

    # Embed the query with the same model
    q_vec = embed_texts([query])
    faiss.normalize_L2(q_vec)

    scores, indices = index.search(q_vec, top_k * 4)  # over-fetch then filter

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        chunk = chunks[idx]
        if filter_pdf  and chunk.get("source_pdf") != filter_pdf:
            continue
        if filter_type and chunk.get("chunk_type") != filter_type:
            continue
        results.append({**chunk, "score": float(score)})
        if len(results) >= top_k:
            break

    return results


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================

def run_pipeline() -> None:
    _seen_image_hashes.clear()

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        log.warning(f"No PDF files found in {PDF_DIR}")
        return

    log.info(f"Found {len(pdf_files)} PDF(s): {[p.name for p in pdf_files]}")

    all_chunks:       List[Dict] = []
    pipeline_summary: List[Dict] = []

    for pdf_path in pdf_files:
        log.info(SEP)
        log.info(f"Processing: {pdf_path.name}")
        log.info(SEP)

        # 1. Text + tables (pdfplumber)
        page_texts, table_chunks = extract_text_and_tables(pdf_path)
        log.info(f"  Pages with text : {len(page_texts)}")
        log.info(f"  Table chunks    : {len(table_chunks)}")

        # 2. Semantic text chunks
        text_chunks = chunk_text_semantic(page_texts, pdf_path.name)
        log.info(f"  Text chunks     : {len(text_chunks)}")

        # 3. Images (filtered)
        image_meta = extract_meaningful_images(pdf_path)
        log.info(f"  Images saved    : {len(image_meta)}")

        # 4. LLaVA captions
        caption_chunks = caption_images(image_meta, pdf_path.name)
        log.info(f"  Caption chunks  : {len(caption_chunks)}")

        # 5. Accumulate
        pdf_chunks = text_chunks + table_chunks + caption_chunks
        all_chunks.extend(pdf_chunks)

        # Per-PDF artefacts (strip _bytes before writing JSON)
        clean_pdf_chunks = [
            {k: v for k, v in c.items() if k != "_bytes"}
            for c in pdf_chunks
        ]
        clean_image_meta = [
            {k: v for k, v in m.items() if k != "_bytes"}
            for m in image_meta
        ]
        save_json(clean_pdf_chunks,
                  CHUNK_DIR / f"{pdf_path.stem}_chunks.json")
        save_json(clean_image_meta,
                  CHUNK_DIR / f"{pdf_path.stem}_images.json")

        pipeline_summary.append({
            "pdf":            pdf_path.name,
            "text_chunks":    len(text_chunks),
            "table_chunks":   len(table_chunks),
            "images_saved":   len(image_meta),
            "caption_chunks": len(caption_chunks),
            "timestamp":      datetime.now().isoformat(),
        })

    # 6. Single vectorstore across ALL PDFs
    if all_chunks:
        build_vectorstore(all_chunks)

    save_json(pipeline_summary, OUT_DIR / "pipeline_summary.json")
    log.info(SEP)
    log.info(f"Pipeline complete. Total chunks indexed: {len(all_chunks)}")
    log.info(SEP)


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    run_pipeline()

    # --------------------------------------------------------------------------
    # Retrieval demo
    # --------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("RETRIEVAL DEMO")
    print("=" * 60)

    test_queries = [
        "What are the passcode requirements for mobile devices?",
        "How do I escalate a critical support case?",
        "How does MaaS360 handle device encryption on Android?",
        "What are the case severity levels and response times?",
    ]

    for q in test_queries:
        print(f"\nQ: {q}")
        results = retrieve(q, top_k=2)
        for i, r in enumerate(results, 1):
            print(
                f"  [{i}] score={r['score']:.3f}  "
                f"pdf={r['source_pdf']}  "
                f"page={r['page']}  "
                f"type={r['chunk_type']}"
            )
            print(f"       {r['text'][:200].strip()} ...")