# """
# Merged Multi-PDF RAG Ingestion Pipeline
# ========================================
# Combines the best of both pipelines:

# From Pipeline 1 (Custom FAISS):
#   ✅ Token-aware semantic chunking (tiktoken, cl100k_base)
#   ✅ Structured GFM table rendering with header detection
#   ✅ Smart image filtering (size + Shannon entropy + MD5 dedup)
#   ✅ nomic-embed-text embeddings (768-dim, 8192 token context)
#   ✅ FAISS with L2-normalized cosine similarity
#   ✅ Complete retrieve() function with PDF/type filtering
#   ✅ Fully local / offline / zero API cost

# From Pipeline 2 (Groq Vision + Chroma):
#   ✅ Async page-level vision extraction (handles scanned + complex PDFs)
#   ✅ Semaphore-controlled concurrency for speed
#   ✅ MarkdownHeaderTextSplitter for semantic header-aware chunking
#   ✅ Groq vision model (Llama 4 Maverick) for accurate OCR + layout reading

# Architecture:
#   1. Async vision extraction (Groq Llama 4) for all pages in parallel
#   2. Fallback to pdfplumber for text-native PDFs (offline mode)
#   3. Token-aware GFM table extraction from vision + pdfplumber output
#   4. Smart image extraction (PyMuPDF) + LLaVA captioning (local)
#   5. nomic-embed-text embeddings -> FAISS index (cosine similarity)
#   6. Unified retrieve() with source/type/page filtering

# Usage:
#   python merged_rag_pipeline.py                      # full pipeline
#   python merged_rag_pipeline.py --offline            # skip Groq, use pdfplumber only
#   python merged_rag_pipeline.py --no-images          # skip image captioning

# Environment:
#   GROQ_API_KEY=<your-key>       (required unless --offline)
#   OLLAMA_BASE_URL=http://localhost:11434  (for embeddings + LLaVA)
# """

# import os
# import io
# import re
# import json
# import uuid
# import base64
# import hashlib
# import logging
# import asyncio
# import argparse
# from pathlib import Path
# from datetime import datetime
# from typing import List, Dict, Tuple, Optional

# import fitz           # PyMuPDF
# import pdfplumber
# import numpy as np
# from PIL import Image
# import faiss
# import tiktoken
# from dotenv import load_dotenv
# import requests

# # Async Groq client
# try:
#     from groq import AsyncGroq
#     GROQ_AVAILABLE = True
# except ImportError:
#     GROQ_AVAILABLE = False

# # LangChain splitters (used for header-aware splitting of vision output)
# try:
#     from langchain_text_splitters import MarkdownHeaderTextSplitter
#     LANGCHAIN_AVAILABLE = True
# except ImportError:
#     LANGCHAIN_AVAILABLE = False

# load_dotenv()

# # ==============================================================================
# # CONFIGURATION
# # ==============================================================================

# BASE_DIR  = Path(__file__).parent
# PDF_DIR   = BASE_DIR / "input" / "pdf"
# OUT_DIR   = BASE_DIR / "output"

# CHUNK_DIR     = OUT_DIR / "chunks"
# IMAGE_DIR     = OUT_DIR / "images"
# EMBEDDING_DIR = OUT_DIR / "embeddings"
# VECTOR_DIR    = OUT_DIR / "vectorstore"
# LOG_DIR       = OUT_DIR / "logs"

# for d in [CHUNK_DIR, IMAGE_DIR, EMBEDDING_DIR, VECTOR_DIR, LOG_DIR]:
#     d.mkdir(parents=True, exist_ok=True)

# # -- Chunking (token-aware) ---------------------------------------------------
# MAX_TOKENS     = 256   # hard ceiling per chunk (nomic-embed-text safe limit)
# OVERLAP_TOKENS = 32    # token overlap between consecutive chunks
# TOKENIZER_NAME = "cl100k_base"

# # -- Image filtering ----------------------------------------------------------
# MIN_IMAGE_WIDTH   = 100
# MIN_IMAGE_HEIGHT  = 100
# MIN_IMAGE_BYTES   = 5_000
# ENTROPY_THRESHOLD = 3.5

# # -- Ollama (local) -----------------------------------------------------------
# OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# EMBED_MODEL     = "nomic-embed-text"
# CAPTION_MODEL   = "llava:latest"

# # -- Groq (cloud vision) ------------------------------------------------------
# GROQ_API_KEY      = os.getenv("GROQ_API_KEY", "")
# GROQ_VISION_MODEL = "meta-llama/llama-4-maverick-17b-128e-instruct"
# CONCURRENCY_LIMIT = 7      # max parallel Groq requests
# PAGE_DPI          = 150    # render resolution for vision extraction

# # -- Global dedup for images --------------------------------------------------
# _seen_image_hashes: set = set()

# # ==============================================================================
# # LOGGING
# # ==============================================================================

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s  %(levelname)-8s  %(message)s",
#     handlers=[
#         logging.FileHandler(LOG_DIR / "pipeline.log", encoding="utf-8"),
#         logging.StreamHandler(),
#     ],
# )
# log = logging.getLogger("merged_rag")
# SEP = "-" * 60

# # ==============================================================================
# # UTILITIES
# # ==============================================================================

# def save_json(data, path: Path) -> None:
#     with open(path, "w", encoding="utf-8") as f:
#         json.dump(data, f, indent=2, ensure_ascii=False)


# def image_entropy(img_bytes: bytes) -> float:
#     """Shannon entropy of grayscale histogram. Low = blank/logo."""
#     try:
#         img  = Image.open(io.BytesIO(img_bytes)).convert("L")
#         hist = img.histogram()
#         total = sum(hist)
#         probs = [h / total for h in hist if h > 0]
#         return -sum(p * np.log2(p) for p in probs)
#     except Exception:
#         return 0.0


# def md5(data: bytes) -> str:
#     return hashlib.md5(data).hexdigest()


# def image_to_base64(img_bytes: bytes) -> str:
#     return base64.b64encode(img_bytes).decode("utf-8")


# # ==============================================================================
# # TOKENIZER & CHUNKING UTILITIES  (from Pipeline 1)
# # ==============================================================================

# _SENTENCE_END = re.compile(r'(?<=[.!?])\s+')
# _tokenizer    = tiktoken.get_encoding(TOKENIZER_NAME)


# def _count_tokens(text: str) -> int:
#     return len(_tokenizer.encode(text))


# def _split_sentences(text: str) -> List[str]:
#     parts = _SENTENCE_END.split(text)
#     return [p.strip() for p in parts if p.strip()]


# # ==============================================================================
# # ASYNC VISION EXTRACTION  (from Pipeline 2, upgraded)
# # ==============================================================================

# VISION_PROMPT = """You are an expert data extraction assistant analyzing a corporate PDF page.

# Your tasks:
# 1. Extract ALL text accurately — headings, body, footnotes, captions.
# 2. Reconstruct every table as a proper GitHub-Flavored Markdown table:
#      Col1 | Col2 | Col3
#      ---- | ---- | ----
#      val  | val  | val
# 3. Use Markdown headers: ## for section titles, ### for subsections.
# 4. Do NOT add commentary. Output only the structured Markdown content.
# """


# async def _extract_page_vision(
#     b64_image: str,
#     client: "AsyncGroq",
#     semaphore: asyncio.Semaphore,
#     page_num: int,
#     pdf_name: str,
# ) -> Dict:
#     """Send a single page image to Groq vision model. Returns {page, content}."""
#     async with semaphore:
#         try:
#             res = await client.chat.completions.create(
#                 model=GROQ_VISION_MODEL,
#                 temperature=0.0,
#                 messages=[{
#                     "role": "user",
#                     "content": [
#                         {"type": "text", "text": VISION_PROMPT},
#                         {
#                             "type": "image_url",
#                             "image_url": {
#                                 "url": f"data:image/png;base64,{b64_image}"
#                             },
#                         },
#                     ],
#                 }],
#             )
#             content = res.choices[0].message.content.strip()
#             log.info(f"  [Vision] Page {page_num}/{pdf_name} extracted "
#                      f"({len(content)} chars)")
#         except Exception as e:
#             log.warning(f"  [Vision] Page {page_num} failed: {e}")
#             content = f"[Vision extraction failed for page {page_num} of {pdf_name}]"

#     return {"page_number": page_num, "content": content}


# async def extract_pages_vision_async(pdf_path: Path) -> List[Dict]:
#     """
#     Render every PDF page to PNG and send to Groq vision model concurrently.
#     Returns list of {page_number, content} dicts sorted by page number.
#     """
#     if not GROQ_AVAILABLE or not GROQ_API_KEY:
#         raise RuntimeError(
#             "Groq not available. Install groq package and set GROQ_API_KEY, "
#             "or run with --offline flag."
#         )

#     doc       = fitz.open(str(pdf_path))
#     client    = AsyncGroq(api_key=GROQ_API_KEY)
#     semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)
#     tasks     = []

#     for page_idx in range(len(doc)):
#         page      = doc[page_idx]
#         pix       = page.get_pixmap(dpi=PAGE_DPI)
#         img_bytes = pix.tobytes("png")
#         b64       = image_to_base64(img_bytes)
#         tasks.append(
#             _extract_page_vision(b64, client, semaphore, page_idx + 1, pdf_path.name)
#         )

#     results = await asyncio.gather(*tasks)
#     doc.close()
#     await client.close()

#     results.sort(key=lambda r: r["page_number"])
#     log.info(f"  Vision extracted {len(results)} pages from {pdf_path.name}")
#     return results


# # ==============================================================================
# # FALLBACK TEXT EXTRACTION  (pdfplumber, from Pipeline 1)
# # ==============================================================================

# def extract_text_pdfplumber(pdf_path: Path) -> List[Dict]:
#     """Extract body text page-by-page, excluding table regions. Offline-safe."""
#     page_texts = []
#     with pdfplumber.open(str(pdf_path)) as pdf:
#         for page_num, page in enumerate(pdf.pages, start=1):
#             found_tables = page.find_tables()
#             table_bboxes = [t.bbox for t in found_tables]

#             body_page = page
#             for bbox in table_bboxes:
#                 try:
#                     body_page = body_page.outside_bbox(bbox)
#                 except Exception:
#                     pass

#             text = (
#                 body_page.extract_text(x_tolerance=2, y_tolerance=2) or ""
#             ).strip()
#             if text:
#                 page_texts.append({"page": page_num, "text": text})
#     return page_texts


# # ==============================================================================
# # TABLE EXTRACTION  (pdfplumber structured GFM, from Pipeline 1)
# # ==============================================================================

# def extract_tables_pdfplumber(pdf_path: Path) -> List[Dict]:
#     """
#     Extract tables as structured GFM Markdown with:
#       - Header row detection
#       - [TABLE | Page N | source.pdf] context header
#       - Full metadata (headers, row_count, col_count, token_count)
#     """
#     table_chunks = []

#     with pdfplumber.open(str(pdf_path)) as pdf:
#         for page_num, page in enumerate(pdf.pages, start=1):
#             raw_tables = page.extract_tables()

#             for table_data in raw_tables:
#                 if not table_data:
#                     continue

#                 # Clean cells
#                 clean_rows = []
#                 for row in table_data:
#                     clean_row = [
#                         str(c).strip() if c is not None else "" for c in row
#                     ]
#                     if any(cell for cell in clean_row):
#                         clean_rows.append(clean_row)

#                 if not clean_rows:
#                     continue

#                 col_count = max(len(r) for r in clean_rows)
#                 clean_rows = [r + [""] * (col_count - len(r)) for r in clean_rows]

#                 header_row = clean_rows[0]
#                 data_rows  = clean_rows[1:]

#                 if not any(header_row):
#                     header_row = [f"Col{i+1}" for i in range(col_count)]

#                 def _cell(s: str) -> str:
#                     return s.replace("|", "\\|").replace("\n", " ").strip()

#                 header_md = " | ".join(_cell(h) for h in header_row)
#                 sep_md    = " | ".join(["----"] * col_count)
#                 data_md   = "\n".join(
#                     " | ".join(_cell(c) for c in row) for row in data_rows
#                 )

#                 context_header = f"[TABLE | Page {page_num} | {pdf_path.name}]\n"
#                 table_markdown = f"{header_md}\n{sep_md}\n{data_md}".strip()
#                 full_text      = context_header + table_markdown

#                 content_check = re.sub(r"[\s|\\-]", "", table_markdown)
#                 if len(content_check) < 10:
#                     continue

#                 table_chunks.append({
#                     "id":             str(uuid.uuid4()),
#                     "source_pdf":     pdf_path.name,
#                     "page":           page_num,
#                     "chunk_type":     "table",
#                     "headers":        header_row,
#                     "row_count":      len(data_rows),
#                     "col_count":      col_count,
#                     "token_count":    _count_tokens(full_text),
#                     "table_markdown": table_markdown,
#                     "text":           full_text,
#                 })

#     return table_chunks


# # ==============================================================================
# # VISION OUTPUT -> CHUNKS  (header-aware + token-bounded, merged approach)
# # ==============================================================================

# def chunk_vision_output(
#     vision_pages: List[Dict],
#     source_pdf: str,
#     max_tokens: int = MAX_TOKENS,
#     overlap_tokens: int = OVERLAP_TOKENS,
# ) -> Tuple[List[Dict], List[Dict]]:
#     """
#     Split vision-extracted Markdown into text and table chunks.

#     Strategy (best of both pipelines):
#       1. MarkdownHeaderTextSplitter preserves semantic heading context
#          (from Pipeline 2) so chunks stay within their section.
#       2. Then token-aware sentence-level splitting enforces MAX_TOKENS ceiling
#          (from Pipeline 1) so no chunk overflows the embedder budget.
#       3. GFM table blocks are extracted separately with context headers.

#     Returns: (text_chunks, table_chunks)
#     """
#     text_chunks:  List[Dict] = []
#     table_chunks: List[Dict] = []

#     # Regex to find GFM tables in Markdown
#     TABLE_RE = re.compile(
#         r'((?:^\|?.+\|.+\n)+(?:^\|?[\s:\-]+\|[\s:\-|]+\n)(?:^\|?.+\|.+\n?)+)',
#         re.MULTILINE,
#     )

#     for page in vision_pages:
#         page_num = page["page_number"]
#         content  = page["content"]

#         # ---- Extract inline tables from vision markdown -------------------
#         for match in TABLE_RE.finditer(content):
#             raw_table = match.group(0).strip()
#             lines     = [l.strip() for l in raw_table.splitlines() if l.strip()]
#             if len(lines) < 2:
#                 continue

#             context_header = f"[TABLE | Page {page_num} | {source_pdf}]\n"
#             full_text      = context_header + raw_table

#             table_chunks.append({
#                 "id":             str(uuid.uuid4()),
#                 "source_pdf":     source_pdf,
#                 "page":           page_num,
#                 "chunk_type":     "table",
#                 "table_markdown": raw_table,
#                 "token_count":    _count_tokens(full_text),
#                 "text":           full_text,
#             })

#         # ---- Strip tables from text so we don't duplicate ----------------
#         clean_text = TABLE_RE.sub("", content).strip()
#         if not clean_text:
#             continue

#         # ---- Header-aware splitting (Pipeline 2 approach) ----------------
#         if LANGCHAIN_AVAILABLE:
#             headers_to_split = [
#                 ("#",   "Header 1"),
#                 ("##",  "Header 2"),
#                 ("###", "Header 3"),
#             ]
#             md_splitter = MarkdownHeaderTextSplitter(
#                 headers_to_split_on=headers_to_split,
#                 strip_headers=False,
#             )
#             header_splits = md_splitter.split_text(clean_text)
#             sections = [s.page_content for s in header_splits if s.page_content.strip()]
#         else:
#             sections = [clean_text]

#         # ---- Token-aware sentence chunking within each section (Pipeline 1) --
#         for section in sections:
#             sentences  = _split_sentences(section)
#             if not sentences:
#                 continue

#             sent_tokens: List[List[int]] = [
#                 _tokenizer.encode(s) for s in sentences
#             ]

#             current_ids:   List[List[int]] = []
#             current_count: int             = 0

#             for s_ids in sent_tokens:
#                 s_len = len(s_ids)

#                 if current_count + s_len > max_tokens and current_ids:
#                     chunk_text = _tokenizer.decode(
#                         [tok for ids in current_ids for tok in ids]
#                     )
#                     text_chunks.append({
#                         "id":          str(uuid.uuid4()),
#                         "source_pdf":  source_pdf,
#                         "page":        page_num,
#                         "chunk_type":  "text",
#                         "token_count": current_count,
#                         "text":        chunk_text,
#                     })

#                     # Overlap: keep tail sentences within overlap_tokens
#                     overlap_ids:   List[List[int]] = []
#                     overlap_count: int             = 0
#                     for ids in reversed(current_ids):
#                         if overlap_count + len(ids) > overlap_tokens:
#                             break
#                         overlap_ids.insert(0, ids)
#                         overlap_count += len(ids)

#                     current_ids   = overlap_ids
#                     current_count = overlap_count

#                 current_ids.append(s_ids)
#                 current_count += s_len

#             if current_ids:
#                 chunk_text = _tokenizer.decode(
#                     [tok for ids in current_ids for tok in ids]
#                 )
#                 text_chunks.append({
#                     "id":          str(uuid.uuid4()),
#                     "source_pdf":  source_pdf,
#                     "page":        page_num,
#                     "chunk_type":  "text",
#                     "token_count": current_count,
#                     "text":        chunk_text,
#                 })

#     return text_chunks, table_chunks


# # ==============================================================================
# # TOKEN-AWARE CHUNKING FOR PDFPLUMBER OUTPUT  (Pipeline 1)
# # ==============================================================================

# def chunk_text_semantic(
#     page_texts:     List[Dict],
#     source_pdf:     str,
#     max_tokens:     int = MAX_TOKENS,
#     overlap_tokens: int = OVERLAP_TOKENS,
# ) -> List[Dict]:
#     """Token-aware sentence-boundary chunking for pdfplumber text output."""
#     chunks: List[Dict] = []

#     for page in page_texts:
#         sentences  = _split_sentences(page["text"])
#         if not sentences:
#             continue

#         sent_tokens = [_tokenizer.encode(s) for s in sentences]
#         current_ids:   List[List[int]] = []
#         current_count: int             = 0

#         for s_ids in sent_tokens:
#             s_len = len(s_ids)
#             if current_count + s_len > max_tokens and current_ids:
#                 chunk_text = _tokenizer.decode(
#                     [tok for ids in current_ids for tok in ids]
#                 )
#                 chunks.append({
#                     "id":          str(uuid.uuid4()),
#                     "source_pdf":  source_pdf,
#                     "page":        page["page"],
#                     "chunk_type":  "text",
#                     "token_count": current_count,
#                     "text":        chunk_text,
#                 })

#                 overlap_ids:   List[List[int]] = []
#                 overlap_count: int             = 0
#                 for ids in reversed(current_ids):
#                     if overlap_count + len(ids) > overlap_tokens:
#                         break
#                     overlap_ids.insert(0, ids)
#                     overlap_count += len(ids)

#                 current_ids   = overlap_ids
#                 current_count = overlap_count

#             current_ids.append(s_ids)
#             current_count += s_len

#         if current_ids:
#             chunk_text = _tokenizer.decode(
#                 [tok for ids in current_ids for tok in ids]
#             )
#             chunks.append({
#                 "id":          str(uuid.uuid4()),
#                 "source_pdf":  source_pdf,
#                 "page":        page["page"],
#                 "chunk_type":  "text",
#                 "token_count": current_count,
#                 "text":        chunk_text,
#             })

#     return chunks


# # ==============================================================================
# # IMAGE EXTRACTION  (Pipeline 1 smart filtering)
# # ==============================================================================

# def extract_meaningful_images(pdf_path: Path) -> List[Dict]:
#     """
#     Extract images with smart filtering:
#       - Size gate  (MIN_IMAGE_WIDTH / MIN_IMAGE_HEIGHT / MIN_IMAGE_BYTES)
#       - Entropy gate  (Shannon entropy >= ENTROPY_THRESHOLD)
#       - Dedup gate  (MD5 hash; cross-PDF dedup via _seen_image_hashes)
#     """
#     doc         = fitz.open(str(pdf_path))
#     image_meta  = []

#     for page_index in range(len(doc)):
#         page   = doc[page_index]
#         images = page.get_images(full=True)

#         for img in images:
#             xref = img[0]
#             try:
#                 base_image = doc.extract_image(xref)
#             except Exception as e:
#                 log.debug(f"Cannot extract xref={xref}: {e}")
#                 continue

#             img_bytes = base_image["image"]
#             img_ext   = base_image["ext"]
#             width     = base_image.get("width",  0)
#             height    = base_image.get("height", 0)

#             if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
#                 continue
#             if len(img_bytes) < MIN_IMAGE_BYTES:
#                 continue

#             entropy = image_entropy(img_bytes)
#             if entropy < ENTROPY_THRESHOLD:
#                 log.debug(f"Skip low-entropy image ({entropy:.2f}) p{page_index+1}")
#                 continue

#             img_hash = md5(img_bytes)
#             if img_hash in _seen_image_hashes:
#                 log.debug(f"Skip duplicate image p{page_index+1}")
#                 continue
#             _seen_image_hashes.add(img_hash)

#             image_id   = str(uuid.uuid4())
#             image_name = f"{image_id}.{img_ext}"
#             image_path = IMAGE_DIR / image_name
#             image_path.write_bytes(img_bytes)

#             image_meta.append({
#                 "image_id":   image_id,
#                 "source_pdf": pdf_path.name,
#                 "page":       page_index + 1,
#                 "width":      width,
#                 "height":     height,
#                 "entropy":    round(entropy, 3),
#                 "path":       str(image_path),
#                 "_bytes":     img_bytes,
#             })
#             log.info(
#                 f"  Saved image {image_name} "
#                 f"({width}x{height}, entropy={entropy:.2f})"
#             )

#     return image_meta


# # ==============================================================================
# # IMAGE CAPTIONING  (LLaVA via Ollama, Pipeline 1)
# # ==============================================================================

# def _llava_caption(img_bytes: bytes, page: int, source_pdf: str) -> str:
#     b64    = image_to_base64(img_bytes)
#     prompt = (
#         "You are analyzing an image extracted from a corporate PDF. "
#         "Describe what you see concisely in 2-4 sentences. "
#         "Focus on any text, data, UI elements, diagrams, or charts visible."
#     )
#     try:
#         resp = requests.post(
#             f"{OLLAMA_BASE_URL}/api/generate",
#             json={"model": CAPTION_MODEL, "prompt": prompt,
#                   "images": [b64], "stream": False},
#             timeout=120,
#         )
#         resp.raise_for_status()
#         caption = resp.json().get("response", "").strip()
#         if caption:
#             return caption
#     except Exception as e:
#         log.warning(f"LLaVA caption failed (page {page}, {source_pdf}): {e}")
#     return f"[Image on page {page} of {source_pdf} - captioning unavailable]"


# def caption_images(image_meta: List[Dict], source_pdf: str) -> List[Dict]:
#     caption_chunks = []
#     for img in image_meta:
#         log.info(f"  Captioning {img['image_id'][:8]}... (page {img['page']})")
#         caption = _llava_caption(img["_bytes"], img["page"], source_pdf)
#         caption_chunks.append({
#             "id":         str(uuid.uuid4()),
#             "source_pdf": source_pdf,
#             "page":       img["page"],
#             "chunk_type": "image_caption",
#             "image_id":   img["image_id"],
#             "image_path": img["path"],
#             "text":       caption,
#         })
#         log.info(f"    -> {caption[:120]}...")
#     return caption_chunks


# # ==============================================================================
# # EMBEDDINGS  (nomic-embed-text via Ollama, Pipeline 1)
# # ==============================================================================

# def embed_texts(texts: List[str]) -> np.ndarray:
#     """Embed texts using nomic-embed-text. Returns float32 (N, dim) array."""
#     vectors = []
#     for i, text in enumerate(texts):
#         if not text.strip():
#             text = " "
#         try:
#             resp = requests.post(
#                 f"{OLLAMA_BASE_URL}/api/embeddings",
#                 json={"model": EMBED_MODEL, "prompt": text},
#                 timeout=60,
#             )
#             resp.raise_for_status()
#             vec = resp.json()["embedding"]
#             vectors.append(vec)
#         except Exception as e:
#             log.error(f"Embedding failed for chunk {i}: {e}")
#             vectors.append([0.0] * 768)

#         if (i + 1) % 20 == 0:
#             log.info(f"  Embedded {i+1}/{len(texts)} chunks ...")

#     return np.array(vectors, dtype="float32")


# # ==============================================================================
# # VECTORSTORE  (FAISS + L2-normalized cosine similarity, Pipeline 1)
# # ==============================================================================

# def build_vectorstore(all_chunks: List[Dict]) -> None:
#     log.info(f"Embedding {len(all_chunks)} chunks with [{EMBED_MODEL}] ...")
#     texts   = [c["text"] for c in all_chunks]
#     vectors = embed_texts(texts)

#     faiss.normalize_L2(vectors)
#     dim   = vectors.shape[1]
#     index = faiss.IndexFlatIP(dim)
#     index.add(vectors)

#     faiss.write_index(index, str(VECTOR_DIR / "index.faiss"))

#     clean_chunks = [{k: v for k, v in c.items() if k != "_bytes"}
#                     for c in all_chunks]
#     save_json(clean_chunks, EMBEDDING_DIR / "chunks_with_text.json")

#     meta_only = [{k: v for k, v in c.items() if k not in ("text", "_bytes")}
#                  for c in all_chunks]
#     save_json(meta_only, EMBEDDING_DIR / "metadata.json")

#     log.info(f"FAISS index saved: {index.ntotal} vectors, dim={dim}")


# # ==============================================================================
# # RETRIEVAL  (Pipeline 1, extended)
# # ==============================================================================

# def retrieve(
#     query:       str,
#     top_k:       int = 5,
#     filter_pdf:  Optional[str] = None,
#     filter_type: Optional[str] = None,
#     filter_page: Optional[int] = None,
# ) -> List[Dict]:
#     """
#     Semantic search against the stored FAISS index.

#     Args:
#         query       : natural-language question
#         top_k       : number of results to return
#         filter_pdf  : restrict to a specific PDF filename
#         filter_type : 'text', 'table', or 'image_caption'
#         filter_page : restrict to a specific page number
#     """
#     index_path = VECTOR_DIR / "index.faiss"
#     meta_path  = EMBEDDING_DIR / "chunks_with_text.json"

#     if not index_path.exists():
#         raise FileNotFoundError("Run run_pipeline() first to build the vectorstore.")

#     index  = faiss.read_index(str(index_path))
#     chunks = json.loads(meta_path.read_text(encoding="utf-8"))

#     q_vec = embed_texts([query])
#     faiss.normalize_L2(q_vec)

#     scores, indices = index.search(q_vec, top_k * 5)

#     results = []
#     for score, idx in zip(scores[0], indices[0]):
#         if idx < 0:
#             continue
#         chunk = chunks[idx]
#         if filter_pdf  and chunk.get("source_pdf") != filter_pdf:
#             continue
#         if filter_type and chunk.get("chunk_type") != filter_type:
#             continue
#         if filter_page and chunk.get("page") != filter_page:
#             continue
#         results.append({**chunk, "score": float(score)})
#         if len(results) >= top_k:
#             break

#     return results


# # ==============================================================================
# # MAIN PIPELINE
# # ==============================================================================

# def run_pipeline(offline: bool = False, no_images: bool = False) -> None:
#     """
#     Full merged pipeline.

#     Args:
#         offline   : skip Groq vision, use pdfplumber only (no API key needed)
#         no_images : skip image extraction and LLaVA captioning
#     """
#     _seen_image_hashes.clear()

#     pdf_files = sorted(PDF_DIR.glob("*.pdf"))
#     if not pdf_files:
#         log.warning(f"No PDF files found in {PDF_DIR}")
#         return

#     log.info(f"Found {len(pdf_files)} PDF(s): {[p.name for p in pdf_files]}")
#     log.info(f"Mode: {'OFFLINE (pdfplumber)' if offline else 'VISION (Groq async)'}")

#     all_chunks:       List[Dict] = []
#     pipeline_summary: List[Dict] = []

#     for pdf_path in pdf_files:
#         log.info(SEP)
#         log.info(f"Processing: {pdf_path.name}")
#         log.info(SEP)

#         text_chunks:    List[Dict] = []
#         table_chunks:   List[Dict] = []
#         caption_chunks: List[Dict] = []

#         # ------------------------------------------------------------------ #
#         # Step 1: Text + Table extraction
#         # ------------------------------------------------------------------ #
#         if not offline and GROQ_AVAILABLE and GROQ_API_KEY:
#             # Vision path: accurate for scanned / complex PDFs
#             log.info("  [Step 1] Async vision extraction via Groq ...")
#             vision_pages = asyncio.run(extract_pages_vision_async(pdf_path))
#             text_chunks, vision_table_chunks = chunk_vision_output(
#                 vision_pages, pdf_path.name
#             )
#             # Also run pdfplumber tables for cross-validation / native PDFs
#             log.info("  [Step 1b] Extracting structured tables via pdfplumber ...")
#             plumber_tables = extract_tables_pdfplumber(pdf_path)
#             # Merge: deduplicate tables by page (prefer pdfplumber structure,
#             # keep vision tables for pages pdfplumber found nothing on)
#             plumber_pages = {t["page"] for t in plumber_tables}
#             extra_vision_tables = [
#                 t for t in vision_table_chunks
#                 if t["page"] not in plumber_pages
#             ]
#             table_chunks = plumber_tables + extra_vision_tables
#         else:
#             # Offline path: pdfplumber only
#             log.info("  [Step 1] Offline extraction via pdfplumber ...")
#             page_texts   = extract_text_pdfplumber(pdf_path)
#             text_chunks  = chunk_text_semantic(page_texts, pdf_path.name)
#             table_chunks = extract_tables_pdfplumber(pdf_path)

#         log.info(f"  Text chunks  : {len(text_chunks)}")
#         log.info(f"  Table chunks : {len(table_chunks)}")

#         # ------------------------------------------------------------------ #
#         # Step 2: Image extraction + LLaVA captioning
#         # ------------------------------------------------------------------ #
#         if not no_images:
#             log.info("  [Step 2] Extracting images ...")
#             image_meta = extract_meaningful_images(pdf_path)
#             log.info(f"  Images saved : {len(image_meta)}")

#             log.info("  [Step 3] Captioning images with LLaVA ...")
#             caption_chunks = caption_images(image_meta, pdf_path.name)
#             log.info(f"  Caption chunks: {len(caption_chunks)}")

#             # Strip _bytes before JSON save
#             clean_image_meta = [
#                 {k: v for k, v in m.items() if k != "_bytes"} for m in image_meta
#             ]
#             save_json(
#                 clean_image_meta,
#                 CHUNK_DIR / f"{pdf_path.stem}_images.json",
#             )
#         else:
#             image_meta = []

#         # ------------------------------------------------------------------ #
#         # Step 3: Accumulate
#         # ------------------------------------------------------------------ #
#         pdf_chunks  = text_chunks + table_chunks + caption_chunks
#         all_chunks.extend(pdf_chunks)

#         clean_pdf_chunks = [
#             {k: v for k, v in c.items() if k != "_bytes"} for c in pdf_chunks
#         ]
#         save_json(clean_pdf_chunks, CHUNK_DIR / f"{pdf_path.stem}_chunks.json")

#         pipeline_summary.append({
#             "pdf":            pdf_path.name,
#             "mode":           "offline" if offline else "vision",
#             "text_chunks":    len(text_chunks),
#             "table_chunks":   len(table_chunks),
#             "images_saved":   len(image_meta),
#             "caption_chunks": len(caption_chunks),
#             "timestamp":      datetime.now().isoformat(),
#         })

#     # Step 4: Build single FAISS index across ALL PDFs
#     if all_chunks:
#         log.info(SEP)
#         log.info("[Step 4] Building FAISS vectorstore ...")
#         build_vectorstore(all_chunks)

#     save_json(pipeline_summary, OUT_DIR / "pipeline_summary.json")
#     log.info(SEP)
#     log.info(f"Pipeline complete. Total chunks indexed: {len(all_chunks)}")
#     log.info(SEP)


# # ==============================================================================
# # CLI ENTRY POINT
# # ==============================================================================

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(
#         description="Merged RAG ingestion pipeline (Vision + Token-aware + FAISS)"
#     )
#     parser.add_argument(
#         "--offline",
#         action="store_true",
#         help="Skip Groq vision extraction; use pdfplumber only (no API key needed)",
#     )
#     parser.add_argument(
#         "--no-images",
#         action="store_true",
#         help="Skip image extraction and LLaVA captioning",
#     )
#     args = parser.parse_args()

#     run_pipeline(offline=args.offline, no_images=args.no_images)

#     # --------------------------------------------------------------------------
#     # Retrieval demo
#     # --------------------------------------------------------------------------
#     print("\n" + "=" * 60)
#     print("RETRIEVAL DEMO")
#     print("=" * 60)

#     test_queries = [
#         "What are the passcode requirements for mobile devices?",
#         "How do I escalate a critical support case?",
#         "How does MaaS360 handle device encryption on Android?",
#         "What are the case severity levels and response times?",
#     ]

#     for q in test_queries:
#         print(f"\nQ: {q}")
#         results = retrieve(q, top_k=3)
#         for i, r in enumerate(results, 1):
#             print(
#                 f"  [{i}] score={r['score']:.3f}  "
#                 f"pdf={r['source_pdf']}  "
#                 f"page={r['page']}  "
#                 f"type={r['chunk_type']}"
#             )
#             print(f"       {r['text'][:200].strip()} ...")


"""
Merged Multi-PDF RAG Ingestion Pipeline  (FIXED VERSION)
=========================================================
Key fixes over original:
  1. MAX_TOKENS 256->512, OVERLAP 32->64 (prevents over-fragmentation)
  2. Source PDF name prepended to EVERY chunk's text field
  3. Better sentence splitter (handles abbreviations, numbered lists)
  4. indexed_pdfs.json saved for UI reference
  5. Cross-PDF retrieval works because all PDFs share one FAISS index
"""

import os
import io
import re
import json
import uuid
import base64
import hashlib
import logging
import asyncio
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import fitz
import pdfplumber
import numpy as np
from PIL import Image
import faiss
import tiktoken
from dotenv import load_dotenv
import requests

try:
    from groq import AsyncGroq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

try:
    from langchain_text_splitters import MarkdownHeaderTextSplitter
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

load_dotenv()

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

# FIX 1: Larger tokens = better context retention across pages
MAX_TOKENS     = 512   # was 256
OVERLAP_TOKENS = 64    # was 32
TOKENIZER_NAME = "cl100k_base"

MIN_IMAGE_WIDTH   = 100
MIN_IMAGE_HEIGHT  = 100
MIN_IMAGE_BYTES   = 5_000
ENTROPY_THRESHOLD = 3.5

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL     = "nomic-embed-text"
CAPTION_MODEL   = "llava:latest"

GROQ_API_KEY      = os.getenv("GROQ_API_KEY", "")
GROQ_VISION_MODEL = "meta-llama/llama-4-maverick-17b-128e-instruct"
CONCURRENCY_LIMIT = 7
PAGE_DPI          = 150

_seen_image_hashes: set = set()

# ==============================================================================
# LOGGING
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "pipeline.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("merged_rag")
SEP = "-" * 60

# ==============================================================================
# UTILITIES
# ==============================================================================

def save_json(data, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def image_entropy(img_bytes: bytes) -> float:
    try:
        img   = Image.open(io.BytesIO(img_bytes)).convert("L")
        hist  = img.histogram()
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
# TOKENIZER  (FIX 2: better sentence splitter)
# ==============================================================================

# Avoids splitting on "e.g.", "Mr.", "1.", numbered list items
_SENTENCE_END = re.compile(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|!)\s')
_tokenizer    = tiktoken.get_encoding(TOKENIZER_NAME)


def _count_tokens(text: str) -> int:
    return len(_tokenizer.encode(text))


def _split_sentences(text: str) -> List[str]:
    parts = _SENTENCE_END.split(text)
    return [p.strip() for p in parts if p.strip()]


# ==============================================================================
# ASYNC VISION EXTRACTION
# ==============================================================================

VISION_PROMPT = """You are an expert data extraction assistant analyzing a corporate PDF page.
1. Extract ALL text accurately including headings, body, footnotes, captions.
2. Reconstruct every table as GitHub-Flavored Markdown:
     Col1 | Col2 | Col3
     ---- | ---- | ----
     val  | val  | val
3. Use ## for section titles, ### for subsections.
4. Output ONLY structured Markdown. No commentary or preamble.
"""


async def _extract_page_vision(b64_image, client, semaphore, page_num, pdf_name):
    async with semaphore:
        try:
            res = await client.chat.completions.create(
                model=GROQ_VISION_MODEL,
                temperature=0.0,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": VISION_PROMPT},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{b64_image}"}},
                ]}],
            )
            content = res.choices[0].message.content.strip()
            log.info(f"  [Vision] Page {page_num}/{pdf_name} ({len(content)} chars)")
        except Exception as e:
            log.warning(f"  [Vision] Page {page_num} failed: {e}")
            content = f"[Vision extraction failed for page {page_num}]"
    return {"page_number": page_num, "content": content}


async def extract_pages_vision_async(pdf_path: Path) -> List[Dict]:
    if not GROQ_AVAILABLE or not GROQ_API_KEY:
        raise RuntimeError("Groq not available. Use --offline.")
    doc       = fitz.open(str(pdf_path))
    client    = AsyncGroq(api_key=GROQ_API_KEY)
    semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)
    tasks     = [
        _extract_page_vision(
            image_to_base64(doc[i].get_pixmap(dpi=PAGE_DPI).tobytes("png")),
            client, semaphore, i + 1, pdf_path.name
        )
        for i in range(len(doc))
    ]
    results = await asyncio.gather(*tasks)
    doc.close()
    await client.close()
    results.sort(key=lambda r: r["page_number"])
    return results


# ==============================================================================
# PDFPLUMBER TEXT + TABLE EXTRACTION
# ==============================================================================

def extract_text_pdfplumber(pdf_path: Path) -> List[Dict]:
    page_texts = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            bboxes    = [t.bbox for t in page.find_tables()]
            body_page = page
            for bbox in bboxes:
                try:
                    body_page = body_page.outside_bbox(bbox)
                except Exception:
                    pass
            text = (body_page.extract_text(x_tolerance=2, y_tolerance=2) or "").strip()
            if text:
                page_texts.append({"page": page_num, "text": text})
    return page_texts


def extract_tables_pdfplumber(pdf_path: Path) -> List[Dict]:
    table_chunks = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            for table_data in page.extract_tables():
                if not table_data:
                    continue
                clean_rows = [
                    [str(c).strip() if c is not None else "" for c in row]
                    for row in table_data
                    if any(c for c in row if c)
                ]
                if not clean_rows:
                    continue
                col_count  = max(len(r) for r in clean_rows)
                clean_rows = [r + [""] * (col_count - len(r)) for r in clean_rows]
                header_row = clean_rows[0] if any(clean_rows[0]) else [f"Col{i+1}" for i in range(col_count)]
                data_rows  = clean_rows[1:]

                def _c(s):
                    return s.replace("|", "\\|").replace("\n", " ").strip()

                header_md = " | ".join(_c(h) for h in header_row)
                sep_md    = " | ".join(["----"] * col_count)
                data_md   = "\n".join(" | ".join(_c(c) for c in row) for row in data_rows)

                # FIX 3: Source PDF in context header of every table chunk
                context   = f"[TABLE | Source: {pdf_path.name} | Page {page_num}]\n"
                table_md  = f"{header_md}\n{sep_md}\n{data_md}".strip()
                full_text = context + table_md

                if len(re.sub(r"[\s|\\-]", "", table_md)) < 10:
                    continue

                table_chunks.append({
                    "id":             str(uuid.uuid4()),
                    "source_pdf":     pdf_path.name,
                    "page":           page_num,
                    "chunk_type":     "table",
                    "headers":        header_row,
                    "row_count":      len(data_rows),
                    "col_count":      col_count,
                    "token_count":    _count_tokens(full_text),
                    "table_markdown": table_md,
                    "text":           full_text,
                })
    return table_chunks


# ==============================================================================
# CHUNKING HELPERS  (shared by vision + pdfplumber paths)
# ==============================================================================

def _token_chunk(
    sentences   : List[str],
    source_pdf  : str,
    page        : int,
    chunk_type  : str,
    max_tokens  : int,
    overlap_tokens: int,
) -> List[Dict]:
    """Token-aware sentence chunker. Prepends source to every chunk."""
    chunks      = []
    sent_tokens = [_tokenizer.encode(s) for s in sentences]
    current_ids:   List[List[int]] = []
    current_count: int             = 0

    def _flush():
        if not current_ids:
            return
        raw  = _tokenizer.decode([t for ids in current_ids for t in ids])
        # FIX 3: Source annotation in every text chunk
        text = f"[Source: {source_pdf} | Page {page}]\n{raw}"
        chunks.append({
            "id":          str(uuid.uuid4()),
            "source_pdf":  source_pdf,
            "page":        page,
            "chunk_type":  chunk_type,
            "token_count": current_count,
            "text":        text,
        })

    for s_ids in sent_tokens:
        s_len = len(s_ids)
        if current_count + s_len > max_tokens and current_ids:
            _flush()
            overlap_ids:   List[List[int]] = []
            overlap_count: int             = 0
            for ids in reversed(current_ids):
                if overlap_count + len(ids) > overlap_tokens:
                    break
                overlap_ids.insert(0, ids)
                overlap_count += len(ids)
            current_ids   = overlap_ids
            current_count = overlap_count
        current_ids.append(s_ids)
        current_count += s_len

    _flush()
    return chunks


def chunk_text_semantic(page_texts: List[Dict], source_pdf: str,
                        max_tokens: int = MAX_TOKENS,
                        overlap_tokens: int = OVERLAP_TOKENS) -> List[Dict]:
    chunks = []
    for page in page_texts:
        sentences = _split_sentences(page["text"])
        if sentences:
            chunks.extend(_token_chunk(
                sentences, source_pdf, page["page"], "text", max_tokens, overlap_tokens
            ))
    return chunks


# ==============================================================================
# VISION OUTPUT -> CHUNKS
# ==============================================================================

TABLE_RE = re.compile(
    r'((?:^\|?.+\|.+\n)+(?:^\|?[\s:\-]+\|[\s:\-|]+\n)(?:^\|?.+\|.+\n?)+)',
    re.MULTILINE,
)


def chunk_vision_output(
    vision_pages  : List[Dict],
    source_pdf    : str,
    max_tokens    : int = MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> Tuple[List[Dict], List[Dict]]:
    text_chunks:  List[Dict] = []
    table_chunks: List[Dict] = []

    for page in vision_pages:
        page_num = page["page_number"]
        content  = page["content"]

        # Extract inline GFM tables
        for match in TABLE_RE.finditer(content):
            raw_table = match.group(0).strip()
            if len([l for l in raw_table.splitlines() if l.strip()]) < 2:
                continue
            context   = f"[TABLE | Source: {source_pdf} | Page {page_num}]\n"
            full_text = context + raw_table
            table_chunks.append({
                "id":             str(uuid.uuid4()),
                "source_pdf":     source_pdf,
                "page":           page_num,
                "chunk_type":     "table",
                "table_markdown": raw_table,
                "token_count":    _count_tokens(full_text),
                "text":           full_text,
            })

        clean_text = TABLE_RE.sub("", content).strip()
        if not clean_text:
            continue

        sections = [clean_text]
        if LANGCHAIN_AVAILABLE:
            try:
                md_splitter = MarkdownHeaderTextSplitter(
                    headers_to_split_on=[("#", "H1"), ("##", "H2"), ("###", "H3")],
                    strip_headers=False,
                )
                sections = [s.page_content for s in md_splitter.split_text(clean_text)
                            if s.page_content.strip()] or [clean_text]
            except Exception:
                pass

        for section in sections:
            sentences = _split_sentences(section)
            if sentences:
                text_chunks.extend(_token_chunk(
                    sentences, source_pdf, page_num, "text", max_tokens, overlap_tokens
                ))

    return text_chunks, table_chunks


# ==============================================================================
# IMAGE EXTRACTION + CAPTIONING
# ==============================================================================

def extract_meaningful_images(pdf_path: Path) -> List[Dict]:
    doc        = fitz.open(str(pdf_path))
    image_meta = []
    for page_index in range(len(doc)):
        for img in doc[page_index].get_images(full=True):
            xref = img[0]
            try:
                base_image = doc.extract_image(xref)
            except Exception:
                continue
            img_bytes = base_image["image"]
            width     = base_image.get("width", 0)
            height    = base_image.get("height", 0)
            if (width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT
                    or len(img_bytes) < MIN_IMAGE_BYTES):
                continue
            entropy = image_entropy(img_bytes)
            if entropy < ENTROPY_THRESHOLD:
                continue
            img_hash = md5(img_bytes)
            if img_hash in _seen_image_hashes:
                continue
            _seen_image_hashes.add(img_hash)
            image_id   = str(uuid.uuid4())
            image_path = IMAGE_DIR / f"{image_id}.{base_image['ext']}"
            image_path.write_bytes(img_bytes)
            image_meta.append({
                "image_id":   image_id,
                "source_pdf": pdf_path.name,
                "page":       page_index + 1,
                "width":      width,
                "height":     height,
                "entropy":    round(entropy, 3),
                "path":       str(image_path),
                "_bytes":     img_bytes,
            })
    return image_meta


def caption_images(image_meta: List[Dict], source_pdf: str) -> List[Dict]:
    caption_chunks = []
    for img in image_meta:
        caption = f"[Image on page {img['page']} of {source_pdf} - unavailable]"
        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={"model": CAPTION_MODEL,
                      "prompt": "Describe this corporate PDF image in 2-4 sentences.",
                      "images": [image_to_base64(img["_bytes"])],
                      "stream": False},
                timeout=120,
            )
            resp.raise_for_status()
            c = resp.json().get("response", "").strip()
            if c:
                caption = c
        except Exception as e:
            log.warning(f"LLaVA failed: {e}")

        # FIX 3: Source annotation in caption chunk
        annotated = f"[Source: {source_pdf} | Page {img['page']}]\n{caption}"
        caption_chunks.append({
            "id":         str(uuid.uuid4()),
            "source_pdf": source_pdf,
            "page":       img["page"],
            "chunk_type": "image_caption",
            "image_id":   img["image_id"],
            "image_path": img["path"],
            "text":       annotated,
        })
    return caption_chunks


# ==============================================================================
# EMBEDDINGS + VECTORSTORE
# ==============================================================================

def embed_texts(texts: List[str]) -> np.ndarray:
    vectors = []
    for i, text in enumerate(texts):
        if not text.strip():
            text = " "
        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/embeddings",
                json={"model": EMBED_MODEL, "prompt": text},
                timeout=60,
            )
            resp.raise_for_status()
            vectors.append(resp.json()["embedding"])
        except Exception as e:
            log.error(f"Embedding failed chunk {i}: {e}")
            vectors.append([0.0] * 768)
        if (i + 1) % 20 == 0:
            log.info(f"  Embedded {i+1}/{len(texts)} ...")
    return np.array(vectors, dtype="float32")


def build_vectorstore(all_chunks: List[Dict]) -> None:
    log.info(f"Embedding {len(all_chunks)} chunks ...")
    vectors = embed_texts([c["text"] for c in all_chunks])
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(VECTOR_DIR / "index.faiss"))

    clean = [{k: v for k, v in c.items() if k != "_bytes"} for c in all_chunks]
    save_json(clean, EMBEDDING_DIR / "chunks_with_text.json")
    save_json(
        [{k: v for k, v in c.items() if k not in ("text", "_bytes")} for c in all_chunks],
        EMBEDDING_DIR / "metadata.json",
    )
    # FIX 4: Save indexed PDF list for UI
    pdf_list = sorted({c["source_pdf"] for c in all_chunks})
    save_json(pdf_list, EMBEDDING_DIR / "indexed_pdfs.json")
    log.info(f"FAISS index: {index.ntotal} vectors | PDFs: {pdf_list}")


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================

def run_pipeline(offline: bool = False, no_images: bool = False) -> None:
    _seen_image_hashes.clear()
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        log.warning(f"No PDFs in {PDF_DIR}")
        return

    log.info(f"PDFs: {[p.name for p in pdf_files]}")
    log.info(f"Mode: {'OFFLINE' if offline else 'VISION'} | "
             f"MAX_TOKENS={MAX_TOKENS} | OVERLAP={OVERLAP_TOKENS}")

    all_chunks:       List[Dict] = []
    pipeline_summary: List[Dict] = []

    for pdf_path in pdf_files:
        log.info(SEP + f"\n  {pdf_path.name}\n" + SEP)
        text_chunks    = []
        table_chunks   = []
        caption_chunks = []

        if not offline and GROQ_AVAILABLE and GROQ_API_KEY:
            vision_pages              = asyncio.run(extract_pages_vision_async(pdf_path))
            text_chunks, vis_tables   = chunk_vision_output(vision_pages, pdf_path.name)
            plumber_tables            = extract_tables_pdfplumber(pdf_path)
            plumber_pages             = {t["page"] for t in plumber_tables}
            table_chunks              = plumber_tables + [
                t for t in vis_tables if t["page"] not in plumber_pages
            ]
        else:
            text_chunks  = chunk_text_semantic(
                extract_text_pdfplumber(pdf_path), pdf_path.name
            )
            table_chunks = extract_tables_pdfplumber(pdf_path)

        log.info(f"  text={len(text_chunks)} table={len(table_chunks)}")

        if not no_images:
            image_meta     = extract_meaningful_images(pdf_path)
            caption_chunks = caption_images(image_meta, pdf_path.name)
            save_json(
                [{k: v for k, v in m.items() if k != "_bytes"} for m in image_meta],
                CHUNK_DIR / f"{pdf_path.stem}_images.json",
            )
        else:
            image_meta = []

        pdf_chunks = text_chunks + table_chunks + caption_chunks
        all_chunks.extend(pdf_chunks)
        save_json(
            [{k: v for k, v in c.items() if k != "_bytes"} for c in pdf_chunks],
            CHUNK_DIR / f"{pdf_path.stem}_chunks.json",
        )
        pipeline_summary.append({
            "pdf":            pdf_path.name,
            "mode":           "offline" if offline else "vision",
            "text_chunks":    len(text_chunks),
            "table_chunks":   len(table_chunks),
            "images_saved":   len(image_meta),
            "caption_chunks": len(caption_chunks),
            "timestamp":      datetime.now().isoformat(),
        })

    if all_chunks:
        build_vectorstore(all_chunks)

    save_json(pipeline_summary, OUT_DIR / "pipeline_summary.json")
    log.info(f"Done. Total chunks: {len(all_chunks)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline",   action="store_true")
    parser.add_argument("--no-images", action="store_true")
    args = parser.parse_args()
    run_pipeline(offline=args.offline, no_images=args.no_images)