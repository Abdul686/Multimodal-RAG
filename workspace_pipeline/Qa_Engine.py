"""
RAG Query & Answer Engine
=========================
Reads the artefacts produced by pipeline.py and answers questions using:

  1. Hybrid Retrieval  -- BM25 (keyword) + FAISS (vector) fused with
                          Reciprocal Rank Fusion (RRF).
                          Neither alone is sufficient:
                            - BM25 catches exact keyword matches (e.g. "Severity 1",
                              "HIPAA") that dense vectors often miss.
                            - Vector search catches semantic paraphrases and
                              synonyms that keyword search misses.
                          RRF merges both ranked lists without needing to tune
                          score thresholds — it only uses rank positions.

  2. Structured Table   -- Table chunks (chunk_type == "table") carry a
     Rendering            `table_markdown` field produced by the pipeline.
                          At prompt-build time these are injected as fenced
                          Markdown blocks so the LLM sees proper column headers
                          and aligned rows rather than a run-on pipe string.

  3. Answer Generation  -- llama3:latest via Ollama.
                          Chosen over llama3.2:1b (too small for multi-chunk
                          synthesis) and gemma3:4b (weaker instruction-following
                          on structured data) for this task.

READ-ONLY by design
-------------------
This file writes NOTHING to disk. It only reads two files that pipeline.py
already created:
    output/embeddings/chunks_with_text.json
    output/vectorstore/index.faiss

The BM25 index is built in memory at startup and discarded when the process
exits — there is no reason to persist it because rebuilding it from the
already-loaded chunk list takes under a second.

Logs go to the console only (StreamHandler). No log file is created so
this engine cannot pollute the pipeline output directory.

Dependencies:
    pip install rank-bm25 faiss-cpu numpy requests
"""

import json
import re
import logging
import requests
import numpy as np
import faiss

from pathlib import Path
from typing  import List, Dict, Tuple, Optional
from rank_bm25 import BM25Okapi

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# -- Pipeline output paths (READ-ONLY) ----------------------------------------
# Point these at the directory where pipeline.py wrote its output.
# This engine never creates, modifies, or deletes anything here.
BASE_DIR      = Path(__file__).parent
PIPELINE_OUT  = BASE_DIR / "output"                        # pipeline.py output root
CHUNKS_FILE   = PIPELINE_OUT / "embeddings" / "chunks_with_text.json"
FAISS_FILE    = PIPELINE_OUT / "vectorstore" / "index.faiss"

# -- Ollama --------------------------------------------------------------------
OLLAMA_BASE_URL = "http://localhost:11434"
EMBED_MODEL     = "nomic-embed-text"   # must match pipeline.py
ANSWER_MODEL    = "llama3:latest"      # best fit for structured multi-chunk QA
#  alternatives (swap in if needed):
#    ANSWER_MODEL  = "llama3.2:1b"     # fastest, weaker synthesis
#    ANSWER_MODEL  = "gemma3:4b"       # good general QA, weaker on tables

# -- Hybrid retrieval ----------------------------------------------------------
BM25_TOP_K    = 20    # candidates from BM25 before fusion
VECTOR_TOP_K  = 20    # candidates from FAISS before fusion
FINAL_TOP_K   = 5     # results returned after RRF fusion
RRF_K         = 60    # RRF constant  (standard value; higher = smoother merge)

# -- Answer generation ---------------------------------------------------------
MAX_CONTEXT_CHUNKS = 5      # max chunks injected into the prompt
LLM_TEMPERATURE    = 0.1    # low temp = factual, deterministic answers
LLM_TIMEOUT        = 120    # seconds

# ==============================================================================
# LOGGING  — console only, no file created
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(),   # terminal only — no disk writes
    ],
)
log = logging.getLogger("qa_engine")

SEP = "-" * 60

# ==============================================================================
# DATA LOADING
# ==============================================================================

def load_chunks() -> List[Dict]:
    """
    Load all chunks produced by pipeline.py.
    Raises FileNotFoundError with a helpful message if the pipeline
    has not been run yet.
    """
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {CHUNKS_FILE}\n"
            "Run pipeline.py first to ingest your PDFs."
        )
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    log.info(f"Loaded {len(chunks)} chunks from {CHUNKS_FILE.name}")
    return chunks


def load_faiss_index() -> faiss.Index:
    """Load the FAISS index built by pipeline.py."""
    if not FAISS_FILE.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {FAISS_FILE}\n"
            "Run pipeline.py first."
        )
    index = faiss.read_index(str(FAISS_FILE))
    log.info(f"Loaded FAISS index: {index.ntotal} vectors, dim={index.d}")
    return index

# ==============================================================================
# EMBEDDING  (reuse same Ollama model as pipeline.py)
# ==============================================================================

def embed_query(query: str) -> np.ndarray:
    """
    Embed a single query string with nomic-embed-text.
    Returns a float32 array of shape (1, dim), L2-normalised.
    """
    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": query},
        timeout=60,
    )
    resp.raise_for_status()
    vec = np.array(resp.json()["embedding"], dtype="float32").reshape(1, -1)
    faiss.normalize_L2(vec)
    return vec

# ==============================================================================
# BM25 INDEX
# ==============================================================================

def _tokenize_for_bm25(text: str) -> List[str]:
    """
    Simple whitespace + punctuation tokeniser.
    Lowercases and strips non-alphanumeric chars so BM25 term
    frequencies are cleaner (e.g. "passcode." == "passcode").
    """
    text  = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    return tokens


def build_bm25_index(chunks: List[Dict]) -> BM25Okapi:
    """Build a BM25Okapi index over the `text` field of all chunks."""
    corpus = [_tokenize_for_bm25(c["text"]) for c in chunks]
    index  = BM25Okapi(corpus)
    log.info(f"BM25 index built over {len(corpus)} documents")
    return index

# ==============================================================================
# RECIPROCAL RANK FUSION
# ==============================================================================

def reciprocal_rank_fusion(
    ranked_lists: List[List[int]],
    k: int = RRF_K,
) -> List[Tuple[int, float]]:
    """
    Merge multiple ranked lists of chunk indices using RRF.

    RRF score for document d  =  sum over lists of  1 / (k + rank(d))

    Where rank is 1-based (rank 1 = best result in that list).
    Returns a list of (chunk_index, rrf_score) sorted descending.

    Why RRF over score normalisation?
      - BM25 scores are unbounded floats; FAISS cosine scores are [0, 1].
        Min-max normalisation is sensitive to outliers and requires knowing
        the score range in advance.
      - RRF only uses rank positions, so it is robust regardless of
        absolute score magnitudes and requires no hyperparameter tuning
        beyond k (which is stable at 60 across most datasets).
    """
    scores: Dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, doc_idx in enumerate(ranked, start=1):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

# ==============================================================================
# HYBRID RETRIEVAL
# ==============================================================================

def hybrid_retrieve(
    query:        str,
    chunks:       List[Dict],
    bm25_index:   BM25Okapi,
    faiss_index:  faiss.Index,
    bm25_top_k:   int = BM25_TOP_K,
    vector_top_k: int = VECTOR_TOP_K,
    final_top_k:  int = FINAL_TOP_K,
    filter_type:  Optional[str] = None,
) -> List[Dict]:
    """
    Two-stage hybrid retrieval:

    Stage 1 — Independent retrieval
        BM25  : tokenise query, score all chunks, take top bm25_top_k by score.
        FAISS : embed query, search index, take top vector_top_k by cosine sim.

    Stage 2 — RRF fusion
        Merge both ranked lists with RRF to produce a single ranked list.
        Take the top final_top_k results.

    Optional filter_type restricts results to 'text', 'table', or
    'image_caption' before returning (applied post-fusion so both
    retrieval stages still consider all chunk types).
    """
    query_tokens = _tokenize_for_bm25(query)

    # ---- BM25 retrieval ------------------------------------------------------
    bm25_scores = bm25_index.get_scores(query_tokens)    # shape: (N,)
    # argsort descending, take top k
    bm25_ranked = np.argsort(bm25_scores)[::-1][:bm25_top_k].tolist()

    log.debug(
        f"BM25 top-3 scores: "
        + ", ".join(
            f"idx={i} s={bm25_scores[i]:.3f} [{chunks[i]['chunk_type']}]"
            for i in bm25_ranked[:3]
        )
    )

    # ---- Vector retrieval ----------------------------------------------------
    q_vec = embed_query(query)                           # shape: (1, dim)
    distances, indices = faiss_index.search(q_vec, vector_top_k)
    vector_ranked = [int(i) for i in indices[0] if i >= 0]

    log.debug(
        f"Vector top-3 scores: "
        + ", ".join(
            f"idx={i} s={distances[0][j]:.3f} [{chunks[i]['chunk_type']}]"
            for j, i in enumerate(vector_ranked[:3])
        )
    )

    # ---- RRF fusion ----------------------------------------------------------
    fused = reciprocal_rank_fusion([bm25_ranked, vector_ranked])

    # ---- Collect results, apply optional type filter -----------------------
    results: List[Dict] = []
    for chunk_idx, rrf_score in fused:
        if chunk_idx >= len(chunks):
            continue
        chunk = chunks[chunk_idx]

        if filter_type and chunk.get("chunk_type") != filter_type:
            continue

        results.append({
            **chunk,
            "rrf_score":    round(rrf_score, 6),
            "bm25_score":   round(float(bm25_scores[chunk_idx]), 4),
            "vector_score": round(
                float(distances[0][vector_ranked.index(chunk_idx)])
                if chunk_idx in vector_ranked else 0.0,
                4,
            ),
        })

        if len(results) >= final_top_k:
            break

    log.info(
        f"Hybrid retrieval: {len(results)} results "
        f"(bm25_pool={len(bm25_ranked)}, vector_pool={len(vector_ranked)})"
    )
    return results

# ==============================================================================
# PROMPT BUILDING  —  structured table representation
# ==============================================================================

def _format_chunk_for_prompt(chunk: Dict, index: int) -> str:
    """
    Format a single retrieved chunk for injection into the LLM prompt.

    Text / image_caption chunks  ->  plain prose block with source citation.
    Table chunks                 ->  fenced Markdown code block using the
                                     `table_markdown` field (proper GFM table
                                     with header row + separator).

    Using a fenced block for tables signals to the LLM that this is
    structured data, which improves column-level reasoning compared to
    injecting a raw pipe string in the middle of prose context.
    """
    chunk_type  = chunk.get("chunk_type", "text")
    source_pdf  = chunk.get("source_pdf", "unknown")
    page        = chunk.get("page", "?")
    citation    = f"[Source {index}: {source_pdf}, page {page}]"

    if chunk_type == "table":
        # Use the clean table_markdown (no context-header prefix) for the
        # fenced block so the LLM sees a pure GFM table.
        table_md = chunk.get("table_markdown", chunk.get("text", ""))
        headers  = chunk.get("headers", [])
        header_hint = (
            f"  Columns: {', '.join(str(h) for h in headers)}"
            if headers else ""
        )
        return (
            f"{citation}  [TABLE]{header_hint}\n"
            f"```\n{table_md}\n```"
        )

    # text or image_caption — plain prose
    text = chunk.get("text", "").strip()
    return f"{citation}\n{text}"


def build_prompt(query: str, retrieved_chunks: List[Dict]) -> str:
    """
    Construct the full prompt for llama3:latest.

    Structure:
      [System instruction]
      [Context block — one section per retrieved chunk]
      [Question]
      [Answer instruction]

    Design choices:
      - System instruction anchors the model to be factual and cite sources.
      - Table chunks are separated visually with a fenced block so the model
        treats them as structured data, not prose.
      - "Answer instruction" at the end is repeated after the context to
        counteract the "lost-in-the-middle" problem where LLMs ignore
        instructions placed only at the top of a long context.
    """
    system = (
        "You are a precise technical assistant answering questions about "
        "IBM MaaS360 Enterprise Mobile Management documentation.\n"
        "Rules:\n"
        "  - Answer ONLY from the provided context. Do not hallucinate.\n"
        "  - If the answer involves a table, present the relevant rows clearly.\n"
        "  - Cite the source number (e.g. [Source 1]) for every claim.\n"
        "  - If the context does not contain enough information, say so explicitly.\n"
        "  - Be concise but complete."
    )

    context_parts = []
    for i, chunk in enumerate(retrieved_chunks[:MAX_CONTEXT_CHUNKS], start=1):
        context_parts.append(_format_chunk_for_prompt(chunk, i))

    context_block = "\n\n".join(context_parts)

    prompt = (
        f"{system}\n\n"
        f"{'=' * 60}\n"
        f"CONTEXT\n"
        f"{'=' * 60}\n"
        f"{context_block}\n\n"
        f"{'=' * 60}\n"
        f"QUESTION\n"
        f"{'=' * 60}\n"
        f"{query}\n\n"
        f"{'=' * 60}\n"
        f"ANSWER (cite sources; use Markdown for tables if relevant)\n"
        f"{'=' * 60}\n"
    )
    return prompt

# ==============================================================================
# ANSWER GENERATION  (llama3:latest via Ollama)
# ==============================================================================

def generate_answer(prompt: str) -> str:
    """
    Send the prompt to llama3:latest and return the generated answer string.

    Why llama3:latest over the other available models?
      - llama3.2:1b  : Only 1B parameters. Adequate for simple Q&A but
                        struggles to synthesise information across 5 chunks
                        and reason over structured table data simultaneously.
      - gemma3:4b    : Strong general-purpose model but its instruction
                        adherence on structured-data prompts (tables, citations)
                        is less reliable than llama3 at this context length.
      - llama3:latest: 8B parameters, strong instruction-following, good
                        structured-output adherence, and the 8K context window
                        comfortably fits 5 chunks of 256 tokens each plus
                        the system prompt and question.
    """
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model":  ANSWER_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": LLM_TEMPERATURE,
                    "num_predict": 1024,   # max output tokens
                },
            },
            timeout=LLM_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()

    except requests.exceptions.Timeout:
        return "[ERROR] LLM request timed out. Is Ollama running?"
    except requests.exceptions.ConnectionError:
        return "[ERROR] Cannot connect to Ollama. Run: ollama serve"
    except Exception as e:
        return f"[ERROR] LLM generation failed: {e}"

# ==============================================================================
# PUBLIC QUERY FUNCTION
# ==============================================================================

def ask(
    question:     str,
    chunks:       List[Dict],
    bm25_index:   BM25Okapi,
    faiss_index:  faiss.Index,
    filter_type:  Optional[str]  = None,
    show_sources: bool            = True,
) -> Dict:
    """
    End-to-end RAG pipeline for a single question.

    Returns a dict with keys:
        question        : the original question
        answer          : generated answer string
        sources         : list of retrieved chunk dicts (with scores)
        prompt          : the full prompt sent to the LLM (for debugging)
    """
    log.info(f"Question: {question}")

    # 1. Hybrid retrieval
    retrieved = hybrid_retrieve(
        query=question,
        chunks=chunks,
        bm25_index=bm25_index,
        faiss_index=faiss_index,
        filter_type=filter_type,
    )

    if not retrieved:
        return {
            "question": question,
            "answer":   "No relevant context found in the knowledge base.",
            "sources":  [],
            "prompt":   "",
        }

    # 2. Build structured prompt
    prompt = build_prompt(question, retrieved)

    # 3. Generate answer
    answer = generate_answer(prompt)

    log.info(f"Answer generated ({len(answer)} chars)")

    return {
        "question": question,
        "answer":   answer,
        "sources":  retrieved,
        "prompt":   prompt,
    }

# ==============================================================================
# RESULT DISPLAY
# ==============================================================================

def display_result(result: Dict, show_sources: bool = True) -> None:
    """Pretty-print a result dict from ask()."""
    print("\n" + "=" * 60)
    print(f"QUESTION: {result['question']}")
    print("=" * 60)
    print(f"\nANSWER:\n{result['answer']}")

    if show_sources and result.get("sources"):
        print(f"\n{'-' * 60}")
        print(f"RETRIEVED SOURCES  ({len(result['sources'])} chunks)")
        print(f"{'-' * 60}")
        for i, src in enumerate(result["sources"], start=1):
            chunk_type  = src.get("chunk_type", "?")
            source_pdf  = src.get("source_pdf", "?")
            page        = src.get("page", "?")
            rrf         = src.get("rrf_score", 0)
            bm25        = src.get("bm25_score", 0)
            vec         = src.get("vector_score", 0)

            print(
                f"  [{i}] {chunk_type:<14}  page={page:<3}  "
                f"rrf={rrf:.4f}  bm25={bm25:.3f}  vec={vec:.3f}"
                f"  | {source_pdf}"
            )

            # For table chunks, show the header row so the user can see
            # what columns were retrieved without printing the whole table
            if chunk_type == "table":
                headers = src.get("headers", [])
                if headers:
                    print(f"       Columns: {' | '.join(str(h) for h in headers)}")

            # Show a text preview for non-table chunks
            else:
                preview = src.get("text", "")[:120].replace("\n", " ").strip()
                print(f"       Preview: {preview}...")

    print("=" * 60 + "\n")

# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":

    print(SEP)
    print("RAG QA ENGINE  —  loading artefacts ...")
    print(SEP)

    # --- Load pipeline artefacts once -----------------------------------------
    chunks      = load_chunks()
    faiss_index = load_faiss_index()

    # --- Build BM25 index once (in-memory, fast) ------------------------------
    print("Building BM25 index ...")
    bm25_index = build_bm25_index(chunks)

    print(f"\nReady. Using '{ANSWER_MODEL}' for answer generation.")
    print(f"Chunk corpus: {len(chunks)} total  "
          f"({sum(1 for c in chunks if c['chunk_type']=='text')} text, "
          f"{sum(1 for c in chunks if c['chunk_type']=='table')} table, "
          f"{sum(1 for c in chunks if c['chunk_type']=='image_caption')} image_caption)")
    print(SEP)

    # =========================================================================
    # DEMO QUERIES
    # =========================================================================

    demo_questions = [
        # -- Factual text question -------------------------------------------
        "What passcode settings does MaaS360 recommend for mobile devices?",

        # -- Table-heavy question (case severity / response times) -----------
        "What are the case severity levels and their targeted response times?",

        # -- Cross-document question -----------------------------------------
        "How does MaaS360 handle device encryption differently on iOS vs Android?",

        # -- Support process question ----------------------------------------
        "What steps should I take before contacting MaaS360 technical support?",

        # -- Escalation question (tests table retrieval) ---------------------
        "What happens if a critical ticket is not resolved within 4 hours?",
    ]

    for question in demo_questions:
        result = ask(
            question=question,
            chunks=chunks,
            bm25_index=bm25_index,
            faiss_index=faiss_index,
            show_sources=True,
        )
        display_result(result, show_sources=True)

    # =========================================================================
    # INTERACTIVE MODE
    # =========================================================================

    print("\nEntering interactive mode. Type 'exit' to quit.")
    print("Optional prefixes: 'table:' or 'text:' to restrict chunk type.\n")

    while True:
        try:
            user_input = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input or user_input.lower() in ("exit", "quit", "q"):
            print("Goodbye.")
            break

        # Allow optional type prefix  e.g.  "table: what are the SLAs?"
        filter_type = None
        if user_input.lower().startswith("table:"):
            filter_type = "table"
            user_input  = user_input[6:].strip()
        elif user_input.lower().startswith("text:"):
            filter_type = "text"
            user_input  = user_input[5:].strip()

        result = ask(
            question=user_input,
            chunks=chunks,
            bm25_index=bm25_index,
            faiss_index=faiss_index,
            filter_type=filter_type,
            show_sources=True,
        )
        display_result(result, show_sources=True)