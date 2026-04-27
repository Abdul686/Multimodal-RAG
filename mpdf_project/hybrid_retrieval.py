"""
Hybrid Retrieval + Reranker + Streamlit QA Interface
=====================================================
Works on top of the index built by merged_rag_pipeline.py

Hybrid Retrieval Strategy:
  1. Dense retrieval  — FAISS (nomic-embed-text cosine similarity)
  2. Sparse retrieval — BM25 (keyword / exact-match)
  3. Score fusion     — Reciprocal Rank Fusion (RRF)
  4. Reranking        — cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2)
  5. Answer generation— Groq (Llama 3.3 70B) with retrieved context

Run:
    streamlit run hybrid_retrieval_app.py

Requirements (add to requirements.txt if missing):
    streamlit
    rank-bm25
    sentence-transformers
    groq
"""

import os
import json
import math
import time
import requests
import numpy as np
import faiss
import streamlit as st

from pathlib import Path
from typing  import List, Dict, Optional, Tuple
from dotenv  import load_dotenv

from rank_bm25             import BM25Okapi
from sentence_transformers import CrossEncoder
from groq                  import Groq

load_dotenv()

# ==============================================================================
# CONFIGURATION
# ==============================================================================

BASE_DIR      = Path(__file__).parent
OUT_DIR       = BASE_DIR / "output"
EMBEDDING_DIR = OUT_DIR  / "embeddings"
VECTOR_DIR    = OUT_DIR  / "vectorstore"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL     = "nomic-embed-text"

GROQ_API_KEY    = os.getenv("GROQ_API_KEY", "")
GROQ_LLM_MODEL  = "llama-3.3-70b-versatile"   # for answer generation

RERANKER_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Retrieval knobs
DENSE_TOP_K   = 20   # candidates from FAISS before reranking
SPARSE_TOP_K  = 20   # candidates from BM25 before reranking
RRF_K         = 60   # RRF constant (standard = 60)
FINAL_TOP_K   = 5    # chunks passed to LLM after reranking

# Chunk type labels for UI display
TYPE_EMOJI = {
    "text":          "📄",
    "table":         "📊",
    "image_caption": "🖼️",
}

# ==============================================================================
# LOAD ARTIFACTS  (cached so Streamlit doesn't reload on every interaction)
# ==============================================================================

@st.cache_resource(show_spinner="Loading FAISS index ...")
def load_faiss_index():
    index_path = VECTOR_DIR / "index.faiss"
    if not index_path.exists():
        st.error(
            f"FAISS index not found at {index_path}. "
            "Run merged_rag_pipeline.py first."
        )
        st.stop()
    return faiss.read_index(str(index_path))


@st.cache_resource(show_spinner="Loading chunk store ...")
def load_chunks() -> List[Dict]:
    meta_path = EMBEDDING_DIR / "chunks_with_text.json"
    if not meta_path.exists():
        st.error(
            f"Chunk store not found at {meta_path}. "
            "Run merged_rag_pipeline.py first."
        )
        st.stop()
    return json.loads(meta_path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading cross-encoder reranker ...")
def load_reranker() -> CrossEncoder:
    return CrossEncoder(RERANKER_MODEL)


@st.cache_resource(show_spinner="Building BM25 index ...")
def build_bm25(chunks: List[Dict]) -> BM25Okapi:
    tokenized = [
        chunk["text"].lower().split()
        for chunk in chunks
    ]
    return BM25Okapi(tokenized)


# ==============================================================================
# EMBEDDING QUERY  (Ollama nomic-embed-text)
# ==============================================================================

def embed_query(query: str) -> np.ndarray:
    """Embed a single query string. Returns float32 array (1, dim)."""
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": query},
            timeout=30,
        )
        resp.raise_for_status()
        vec = np.array(resp.json()["embedding"], dtype="float32").reshape(1, -1)
        faiss.normalize_L2(vec)
        return vec
    except Exception as e:
        st.error(f"Embedding failed: {e}")
        st.stop()


# ==============================================================================
# DENSE RETRIEVAL  (FAISS)
# ==============================================================================

def dense_retrieve(
    query_vec : np.ndarray,
    index     : faiss.Index,
    chunks    : List[Dict],
    top_k     : int = DENSE_TOP_K,
    filter_pdf: Optional[str] = None,
    filter_type: Optional[str] = None,
) -> List[Tuple[int, float]]:
    """
    Returns list of (chunk_index, score) sorted by descending score.
    Over-fetches to allow post-filtering.
    """
    scores, indices = index.search(query_vec, top_k * 4)
    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        chunk = chunks[idx]
        if filter_pdf  and chunk.get("source_pdf") != filter_pdf:
            continue
        if filter_type and chunk.get("chunk_type") != filter_type:
            continue
        results.append((int(idx), float(score)))
        if len(results) >= top_k:
            break

    return results


# ==============================================================================
# SPARSE RETRIEVAL  (BM25)
# ==============================================================================

def sparse_retrieve(
    query     : str,
    bm25      : BM25Okapi,
    chunks    : List[Dict],
    top_k     : int = SPARSE_TOP_K,
    filter_pdf: Optional[str] = None,
    filter_type: Optional[str] = None,
) -> List[Tuple[int, float]]:
    """
    Returns list of (chunk_index, bm25_score) sorted by descending score.
    """
    tokenized_query = query.lower().split()
    scores          = bm25.get_scores(tokenized_query)

    # Apply filters before ranking
    for i, chunk in enumerate(chunks):
        if filter_pdf  and chunk.get("source_pdf") != filter_pdf:
            scores[i] = 0.0
        if filter_type and chunk.get("chunk_type") != filter_type:
            scores[i] = 0.0

    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in top_indices if scores[i] > 0]


# ==============================================================================
# RECIPROCAL RANK FUSION
# ==============================================================================

def reciprocal_rank_fusion(
    dense_results : List[Tuple[int, float]],
    sparse_results: List[Tuple[int, float]],
    k             : int = RRF_K,
) -> List[Tuple[int, float]]:
    """
    Fuse dense and sparse rankings using RRF.
    RRF score = Σ 1 / (k + rank_i)

    Higher RRF score = better combined rank.
    """
    rrf_scores: Dict[int, float] = {}

    for rank, (idx, _) in enumerate(dense_results, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank)

    for rank, (idx, _) in enumerate(sparse_results, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank)

    sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_results   # [(chunk_idx, rrf_score), ...]


# ==============================================================================
# CROSS-ENCODER RERANKING
# ==============================================================================

def rerank(
    query       : str,
    candidates  : List[Tuple[int, float]],
    chunks      : List[Dict],
    reranker    : CrossEncoder,
    top_k       : int = FINAL_TOP_K,
) -> List[Dict]:
    """
    Score (query, chunk_text) pairs with cross-encoder.
    Returns top_k chunks enriched with rerank_score and rrf_score.
    """
    if not candidates:
        return []

    pairs  = [(query, chunks[idx]["text"]) for idx, _ in candidates]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(scores, candidates),
        key=lambda x: x[0],
        reverse=True,
    )[:top_k]

    results = []
    for rerank_score, (idx, rrf_score) in ranked:
        chunk = dict(chunks[idx])
        chunk["rerank_score"] = float(rerank_score)
        chunk["rrf_score"]    = float(rrf_score)
        results.append(chunk)

    return results


# ==============================================================================
# FULL HYBRID PIPELINE
# ==============================================================================

def hybrid_retrieve(
    query       : str,
    index       : faiss.Index,
    chunks      : List[Dict],
    bm25        : BM25Okapi,
    reranker    : CrossEncoder,
    filter_pdf  : Optional[str] = None,
    filter_type : Optional[str] = None,
    final_top_k : int = FINAL_TOP_K,
) -> Tuple[List[Dict], Dict]:
    """
    Full hybrid retrieval:
        dense -> sparse -> RRF fusion -> cross-encoder rerank

    Returns (top_chunks, debug_info)
    """
    t0 = time.perf_counter()

    # 1. Dense
    query_vec     = embed_query(query)
    dense_results = dense_retrieve(query_vec, index, chunks,
                                   filter_pdf=filter_pdf,
                                   filter_type=filter_type)

    t1 = time.perf_counter()

    # 2. Sparse
    sparse_results = sparse_retrieve(query, bm25, chunks,
                                     filter_pdf=filter_pdf,
                                     filter_type=filter_type)

    t2 = time.perf_counter()

    # 3. RRF fusion
    fused = reciprocal_rank_fusion(dense_results, sparse_results)

    t3 = time.perf_counter()

    # 4. Rerank top candidates
    top_n_candidates = fused[:max(DENSE_TOP_K, SPARSE_TOP_K)]
    final_chunks     = rerank(query, top_n_candidates, chunks, reranker, final_top_k)

    t4 = time.perf_counter()

    debug = {
        "dense_candidates"  : len(dense_results),
        "sparse_candidates" : len(sparse_results),
        "fused_candidates"  : len(fused),
        "final_results"     : len(final_chunks),
        "time_dense_ms"     : round((t1 - t0) * 1000, 1),
        "time_sparse_ms"    : round((t2 - t1) * 1000, 1),
        "time_rrf_ms"       : round((t3 - t2) * 1000, 1),
        "time_rerank_ms"    : round((t4 - t3) * 1000, 1),
        "time_total_ms"     : round((t4 - t0) * 1000, 1),
    }

    return final_chunks, debug


# ==============================================================================
# ANSWER GENERATION  (Groq LLM)
# ==============================================================================

def build_context(chunks: List[Dict]) -> str:
    """Format retrieved chunks into a clean context block for the LLM."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("source_pdf", "unknown")
        page   = chunk.get("page", "?")
        ctype  = chunk.get("chunk_type", "text")
        text   = chunk.get("text", "").strip()
        parts.append(
            f"[{i}] ({ctype.upper()} | {source} | Page {page})\n{text}"
        )
    return "\n\n---\n\n".join(parts)


def generate_answer(query: str, chunks: List[Dict]) -> str:
    """Send query + context to Groq LLM and return the answer."""
    if not GROQ_API_KEY:
        return (
            "⚠️ GROQ_API_KEY not set. Add it to your .env file to enable "
            "answer generation. Retrieved chunks are shown below."
        )

    context = build_context(chunks)

    system_prompt = """You are a precise and helpful question-answering assistant.
Answer the user's question using ONLY the provided context chunks.
Rules:
- Cite sources using [1], [2], etc. matching the chunk numbers in context.
- If the answer is not in the context, say "I could not find this information in the provided documents."
- Be concise but complete. Use bullet points for multi-part answers.
- For table chunks, extract and present the relevant data clearly.
"""

    user_message = f"""Context:
{context}

Question: {query}

Answer:"""

    try:
        client   = Groq(api_key=GROQ_API_KEY)
        response = client.chat.completions.create(
            model       = GROQ_LLM_MODEL,
            temperature = 0.1,
            max_tokens  = 1024,
            messages    = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ Answer generation failed: {e}"


# ==============================================================================
# STREAMLIT UI
# ==============================================================================

def main():
    st.set_page_config(
        page_title = "RAG Question Answering",
        page_icon  = "🔍",
        layout     = "wide",
    )

    # ---- Custom CSS ----------------------------------------------------------
    st.markdown("""
    <style>
        .main-header {
            font-size: 2rem;
            font-weight: 700;
            background: linear-gradient(90deg, #4F8BF9, #A259FF);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.2rem;
        }
        .sub-header {
            color: #888;
            font-size: 0.95rem;
            margin-bottom: 1.5rem;
        }
        .chunk-card {
            background: #1e1e2e;
            border-left: 4px solid #4F8BF9;
            border-radius: 8px;
            padding: 14px 18px;
            margin-bottom: 12px;
            font-size: 0.88rem;
        }
        .chunk-table {
            border-left-color: #A259FF !important;
        }
        .chunk-image {
            border-left-color: #F9A84F !important;
        }
        .score-badge {
            background: #2d2d3e;
            border-radius: 4px;
            padding: 2px 8px;
            font-size: 0.78rem;
            color: #aaa;
            margin-right: 6px;
        }
        .answer-box {
            background: #12121f;
            border: 1px solid #333;
            border-radius: 10px;
            padding: 20px 24px;
            font-size: 0.95rem;
            line-height: 1.7;
        }
        .debug-row {
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
        }
        .debug-pill {
            background: #1e1e2e;
            border-radius: 20px;
            padding: 4px 12px;
            font-size: 0.8rem;
            color: #aaa;
        }
    </style>
    """, unsafe_allow_html=True)

    # ---- Header --------------------------------------------------------------
    st.markdown('<div class="main-header">🔍 RAG Question Answering</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">'
        'Hybrid Retrieval (Dense + BM25 + RRF) → Cross-Encoder Reranking → LLM Answer'
        '</div>',
        unsafe_allow_html=True,
    )

    # ---- Load artifacts ------------------------------------------------------
    index    = load_faiss_index()
    chunks   = load_chunks()
    reranker = load_reranker()
    bm25     = build_bm25(tuple(chunks))   # hashable for cache

    # ---- Sidebar: Filters & Settings -----------------------------------------
    with st.sidebar:
        st.header("⚙️ Settings")

        # PDF filter
        all_pdfs = sorted({c.get("source_pdf", "") for c in chunks if c.get("source_pdf")})
        pdf_options = ["All PDFs"] + all_pdfs
        selected_pdf = st.selectbox("Filter by PDF", pdf_options)
        filter_pdf = None if selected_pdf == "All PDFs" else selected_pdf

        # Chunk type filter
        type_options = ["All Types", "text", "table", "image_caption"]
        selected_type = st.selectbox("Filter by Chunk Type", type_options)
        filter_type = None if selected_type == "All Types" else selected_type

        # Top-K slider
        final_k = st.slider(
            "Number of chunks to retrieve",
            min_value=1, max_value=10, value=FINAL_TOP_K
        )

        st.divider()
        st.markdown(f"**Index stats**")
        st.markdown(f"- Total chunks: `{len(chunks)}`")
        st.markdown(f"- FAISS vectors: `{index.ntotal}`")
        pdf_count = len(all_pdfs)
        st.markdown(f"- PDFs indexed: `{pdf_count}`")

        chunk_types = {}
        for c in chunks:
            ct = c.get("chunk_type", "unknown")
            chunk_types[ct] = chunk_types.get(ct, 0) + 1
        for ct, count in chunk_types.items():
            st.markdown(f"- {TYPE_EMOJI.get(ct,'❓')} {ct}: `{count}`")

        st.divider()
        st.markdown("**Models**")
        st.markdown(f"- Embed: `{EMBED_MODEL}`")
        st.markdown(f"- Reranker: `{RERANKER_MODEL.split('/')[-1]}`")
        st.markdown(f"- LLM: `{GROQ_LLM_MODEL}`")

    # ---- Chat history --------------------------------------------------------
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render existing messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ---- Query input ---------------------------------------------------------
    query = st.chat_input("Ask a question about your documents ...")

    if query:
        # Show user message
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # Retrieval + answer
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and generating answer ..."):
                final_chunks, debug = hybrid_retrieve(
                    query       = query,
                    index       = index,
                    chunks      = chunks,
                    bm25        = bm25,
                    reranker    = reranker,
                    filter_pdf  = filter_pdf,
                    filter_type = filter_type,
                    final_top_k = final_k,
                )
                answer = generate_answer(query, final_chunks)

            # ---- Answer ------------------------------------------------------
            st.markdown("### 💬 Answer")
            st.markdown(
                f'<div class="answer-box">{answer}</div>',
                unsafe_allow_html=True,
            )

            # ---- Retrieved Chunks --------------------------------------------
            with st.expander(
                f"📚 Retrieved Chunks ({len(final_chunks)}) — click to expand",
                expanded=False,
            ):
                for i, chunk in enumerate(final_chunks, 1):
                    ctype      = chunk.get("chunk_type", "text")
                    source     = chunk.get("source_pdf", "?")
                    page       = chunk.get("page", "?")
                    text       = chunk.get("text", "")
                    r_score    = chunk.get("rerank_score", 0.0)
                    rrf_score  = chunk.get("rrf_score", 0.0)
                    tok_count  = chunk.get("token_count", "?")
                    emoji      = TYPE_EMOJI.get(ctype, "❓")

                    card_class = "chunk-card"
                    if ctype == "table":
                        card_class += " chunk-table"
                    elif ctype == "image_caption":
                        card_class += " chunk-image"

                    st.markdown(
                        f"""
                        <div class="{card_class}">
                          <div style="margin-bottom:6px;">
                            <b>[{i}] {emoji} {ctype.upper()}</b>
                            &nbsp;|&nbsp; 📄 {source}
                            &nbsp;|&nbsp; Page {page}
                            &nbsp;|&nbsp; 🪙 {tok_count} tokens
                          </div>
                          <div style="margin-bottom:8px;">
                            <span class="score-badge">rerank: {r_score:.3f}</span>
                            <span class="score-badge">rrf: {rrf_score:.4f}</span>
                          </div>
                          <div style="color:#ccc; white-space:pre-wrap;">{text[:600]}{"..." if len(text) > 600 else ""}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            # ---- Debug / Timing ----------------------------------------------
            with st.expander("🔬 Retrieval Debug Info", expanded=False):
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Dense candidates",  debug["dense_candidates"])
                col2.metric("Sparse candidates", debug["sparse_candidates"])
                col3.metric("After RRF fusion",  debug["fused_candidates"])
                col4.metric("Final (reranked)",  debug["final_results"])

                st.markdown("**Timing breakdown**")
                t_col1, t_col2, t_col3, t_col4 = st.columns(4)
                t_col1.metric("Dense (ms)",   debug["time_dense_ms"])
                t_col2.metric("Sparse (ms)",  debug["time_sparse_ms"])
                t_col3.metric("RRF (ms)",     debug["time_rrf_ms"])
                t_col4.metric("Rerank (ms)",  debug["time_rerank_ms"])
                st.info(f"⏱️ Total retrieval time: **{debug['time_total_ms']} ms**")

            # Store assistant message
            st.session_state.messages.append({
                "role":    "assistant",
                "content": answer,
            })

    # ---- Empty state ---------------------------------------------------------
    if not st.session_state.messages:
        st.info(
            "👆 Type a question in the chat box above to get started.\n\n"
            "**Example questions:**\n"
            "- What are the passcode requirements for mobile devices?\n"
            "- How do I escalate a critical support case?\n"
            "- What are the case severity levels and response times?"
        )


if __name__ == "__main__":
    main()