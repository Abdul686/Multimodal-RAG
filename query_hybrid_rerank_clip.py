"""
========================================================
QUERY PIPELINE FOR MULTIMODAL RAG
========================================================

Techniques used:
1. Hybrid Retrieval
   - Dense Retrieval (FAISS)
   - Sparse Retrieval (BM25)

2. Reranking
   - Cross-Encoder reranking (BAAI/bge-reranker-base)

3. Answer Generation
   - LLM via Ollama (llama3)

========================================================
"""

import pickle
import numpy as np
import requests
from rank_bm25 import BM25Okapi
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from sentence_transformers import CrossEncoder

# ================= CONFIG =================

DB_PATH = "vector_db.pkl"
TOP_K_DENSE = 10
TOP_K_SPARSE = 10
TOP_K_RERANK = 5

print("🔧 Loading models...")

# Dense embedding model
embedder = OllamaEmbeddings(model="nomic-embed-text")

# Cross-Encoder reranker
reranker = CrossEncoder("BAAI/bge-reranker-base")

# LLM
llm = OllamaLLM(model="llama3")

print("✅ Models loaded\n")


# ================= LOAD VECTOR DB =================

print("📂 Loading vector database...")

with open(DB_PATH, "rb") as f:
    db = pickle.load(f)

# Detect structure
if "index" in db:
    faiss_index = db["index"]
    records = db["records"]
    text_records = [r for r in records if r["type"] == "text"]

elif "text_index" in db:
    faiss_index = db["text_index"]
    text_records = db["text_records"]

else:
    raise ValueError("Invalid DB format")

print(f"   Loaded {len(text_records)} text records\n")


# ================= BUILD BM25 =================
print("📊 Building BM25 index...")

tokenized_corpus = [r["content"].split() for r in text_records]
bm25 = BM25Okapi(tokenized_corpus)

print("✅ BM25 ready\n")


# ================= RETRIEVAL FUNCTIONS =================

def dense_retrieval(query, top_k=TOP_K_DENSE):
    """
    Dense retrieval using FAISS
    """
    query_vec = embedder.embed_query(query)
    query_vec = np.array(query_vec, dtype="float32").reshape(1, -1)

    scores, indices = faiss_index.search(query_vec, top_k)

    results = []
    for idx in indices[0]:
        if idx < len(text_records):
            results.append(text_records[idx])

    return results


def sparse_retrieval(query, top_k=TOP_K_SPARSE):
    """
    Sparse retrieval using BM25
    """
    tokenized_query = query.split()
    scores = bm25.get_scores(tokenized_query)

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = [text_records[i] for i in top_indices]
    return results


def hybrid_retrieval(query):
    """
    Hybrid retrieval:
    Combines Dense + Sparse results
    """
    dense_results = dense_retrieval(query)
    sparse_results = sparse_retrieval(query)

    # Merge results (remove duplicates)
    seen = set()
    combined = []

    for r in dense_results + sparse_results:
        key = r["content"]
        if key not in seen:
            combined.append(r)
            seen.add(key)

    return combined


# ================= RERANKING =================

def rerank(query, documents, top_k=TOP_K_RERANK):
    """
    Cross-Encoder reranking
    """
    pairs = [(query, doc["content"]) for doc in documents]
    scores = reranker.predict(pairs)

    scored_docs = list(zip(documents, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    return [doc for doc, score in scored_docs[:top_k]]


# ================= ANSWER GENERATION =================

def generate_answer(query, documents):
    """
    LLM Answer generation
    """
    context = "\n\n".join([doc["content"] for doc in documents])

    prompt = f"""
Answer ONLY from the context.
If not found, say: Not found in document.

Context:
{context}

Question:
{query}
"""

    response = llm.invoke(prompt)
    return response


# ================= MAIN QUERY LOOP =================

def query_loop():
    while True:
        query = input("\nEnter your question (or type 'exit'): ")

        if query.lower() == "exit":
            break

        print("\n🔎 Hybrid retrieval running...")

        retrieved_docs = hybrid_retrieval(query)

        print(f"Retrieved {len(retrieved_docs)} candidates")

        print("\n🎯 Reranking...")
        final_docs = rerank(query, retrieved_docs)

        print("\nTop contexts after reranking:\n")

        for i, doc in enumerate(final_docs):
            print(f"--- Result {i+1} ---")
            print(doc["content"][:300], "\n")

        print("\n💬 Generating answer...\n")
        answer = generate_answer(query, final_docs)

        print("Answer:\n")
        print(answer)


# ================= RUN =================

if __name__ == "__main__":
    query_loop()
