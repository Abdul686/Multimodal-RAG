############################################
# Hybrid Retrieval + Re-ranking + Generation
# Maximum Quality Pipeline
############################################

import time
import ollama
from collections import defaultdict

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_ollama import OllamaEmbeddings

############################################
# CONFIG
############################################

VECTOR_DIR = "vectorstore"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3:latest"
RERANK_MODEL = "llama3:latest"  # Use same model for re-ranking

############################################
# LOAD VECTORSTORE
############################################

print("⏳ Loading embedding model...")
embeddings = OllamaEmbeddings(model=EMBED_MODEL)

print("⏳ Loading FAISS vector store...")
vectorstore = FAISS.load_local(
    VECTOR_DIR,
    embeddings,
    allow_dangerous_deserialization=True
)

############################################
# BUILD BM25 FROM EXISTING DOCS
############################################

print("⏳ Building BM25 retriever...")

all_docs = list(vectorstore.docstore._dict.values())
print(f"   Found {len(all_docs)} documents")

bm25_retriever = BM25Retriever.from_documents(all_docs)
bm25_retriever.k = 5

print("✅ Retrievers ready\n")

############################################
# RETRIEVAL METHODS
############################################

def retrieve_bm25(query, k=5):
    """BM25 keyword-based retrieval"""
    bm25_retriever.k = k
    return bm25_retriever.invoke(query)


def retrieve_semantic(query, k=5):
    """FAISS semantic similarity retrieval"""
    return vectorstore.similarity_search(query, k=k)


def retrieve_hybrid(query, k=5, bm25_weight=0.3, semantic_weight=0.7):
    """
    TRUE HYBRID RETRIEVAL
    Combines BM25 (keyword) + FAISS (semantic) with weighted scoring
    """
    
    # Get candidates from both retrievers (more than needed)
    fetch_k = k * 3
    
    bm25_results = retrieve_bm25(query, k=fetch_k)
    semantic_results_with_scores = vectorstore.similarity_search_with_score(query, k=fetch_k)
    
    # Score tracking: {doc_content: (doc, combined_score)}
    doc_scores = {}
    
    # Process BM25 results (position-based scoring)
    for idx, doc in enumerate(bm25_results):
        content = doc.page_content
        bm25_score = (fetch_k - idx) / fetch_k
        
        if content not in doc_scores:
            doc_scores[content] = [doc, 0.0]
        
        doc_scores[content][1] += bm25_weight * bm25_score
    
    # Process semantic results (distance-based scoring)
    for doc, distance in semantic_results_with_scores:
        content = doc.page_content
        semantic_score = 1 / (1 + distance)
        
        if content not in doc_scores:
            doc_scores[content] = [doc, 0.0]
        
        doc_scores[content][1] += semantic_weight * semantic_score
    
    # Sort by combined score and return top k
    sorted_docs = sorted(doc_scores.values(), key=lambda x: x[1], reverse=True)
    
    return [doc for doc, score in sorted_docs[:k]]


############################################
# RE-RANKING
############################################

def rerank_with_llm(query, documents, top_k=5):
    """
    Re-rank documents using LLM to assess relevance
    
    This is the BEST re-ranking method for quality but slower.
    Uses the LLM to score each document's relevance to the query.
    
    Args:
        query: User query
        documents: List of documents to re-rank
        top_k: Number of documents to return
    
    Returns:
        Re-ranked documents (top_k most relevant)
    """
    
    print(f"   🔄 Re-ranking {len(documents)} documents with LLM...")
    start = time.time()
    
    scored_docs = []
    
    for doc in documents:
        # Ask LLM to score relevance
        prompt = f"""Rate how relevant this document excerpt is to answering the question.
Respond with ONLY a number from 0-10, where:
- 10 = Perfectly answers the question
- 5-9 = Partially relevant
- 0-4 = Not relevant

QUESTION: {query}

DOCUMENT EXCERPT:
{doc.page_content[:500]}

RELEVANCE SCORE (0-10):"""

        try:
            response = ollama.chat(
                model=RERANK_MODEL,
                messages=[{"role": "user", "content": prompt}]
            )
            
            # Extract score
            score_text = response["message"]["content"].strip()
            
            # Try to parse the score
            try:
                score = float(score_text.split()[0])  # Get first number
                score = max(0, min(10, score))  # Clamp to 0-10
            except:
                score = 5.0  # Default to medium if parsing fails
            
            scored_docs.append((doc, score))
            
        except Exception as e:
            print(f"   ⚠️  Re-ranking error: {e}")
            scored_docs.append((doc, 5.0))  # Default score
    
    # Sort by score
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    
    elapsed = time.time() - start
    print(f"   ⚡ Re-ranking completed in {elapsed:.2f}s")
    
    # Return top_k documents
    return [doc for doc, score in scored_docs[:top_k]]


def rerank_with_cross_attention(query, documents, top_k=5):
    """
    Lightweight re-ranking using query-document similarity
    
    This is FASTER than LLM re-ranking but still improves quality.
    Computes how well each document matches the query.
    
    Args:
        query: User query
        documents: List of documents to re-rank
        top_k: Number of documents to return
    
    Returns:
        Re-ranked documents
    """
    
    print(f"   🔄 Re-ranking {len(documents)} documents with cross-attention...")
    start = time.time()
    
    scored_docs = []
    
    # Embed query
    query_embedding = embeddings.embed_query(query)
    
    for doc in documents:
        # Embed document
        doc_embedding = embeddings.embed_query(doc.page_content[:500])
        
        # Compute similarity (dot product)
        import numpy as np
        similarity = np.dot(query_embedding, doc_embedding) / (
            np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
        )
        
        scored_docs.append((doc, similarity))
    
    # Sort by similarity
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    
    elapsed = time.time() - start
    print(f"   ⚡ Re-ranking completed in {elapsed:.2f}s")
    
    return [doc for doc, score in scored_docs[:top_k]]


def rerank_simple(query, documents, top_k=5):
    """
    Simple keyword-based re-ranking
    
    This is the FASTEST re-ranking method.
    Counts query term matches in each document.
    
    Args:
        query: User query
        documents: List of documents to re-rank
        top_k: Number of documents to return
    
    Returns:
        Re-ranked documents
    """
    
    print(f"   🔄 Re-ranking {len(documents)} documents with keyword matching...")
    start = time.time()
    
    query_terms = set(query.lower().split())
    scored_docs = []
    
    for doc in documents:
        doc_text = doc.page_content.lower()
        
        # Count term matches
        matches = sum(1 for term in query_terms if term in doc_text)
        
        # Bonus for exact phrase match
        if query.lower() in doc_text:
            matches += 10
        
        scored_docs.append((doc, matches))
    
    # Sort by match count
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    
    elapsed = time.time() - start
    print(f"   ⚡ Re-ranking completed in {elapsed:.2f}s")
    
    return [doc for doc, score in scored_docs[:top_k]]


############################################
# HYBRID + RERANK PIPELINE
############################################

def retrieve_hybrid_rerank(query, k=5, rerank_method="simple"):
    """
    Complete pipeline: Hybrid retrieval + Re-ranking
    
    Args:
        query: User query
        k: Number of final results
        rerank_method: "llm" | "cross" | "simple" | "none"
    
    Returns:
        Top k re-ranked documents
    """
    
    print(f"🔍 Stage 1: Hybrid retrieval (BM25 + Semantic)...")
    
    # Stage 1: Get more candidates with hybrid retrieval
    candidates_k = k * 2  # Get 2x more candidates for re-ranking
    candidates = retrieve_hybrid(query, k=candidates_k)
    
    print(f"   ✅ Retrieved {len(candidates)} candidates")
    
    # Stage 2: Re-rank
    if rerank_method == "llm":
        reranked = rerank_with_llm(query, candidates, top_k=k)
    elif rerank_method == "cross":
        reranked = rerank_with_cross_attention(query, candidates, top_k=k)
    elif rerank_method == "simple":
        reranked = rerank_simple(query, candidates, top_k=k)
    else:
        print(f"   ⚠️  No re-ranking (returning hybrid results)")
        reranked = candidates[:k]
    
    return reranked


############################################
# DISPLAY RESULTS
############################################

def display_results(results, method="HYBRID"):
    """Display retrieved chunks with metadata"""
    
    print("\n" + "="*70)
    print(f"RETRIEVED CHUNKS ({method})")
    print("="*70)

    for i, doc in enumerate(results, 1):
        page = doc.metadata.get("page", "?")
        dtype = doc.metadata.get("type", "?")

        preview = doc.page_content[:180].replace("\n", " ")
        print(f"\n[{i}] Page {page} | Type: {dtype.upper()}")
        print(f"    {preview}...")
    
    print("\n" + "="*70)


############################################
# GENERATE ANSWER
############################################

def generate_answer(query, docs):
    """Generate answer using LLM with retrieved context"""
    
    # Build context with source attribution
    context_parts = []
    for doc in docs:
        page = doc.metadata.get("page", "Unknown")
        dtype = doc.metadata.get("type", "unknown")
        context_parts.append(
            f"[Page {page} - {dtype}]\n{doc.page_content}"
        )
    
    context = "\n\n" + ("-" * 40) + "\n\n".join(context_parts)
    
    # Enhanced prompt
    prompt = f"""You are a helpful AI assistant answering questions about a document.

CONTEXT FROM DOCUMENT:
{context}

USER QUESTION:
{query}

INSTRUCTIONS:
1. Answer based ONLY on the context provided above
2. If the answer is clearly present, provide a comprehensive and detailed response
3. Include specific details, examples, and explanations from the context
4. Reference page numbers when citing information (e.g., "According to page 5...")
5. If the answer is NOT in the context, clearly state: "I could not find this information in the provided document"
6. Do not make up or infer information not present in the context

ANSWER:"""

    print("\n🤖 Generating answer...")
    start = time.time()

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    elapsed = time.time() - start

    print("\n" + "="*70)
    print("ANSWER")
    print("="*70)
    print(response["message"]["content"])
    print("="*70)

    print(f"\n⏱️  Generation time: {elapsed:.2f}s")
    
    return response["message"]["content"]


############################################
# COMPARE RERANKING METHODS
############################################

def compare_reranking(query, k=5):
    """Compare different re-ranking methods"""
    
    print("\n" + "="*70)
    print(f"COMPARING RE-RANKING METHODS")
    print(f"Query: {query}")
    print("="*70)
    
    methods = {
        "No Re-ranking (Hybrid only)": "none",
        "Simple (Keyword matching)": "simple",
        "Cross-attention (Embedding)": "cross",
        "LLM Re-ranking (Best quality)": "llm"
    }
    
    results_dict = {}
    
    for method_name, rerank_type in methods.items():
        print(f"\n{'─'*70}")
        print(f"METHOD: {method_name}")
        print(f"{'─'*70}")
        
        start = time.time()
        try:
            results = retrieve_hybrid_rerank(query, k=k, rerank_method=rerank_type)
            elapsed = time.time() - start
            
            results_dict[method_name] = {
                'results': results,
                'time': elapsed
            }
            
            print(f"\n⏱️  Total time: {elapsed:.2f}s")
            
            # Show top 3 results
            print("\nTop 3 results:")
            for i, doc in enumerate(results[:3], 1):
                page = doc.metadata.get('page', '?')
                preview = doc.page_content[:100].replace('\n', ' ')
                print(f"  [{i}] Page {page}: {preview}...")
        
        except Exception as e:
            print(f"❌ Error: {e}")
            results_dict[method_name] = {'results': [], 'time': 0}
    
    # Summary
    print(f"\n{'='*70}")
    print("TIME COMPARISON")
    print(f"{'='*70}")
    
    for method, data in results_dict.items():
        print(f"  {method:<35} {data['time']:>6.2f}s")
    
    print(f"\n{'='*70}\n")
    
    return results_dict


############################################
# MAIN QUERY LOOP
############################################

def main():
    """Main interactive query loop"""
    
    print("\n" + "="*70)
    print("🚀 HYBRID RAG WITH RE-RANKING")
    print("="*70)
    
    print("\n📋 USAGE:\n")
    print("  <question>                    → Hybrid + Simple re-rank [DEFAULT - FAST]")
    print("  llm: <question>               → Hybrid + LLM re-rank [BEST QUALITY]")
    print("  cross: <question>             → Hybrid + Cross-attention re-rank [BALANCED]")
    print("  simple: <question>            → Hybrid + Keyword re-rank [FAST]")
    print("  hybrid: <question>            → Hybrid only (no re-rank)")
    print("  bm25: <question>              → BM25 only")
    print("  semantic: <question>          → Semantic only")
    print("  compare-rerank: <question>    → Compare all re-ranking methods")
    print("  exit                          → Quit")
    
    print("\n💡 EXAMPLES:")
    print("  What is machine learning?                    (fast, good quality)")
    print("  llm: What are the applications of ML?        (best quality, slower)")
    print("  cross: Define supervised learning            (balanced)")
    print("  compare-rerank: What is machine learning?    (test all methods)")
    print()
    
    print("💡 RE-RANKING METHOD GUIDE:")
    print("  Simple   → Fastest, keyword matching (⚡⚡⚡⚡⚡, ⭐⭐⭐⭐)")
    print("  Cross    → Fast, embedding similarity (⚡⚡⚡⚡, ⭐⭐⭐⭐)")
    print("  LLM      → Best quality, slower (⚡⚡, ⭐⭐⭐⭐⭐)")
    print()
    
    while True:
        user_input = input("➤ Enter question: ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() == "exit":
            print("\n👋 Goodbye!\n")
            break
        
        # Parse input
        retrieval_start = time.time()
        
        if user_input.lower().startswith("compare-rerank:"):
            # Compare re-ranking methods
            query = user_input[15:].strip()
            results_dict = compare_reranking(query, k=5)
            
            # Use LLM re-ranked results for answer
            if "LLM Re-ranking (Best quality)" in results_dict:
                results = results_dict["LLM Re-ranking (Best quality)"]['results']
                retrieval_time = results_dict["LLM Re-ranking (Best quality)"]['time']
            else:
                continue
        
        elif user_input.lower().startswith("llm:"):
            query = user_input[4:].strip()
            results = retrieve_hybrid_rerank(query, k=5, rerank_method="llm")
            retrieval_time = time.time() - retrieval_start
            display_results(results, method="HYBRID + LLM RERANK")
        
        elif user_input.lower().startswith("cross:"):
            query = user_input[6:].strip()
            results = retrieve_hybrid_rerank(query, k=5, rerank_method="cross")
            retrieval_time = time.time() - retrieval_start
            display_results(results, method="HYBRID + CROSS-ATTENTION RERANK")
        
        elif user_input.lower().startswith("simple:"):
            query = user_input[7:].strip()
            results = retrieve_hybrid_rerank(query, k=5, rerank_method="simple")
            retrieval_time = time.time() - retrieval_start
            display_results(results, method="HYBRID + SIMPLE RERANK")
        
        elif user_input.lower().startswith("hybrid:"):
            query = user_input[7:].strip()
            results = retrieve_hybrid(query, k=5)
            retrieval_time = time.time() - retrieval_start
            display_results(results, method="HYBRID (NO RERANK)")
        
        elif user_input.lower().startswith("bm25:"):
            query = user_input[5:].strip()
            results = retrieve_bm25(query, k=5)
            retrieval_time = time.time() - retrieval_start
            display_results(results, method="BM25 KEYWORD")
        
        elif user_input.lower().startswith("semantic:"):
            query = user_input[9:].strip()
            results = retrieve_semantic(query, k=5)
            retrieval_time = time.time() - retrieval_start
            display_results(results, method="SEMANTIC")
        
        else:
            # Default: Hybrid + Simple re-ranking (best speed/quality balance)
            query = user_input
            results = retrieve_hybrid_rerank(query, k=5, rerank_method="simple")
            retrieval_time = time.time() - retrieval_start
            display_results(results, method="HYBRID + SIMPLE RERANK")
        
        # Generate answer
        if results:
            generate_answer(query, results)
            
            print(f"\n⏱️  TOTAL TIME:")
            print(f"   Retrieval + Re-ranking: {retrieval_time:.2f}s")
            print(f"   (Answer generation time shown above)")
            print()
        else:
            print("\n⚠️  No results found\n")


############################################
# RUN
############################################

if __name__ == "__main__":
    main()