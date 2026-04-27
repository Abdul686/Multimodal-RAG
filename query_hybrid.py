# ############################################
# # Hybrid Retrieval + Generation
# # Works with pipeline.py output
# ############################################

# import time
# import ollama

# from langchain_community.vectorstores import FAISS
# from langchain_community.retrievers import BM25Retriever
# from langchain_ollama import OllamaEmbeddings

# ############################################
# # CONFIG
# ############################################

# VECTOR_DIR = "vectorstore"
# EMBED_MODEL = "nomic-embed-text"
# LLM_MODEL = "llama3:latest"

# ############################################
# # LOAD VECTORSTORE
# ############################################

# print("⏳ Loading embedding model...")
# embeddings = OllamaEmbeddings(model=EMBED_MODEL)

# print("⏳ Loading FAISS vector store...")
# vectorstore = FAISS.load_local(
#     VECTOR_DIR,
#     embeddings,
#     allow_dangerous_deserialization=True
# )

# ############################################
# # BUILD BM25 FROM EXISTING DOCS
# ############################################

# print("⏳ Building BM25 retriever...")

# all_docs = list(vectorstore.docstore._dict.values())
# print(f"Found {len(all_docs)} documents")

# bm25_retriever = BM25Retriever.from_documents(all_docs)
# bm25_retriever.k = 8

# faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 8})

# print("✅ Retrievers ready\n")

# ############################################
# # RETRIEVAL METHODS
# ############################################

# def retrieve_bm25(query, k=8):
#     bm25_retriever.k = k
#     return bm25_retriever.get_relevant_documents(query)


# def retrieve_semantic(query, k=8):
#     return vectorstore.similarity_search(query, k=k)


# def retrieve_hybrid(query, k=8):
#     """
#     Hybrid Retrieval
#     Merge BM25 + FAISS
#     Deduplicate
#     """
#     bm25_results = retrieve_bm25(query, k)
#     semantic_results = retrieve_semantic(query, k)

#     merged = {}

#     for doc in bm25_results + semantic_results:
#         merged[doc.page_content] = doc

#     results = list(merged.values())[:k]
#     return results


# ############################################
# # DISPLAY RESULTS
# ############################################

# def display_results(results):
#     print("\n" + "="*60)
#     print("RETRIEVED CHUNKS")
#     print("="*60)

#     for i, doc in enumerate(results, 1):
#         page = doc.metadata.get("page", "?")
#         dtype = doc.metadata.get("type", "?")

#         preview = doc.page_content[:200].replace("\n", " ")
#         print(f"\n[{i}] Page {page} | Type: {dtype}")
#         print(preview + "...")
#         print("-"*50)


# ############################################
# # GENERATE ANSWER
# ############################################

# def generate_answer(query, docs):

#     context_parts = []

#     for doc in docs:
#         page = doc.metadata.get("page", "Unknown")
#         dtype = doc.metadata.get("type", "unknown")

#         context_parts.append(
#             f"[Page {page} - {dtype}]\n{doc.page_content}"
#         )

#     context = "\n\n---\n\n".join(context_parts)

#     prompt = f"""
# You are a helpful assistant.

# Answer ONLY using the provided context.
# If the answer is not present, say:
# "I could not find this information in the provided context."

# CONTEXT:
# {context}

# QUESTION:
# {query}

# ANSWER:
# """

#     start = time.time()

#     response = ollama.chat(
#         model=LLM_MODEL,
#         messages=[{"role": "user", "content": prompt}]
#     )

#     elapsed = time.time() - start

#     print("\n" + "="*60)
#     print("ANSWER")
#     print("="*60)
#     print(response["message"]["content"])
#     print("="*60)

#     print(f"\n⏱ Generation time: {elapsed:.2f}s")


# ############################################
# # MAIN LOOP
# ############################################

# if __name__ == "__main__":

#     print("\nOptions:")
#     print("  1. Type your question")
#     print("  2. Type 'bm25: question'")
#     print("  3. Type 'semantic: question'")
#     print("  4. Type 'exit' to quit\n")

#     while True:
#         query = input("Enter your question: ")

#         if query.lower() == "exit":
#             break

#         start = time.time()

#         if query.startswith("bm25:"):
#             query = query.replace("bm25:", "").strip()
#             results = retrieve_bm25(query)

#         elif query.startswith("semantic:"):
#             query = query.replace("semantic:", "").strip()
#             results = retrieve_semantic(query)

#         else:
#             results = retrieve_hybrid(query)

#         retrieval_time = time.time() - start

#         display_results(results)
#         generate_answer(query, results)

#         print(f"\n⏱ Retrieval time: {retrieval_time:.2f}s\n")


############################################
# FIXED Hybrid Retrieval + Generation
# Optimized for speed and efficiency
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
bm25_retriever.k = 5  # Reduced for speed

print("✅ Retrievers ready\n")

############################################
# RETRIEVAL METHODS
############################################

def retrieve_bm25(query, k=5):
    """BM25 keyword-based retrieval (FIXED)"""
    bm25_retriever.k = k
    # FIX: Use invoke() instead of get_relevant_documents()
    return bm25_retriever.invoke(query)


def retrieve_semantic(query, k=5):
    """FAISS semantic similarity retrieval"""
    return vectorstore.similarity_search(query, k=k)


def retrieve_hybrid(query, k=5, bm25_weight=0.3, semantic_weight=0.7):
    """
    TRUE HYBRID RETRIEVAL
    
    Combines BM25 (keyword) + FAISS (semantic) with weighted scoring
    
    Args:
        query: Search query
        k: Number of final results
        bm25_weight: Weight for keyword matching (0-1)
        semantic_weight: Weight for semantic similarity (0-1)
    
    Returns:
        Top k documents based on combined scores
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
        # Higher rank = higher score (position 0 gets highest score)
        bm25_score = (fetch_k - idx) / fetch_k
        
        if content not in doc_scores:
            doc_scores[content] = [doc, 0.0]
        
        doc_scores[content][1] += bm25_weight * bm25_score
    
    # Process semantic results (distance-based scoring)
    for doc, distance in semantic_results_with_scores:
        content = doc.page_content
        # Convert L2 distance to similarity (lower distance = higher similarity)
        semantic_score = 1 / (1 + distance)
        
        if content not in doc_scores:
            doc_scores[content] = [doc, 0.0]
        
        doc_scores[content][1] += semantic_weight * semantic_score
    
    # Sort by combined score and return top k
    sorted_docs = sorted(doc_scores.values(), key=lambda x: x[1], reverse=True)
    
    return [doc for doc, score in sorted_docs[:k]]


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
# COMPARE RETRIEVAL METHODS
############################################

def compare_methods(query, k=5):
    """Compare all three retrieval methods side by side"""
    
    print("\n" + "="*70)
    print(f"COMPARING RETRIEVAL METHODS")
    print(f"Query: {query}")
    print("="*70)
    
    methods = {
        "BM25 (Keyword)": lambda q: retrieve_bm25(q, k),
        "Semantic (FAISS)": lambda q: retrieve_semantic(q, k),
        "Hybrid (Combined)": lambda q: retrieve_hybrid(q, k)
    }
    
    results_dict = {}
    
    for method_name, method_func in methods.items():
        print(f"\n{'─'*70}")
        print(f"METHOD: {method_name}")
        print(f"{'─'*70}")
        
        start = time.time()
        try:
            results = method_func(query)
            elapsed = time.time() - start
            
            results_dict[method_name] = {
                'results': results,
                'time': elapsed
            }
            
            print(f"⚡ Retrieval: {elapsed:.2f}s")
            
            # Show top 3 results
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
        print(f"  {method:<25} {data['time']:>6.2f}s")
    
    print(f"{'='*70}\n")
    
    return results_dict


############################################
# MAIN QUERY LOOP
############################################

def main():
    """Main interactive query loop"""
    
    print("\n" + "="*70)
    print("🚀 HYBRID RAG SYSTEM")
    print("="*70)
    
    print("\n📋 USAGE:\n")
    print("  <question>               → Hybrid retrieval (BM25 + Semantic) [DEFAULT]")
    print("  bm25: <question>         → BM25 keyword search only")
    print("  semantic: <question>     → Semantic similarity search only")
    print("  compare: <question>      → Compare all three methods")
    print("  exit                     → Quit")
    
    print("\n💡 EXAMPLES:")
    print("  What is machine learning?")
    print("  bm25: applications of machine learning")
    print("  semantic: define supervised learning")
    print("  compare: What are ML applications?")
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
        
        if user_input.lower().startswith("compare:"):
            # Compare mode
            query = user_input[8:].strip()
            results_dict = compare_methods(query, k=5)
            
            # Use hybrid results for answer generation
            if "Hybrid (Combined)" in results_dict:
                results = results_dict["Hybrid (Combined)"]['results']
                retrieval_time = results_dict["Hybrid (Combined)"]['time']
            else:
                continue
        
        elif user_input.lower().startswith("bm25:"):
            # BM25 only
            query = user_input[5:].strip()
            results = retrieve_bm25(query, k=5)
            retrieval_time = time.time() - retrieval_start
            display_results(results, method="BM25 KEYWORD")
        
        elif user_input.lower().startswith("semantic:"):
            # Semantic only
            query = user_input[9:].strip()
            results = retrieve_semantic(query, k=5)
            retrieval_time = time.time() - retrieval_start
            display_results(results, method="SEMANTIC")
        
        else:
            # Default: Hybrid
            query = user_input
            results = retrieve_hybrid(query, k=5)
            retrieval_time = time.time() - retrieval_start
            display_results(results, method="HYBRID (BM25 + SEMANTIC)")
        
        # Generate answer
        if results:
            generate_answer(query, results)
            
            print(f"\n⏱️  TOTAL TIME:")
            print(f"   Retrieval: {retrieval_time:.2f}s")
            print(f"   (Answer generation time shown above)")
            print()
        else:
            print("\n⚠️  No results found\n")


############################################
# RUN
############################################

if __name__ == "__main__":
    main()