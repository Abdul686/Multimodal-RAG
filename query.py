# ############################################
# # Query Script (No Reprocessing)
# ############################################

# import ollama
# from langchain_community.vectorstores import FAISS
# import os

# VECTOR_DIR = "vectorstore"

# ############################################
# # EMBEDDING FUNCTION (same as pipeline)
# ############################################
# def embed_text(text):
#     response = ollama.embeddings(
#         model="nomic-embed-text",
#         prompt=text
#     )
#     return response["embedding"]


# ############################################
# # LOAD VECTOR STORE
# ############################################
# def load_vectorstore():
#     if not os.path.exists(VECTOR_DIR):
#         raise Exception("Vectorstore not found. Run pipeline.py first.")

#     vectorstore = FAISS.load_local(
#         VECTOR_DIR,
#         embeddings=None,
#         allow_dangerous_deserialization=True
#     )

#     return vectorstore


# ############################################
# # QUERY FUNCTION
# ############################################
# def ask_question(vectorstore, query):

#     # Embed query
#     query_embedding = embed_text(query)

#     # Debug dimensions
#     print("\nQuery embedding size:", len(query_embedding))
#     print("Index dimension:", vectorstore.index.d)

#     # Retrieve context
#     results = vectorstore.similarity_search_by_vector(
#         embedding=query_embedding,
#         k=5
#     )

#     # Show retrieved chunks (debugging)
#     print("\nRetrieved Chunks:\n")
#     for i, r in enumerate(results, 1):
#         print(f"--- Chunk {i} ---")
#         print(r.page_content[:300])
#         print()

#     context = "\n\n".join([r.page_content for r in results])

#     # Ask LLM
#     response = ollama.chat(
#         model="llama3",
#         messages=[
#             {
#                 "role": "user",
#                 "content": f"""
# Answer ONLY using the provided context.

# Context:
# {context}

# Question:
# {query}
# """
#             }
#         ]
#     )

#     print("\n============================")
#     print("Answer:\n")
#     print(response["message"]["content"])
#     print("============================\n")


# ############################################
# # INTERACTIVE LOOP
# ############################################
# if __name__ == "__main__":

#     print("Loading vectorstore...")
#     vectorstore = load_vectorstore()
#     print("Ready.\n")

#     while True:
#         query = input("Ask a question (or type 'exit'): ").strip()

#         if query.lower() == "exit":
#             print("Exiting...")
#             break

#         if query == "":
#             print("Please enter a question.\n")
#             continue

#         ask_question(vectorstore, query)








# import numpy as np
# from langchain_community.vectorstores import FAISS
# from langchain_ollama import OllamaEmbeddings, OllamaLLM

# # Load embedding model
# embeddings = OllamaEmbeddings(model="nomic-embed-text")

# # Load FAISS index
# vectorstore = FAISS.load_local("vectorstore", embeddings, allow_dangerous_deserialization=True)


# # Initialize LLM
# llm = OllamaLLM(model="llama3")

# # Query input
# query = input("Enter your question: ")

# # ----------------------------------------
# # RETRIEVAL STEP
# # ----------------------------------------
# results = vectorstore.similarity_search(query, k=20)

# # ----------------------------------------
# # DEBUG: Inspect retrieved chunks
# # ----------------------------------------
# print("\n========= DEBUG: Retrieved Chunks =========")

# for i, r in enumerate(results):
#     print(f"\n--- Result {i+1} ---")
#     print("Metadata:", r.metadata)
#     print("Content Preview:", r.page_content[:300])

# print("\n===========================================\n")

# # ----------------------------------------
# # CONTEXT BUILDING
# # ----------------------------------------
# context = "\n\n".join([r.page_content for r in results])

# # Prompt
# prompt = f"""
# You are a helpful assistant.

# Answer ONLY using the provided context.
# If the answer is not present, say:
# "I could not find this in the document."

# Context:
# {context}

# Question:
# {query}

# Answer:
# """

# # ----------------------------------------
# # LLM CALL
# # ----------------------------------------
# response = llm.invoke(prompt)

# print("\nAnswer:\n")
# print(response)


############################################
# Query Script for Multimodal RAG (IMPROVED)
# Compatible with improved pipeline
############################################

import ollama
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

############################################
# CONFIGURATION
############################################

VECTOR_DIR = "vectorstore"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3:latest"

############################################
# LOAD EMBEDDINGS MODEL
############################################

print("Loading embedding model...")
embeddings = OllamaEmbeddings(model=EMBED_MODEL)

############################################
# LOAD VECTOR STORE
############################################

print("Loading FAISS vector store...")
vectorstore = FAISS.load_local(
    VECTOR_DIR,
    embeddings,
    allow_dangerous_deserialization=True
)

print(f"✅ Vector store loaded successfully")
print(f"Total documents in store: {vectorstore.index.ntotal}\n")

############################################
# ENHANCED RETRIEVAL FUNCTION
############################################

def retrieve_and_answer(query, k=8, use_mmr=True):
    """
    Enhanced retrieval with better context assembly
    
    Args:
        query: User question
        k: Number of chunks to retrieve
        use_mmr: Use Maximum Marginal Relevance for diversity
    """
    
    print(f"\n{'='*70}")
    print(f"QUERY: {query}")
    print(f"{'='*70}\n")
    
    # Retrieve documents
    print(f"Retrieving top {k} relevant chunks...")
    
    if use_mmr:
        # MMR for diverse results
        results = vectorstore.max_marginal_relevance_search(
            query, 
            k=k, 
            fetch_k=k*5,  # Search 5x wider pool
            lambda_mult=0.7  # Balance relevance (1.0) vs diversity (0.0)
        )
    else:
        # Standard similarity search
        results = vectorstore.similarity_search(query, k=k)
    
    # Display retrieved chunks
    print(f"\n{'='*70}")
    print("RETRIEVED CHUNKS:")
    print(f"{'='*70}\n")
    
    for i, doc in enumerate(results, 1):
        page = doc.metadata.get('page', 'Unknown')
        doc_type = doc.metadata.get('type', 'unknown')
        
        print(f"[{i}] Page {page} | Type: {doc_type.upper()}")
        
        # Show preview
        content_preview = doc.page_content[:250].replace('\n', ' ')
        print(f"Preview: {content_preview}...")
        print(f"{'-'*70}\n")
    
    # Assemble context with metadata
    context_parts = []
    for doc in results:
        page = doc.metadata.get('page', 'Unknown')
        doc_type = doc.metadata.get('type', 'unknown')
        
        # Add source information to each chunk
        context_parts.append(
            f"[Source: Page {page}, Type: {doc_type}]\n{doc.page_content}"
        )
    
    context = "\n\n" + ("-" * 50) + "\n\n".join(context_parts)
    
    # Build enhanced prompt
    prompt = f"""You are a helpful AI assistant answering questions about a document.

CONTEXT FROM DOCUMENT:
{context}

USER QUESTION:
{query}

INSTRUCTIONS:
1. Answer based ONLY on the context provided above
2. If the answer is clearly present, provide a comprehensive and detailed response
3. Include relevant details, examples, and explanations from the context
4. Reference page numbers when citing specific information
5. If the answer is NOT in the context, clearly state: "I could not find this information in the provided document."
6. Do not make up or infer information not present in the context

ANSWER:"""

    # Generate answer
    print(f"{'='*70}")
    print("GENERATING ANSWER...")
    print(f"{'='*70}\n")
    
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )
    
    answer = response["message"]["content"]
    
    # Display answer
    print(f"{'='*70}")
    print("ANSWER:")
    print(f"{'='*70}\n")
    print(answer)
    print(f"\n{'='*70}\n")
    
    return answer, results

############################################
# QUERY EXPANSION (OPTIONAL)
############################################

def expand_query(original_query):
    """
    Optionally expand query with synonyms/related terms
    Use this for queries that might benefit from broader search
    """
    
    expansion_prompt = f"""Given this question: "{original_query}"

Generate 2-3 alternative phrasings or related terms that might help find relevant information.
Keep it concise - just the alternative queries, one per line.

Alternative queries:"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": expansion_prompt}]
    )
    
    expansions = response["message"]["content"].strip().split('\n')
    
    # Combine original + expansions
    combined_query = f"{original_query}\n" + "\n".join(expansions[:3])
    
    return combined_query

############################################
# MAIN QUERY LOOP
############################################

if __name__ == "__main__":
    
    print("\n" + "="*70)
    print("MULTIMODAL RAG - QUERY INTERFACE")
    print("="*70)
    print("\nOptions:")
    print("  - Type your question to search")
    print("  - Type 'expand: <question>' to use query expansion")
    print("  - Type 'exit' to quit\n")
    
    while True:
        
        user_input = input("Enter your question (or 'exit'): ").strip()
        
        if user_input.lower() == 'exit':
            print("\n👋 Goodbye!")
            break
        
        if not user_input:
            continue
        
        # Check for query expansion
        if user_input.lower().startswith('expand:'):
            original_query = user_input[7:].strip()
            print(f"\n🔍 Expanding query: {original_query}")
            expanded = expand_query(original_query)
            print(f"Expanded to:\n{expanded}\n")
            retrieve_and_answer(expanded, k=10, use_mmr=True)
        else:
            # Standard retrieval
            retrieve_and_answer(user_input, k=8, use_mmr=True)