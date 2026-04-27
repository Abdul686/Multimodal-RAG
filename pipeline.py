# ############################################
# # Multimodal RAG Pipeline (Local Models)
# ############################################

# import fitz
# import os
# import json
# import numpy as np
# from PIL import Image
# import io
# from tqdm import tqdm

# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import FAISS
# from langchain_core.documents import Document

# import ollama

# ############################################
# # CONFIGURATION
# ############################################

# PDF_PATH = r"D:\Desktop\Multimodal RAG\data\01_ml-overview_notes.pdf"

# TEXT_DIR = "extracted/text_chunks"
# IMAGE_DIR = "extracted/image_captions"
# EMBED_DIR = "extracted/embeddings"
# VECTOR_DIR = "vectorstore"

# os.makedirs(TEXT_DIR, exist_ok=True)
# os.makedirs(IMAGE_DIR, exist_ok=True)
# os.makedirs(EMBED_DIR, exist_ok=True)
# os.makedirs(VECTOR_DIR, exist_ok=True)

# ############################################
# # STEP 1: DOCUMENT LOADER + EXTRACTION
# ############################################

# def extract_pdf(pdf_path):
#     print("Opening PDF...")
#     doc = fitz.open(pdf_path)

#     text_pages = []
#     images = []

#     for page_num, page in enumerate(doc):

#         text = page.get_text()

#         if text.strip():
#             text_pages.append({
#                 "page": page_num,
#                 "text": text
#             })

#         # Extract images
#         for img_index, img in enumerate(page.get_images(full=True)):
#             xref = img[0]
#             base_image = doc.extract_image(xref)
#             image_bytes = base_image["image"]

#             images.append({
#                 "page": page_num,
#                 "image_bytes": image_bytes,
#                 "image_id": f"page_{page_num}_img_{img_index}"
#             })

#     doc.close()
#     print(f"Extracted {len(text_pages)} text pages and {len(images)} images")
#     return text_pages, images


# ############################################
# # STEP 2: CHUNKING
# ############################################

# def chunk_text(text_pages):

#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=500,
#         chunk_overlap=50
#     )

#     chunks = []

#     for page in text_pages:
#         texts = splitter.split_text(page["text"])

#         for i, chunk in enumerate(texts):

#             record = {
#                 "page": page["page"],
#                 "chunk_id": f"page{page['page']}_chunk{i}",
#                 "text": chunk
#             }

#             chunks.append(record)

#             with open(f"{TEXT_DIR}/{record['chunk_id']}.txt", "w", encoding="utf-8") as f:
#                 f.write(chunk)

#     print(f"Created {len(chunks)} text chunks")
#     return chunks


# ############################################
# # STEP 3: IMAGE CAPTIONING (LLaVA)
# ############################################

# def caption_images(images):

#     captions = []

#     for img in tqdm(images, desc="Captioning Images"):

#         try:
#             response = ollama.chat(
#                 model="llava:latest",   # FIXED MODEL NAME
#                 messages=[
#                     {
#                         "role": "user",
#                         "content": "Describe this image for a technical document retrieval system. Mention labels, steps, diagrams, and flowcharts clearly.",
#                         "images": [img["image_bytes"]]
#                     }
#                 ]
#             )

#             caption = response["message"]["content"]

#             record = {
#                 "page": img["page"],
#                 "image_id": img["image_id"],
#                 "caption": caption
#             }

#             captions.append(record)

#             with open(f"{IMAGE_DIR}/{img['image_id']}.txt", "w", encoding="utf-8") as f:
#                 f.write(caption)

#         except Exception as e:
#             print(f"Error captioning image {img['image_id']}:", e)

#     print(f"Generated {len(captions)} captions")
#     return captions


# ############################################
# # STEP 4: EMBEDDING (nomic-embed-text)
# ############################################

# def embed_text(text):

#     response = ollama.embeddings(
#         model="nomic-embed-text",
#         prompt=text
#     )

#     return response["embedding"]


# def create_embeddings(text_chunks, captions):

#     documents = []
#     embeddings = []

#     print("Embedding text chunks...")
#     for chunk in tqdm(text_chunks):
#         emb = embed_text(chunk["text"])

#         documents.append(Document(
#             page_content=chunk["text"],
#             metadata={"page": chunk["page"], "type": "text"}
#         ))

#         embeddings.append(emb)

#     print("Embedding image captions...")
#     for cap in tqdm(captions):
#         emb = embed_text(cap["caption"])

#         documents.append(Document(
#             page_content=cap["caption"],
#             metadata={"page": cap["page"], "type": "image"}
#         ))

#         embeddings.append(emb)

#     np.save(f"{EMBED_DIR}/embeddings.npy", np.array(embeddings))
#     print("Embeddings saved")

#     return documents, embeddings


# ############################################
# # STEP 5: VECTOR DATABASE
# ############################################

# def build_vectorstore(documents, embeddings):

#     print("Building FAISS index...")

#     vectorstore = FAISS.from_embeddings(
#         text_embeddings=[
#             (doc.page_content, emb)
#             for doc, emb in zip(documents, embeddings)
#         ],
#         embedding=None,
#         metadatas=[doc.metadata for doc in documents]
#     )

#     vectorstore.save_local(VECTOR_DIR)
#     print("Vectorstore saved")
#     return vectorstore


# ############################################
# # STEP 6: RETRIEVAL + AUGMENTATION
# ############################################

# def query_rag(vectorstore, query):

#     print("\nQuery:", query)

#     query_embedding = embed_text(query)

#     results = vectorstore.similarity_search_by_vector(
#         embedding=query_embedding,
#         k=5
#     )

#     context = "\n\n".join([r.page_content for r in results])

#     response = ollama.chat(
#         model="llama3:latest",
#         messages=[
#             {
#                 "role": "user",
#                 "content": f"""
# Answer only from the context.

# Context:
# {context}

# Question:
# {query}
# """
#             }
#         ]
#     )

#     print("\nAnswer:\n", response["message"]["content"])


# ############################################
# # MAIN PIPELINE
# ############################################

# if __name__ == "__main__":

#     print("Step 1: Extracting PDF...")
#     text_pages, images = extract_pdf(PDF_PATH)

#     print("Step 2: Chunking text...")
#     text_chunks = chunk_text(text_pages)

#     print("Step 3: Captioning images...")
#     captions = caption_images(images)

#     print("Step 4: Creating embeddings...")
#     documents, embeddings = create_embeddings(text_chunks, captions)

#     print("Step 5: Building vector store...")
#     vectorstore = build_vectorstore(documents, embeddings)

#     print("Step 6: Running Query...")
#     query_rag(vectorstore, "Summarize the document")


'''

# The above code is not working with vector diagram
# The below code was facing retrieval problem

'''

# ############################################
# # Multimodal RAG Pipeline (Local Models)
# # Supports:
# # - Text extraction
# # - Embedded images
# # - Vector diagrams / flowcharts
# # - Image captioning
# # - JSON storage
# # - FAISS vector store
# ############################################

# import fitz
# import os
# import json
# import numpy as np
# from PIL import Image
# import io
# from tqdm import tqdm
# import ollama

# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import FAISS
# from langchain_core.documents import Document

# ############################################
# # CONFIGURATION
# ############################################

# PDF_PATH = r"D:\Desktop\Multimodal RAG\data\01_ml-overview_notes.pdf"

# ROOT_DIR = "extracted"
# TEXT_DIR = os.path.join(ROOT_DIR, "text_chunks")
# IMAGE_DIR = os.path.join(ROOT_DIR, "images")
# CAPTION_DIR = os.path.join(ROOT_DIR, "captions")
# EMBED_DIR = os.path.join(ROOT_DIR, "embeddings")
# VECTOR_DIR = "vectorstore"

# for d in [TEXT_DIR, IMAGE_DIR, CAPTION_DIR, EMBED_DIR, VECTOR_DIR]:
#     os.makedirs(d, exist_ok=True)

# ############################################
# # HELPER: SAVE IMAGE
# ############################################

# def save_image(image, filename):
#     path = os.path.join(IMAGE_DIR, filename)
#     image.save(path, "PNG")
#     return path

# ############################################
# # STEP 1: EXTRACTION (TEXT + ALL VISUALS)
# ############################################

# def extract_pdf(pdf_path):

#     print("Opening PDF...")
#     doc = fitz.open(pdf_path)

#     text_pages = []
#     images = []

#     for page_num, page in enumerate(doc):

#         page_number = page_num + 1
#         print(f"Scanning Page {page_number}...")

#         # TEXT
#         page_text = page.get_text()
#         if page_text.strip():
#             text_pages.append({
#                 "page": page_number,
#                 "text": page_text
#             })

#         # EMBEDDED IMAGES
#         image_list = page.get_images(full=True)

#         for img_index, img in enumerate(image_list):
#             try:
#                 xref = img[0]
#                 base_image = doc.extract_image(xref)
#                 image_bytes = base_image["image"]

#                 image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

#                 filename = f"page_{page_number}_img_{img_index}.png"
#                 img_path = save_image(image, filename)

#                 images.append({
#                     "page": page_number,
#                     "image_path": img_path,
#                     "type": "embedded"
#                 })

#                 print("   ✔ Embedded image extracted")

#             except Exception as e:
#                 print("   Skipped embedded image:", e)

#         # VECTOR DIAGRAM DETECTION
#         drawings = page.get_drawings()

#         if len(drawings) > 5:  # heuristic threshold
#             print("   ✔ Vector diagram detected → rendering page")

#             pix = page.get_pixmap(dpi=250)
#             image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

#             filename = f"page_{page_number}_diagram.png"
#             img_path = save_image(image, filename)

#             images.append({
#                 "page": page_number,
#                 "image_path": img_path,
#                 "type": "vector_diagram"
#             })

#     doc.close()

#     print(f"\nExtracted {len(text_pages)} text pages and {len(images)} visuals\n")
#     return text_pages, images

# ############################################
# # STEP 2: CHUNKING
# ############################################

# def chunk_text(text_pages):

#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=500,
#         chunk_overlap=50
#     )

#     chunks = []

#     for page in text_pages:
#         texts = splitter.split_text(page["text"])

#         for i, chunk in enumerate(texts):

#             record = {
#                 "page": page["page"],
#                 "chunk_id": f"page{page['page']}_chunk{i}",
#                 "text": chunk
#             }

#             chunks.append(record)

#             with open(f"{TEXT_DIR}/{record['chunk_id']}.txt", "w", encoding="utf-8") as f:
#                 f.write(chunk)

#     print(f"Created {len(chunks)} chunks")
#     return chunks

# ############################################
# # STEP 3: IMAGE CAPTIONING
# ############################################

# def caption_images(images):

#     captions = []

#     for img in tqdm(images, desc="Captioning Images"):

#         try:
#             response = ollama.chat(
#                 model="llava:latest",
#                 messages=[
#                     {
#                         "role": "user",
#                         "content": "Describe this technical diagram or image in detail.",
#                         "images": [open(img["image_path"], "rb").read()]
#                     }
#                 ]
#             )

#             caption = response["message"]["content"]

#             record = {
#                 "page": img["page"],
#                 "image_path": img["image_path"],
#                 "caption": caption,
#                 "type": img["type"]
#             }

#             captions.append(record)

#             # Save caption JSON
#             filename = os.path.basename(img["image_path"]).replace(".png", ".json")
#             with open(os.path.join(CAPTION_DIR, filename), "w", encoding="utf-8") as f:
#                 json.dump(record, f, indent=2)

#         except Exception as e:
#             print("Caption error:", e)

#     print(f"Generated {len(captions)} captions")
#     return captions

# ############################################
# # STEP 4: EMBEDDING
# ############################################

# def embed_text(text):

#     response = ollama.embeddings(
#         model="nomic-embed-text",
#         prompt=text
#     )
#     return response["embedding"]

# def create_embeddings(text_chunks, captions):

#     documents = []
#     embeddings = []
#     embed_records = []

#     print("Embedding text...")
#     for chunk in tqdm(text_chunks):
#         emb = embed_text(chunk["text"])

#         documents.append(Document(
#             page_content=chunk["text"],
#             metadata={"page": chunk["page"], "type": "text"}
#         ))

#         embeddings.append(emb)

#         embed_records.append({
#             "type": "text",
#             "page": chunk["page"],
#             "text": chunk["text"]
#         })

#     print("Embedding captions...")
#     for cap in tqdm(captions):
#         emb = embed_text(cap["caption"])

#         documents.append(Document(
#             page_content=cap["caption"],
#             metadata={"page": cap["page"], "type": "image"}
#         ))

#         embeddings.append(emb)

#         embed_records.append(cap)

#     # Save embeddings metadata
#     with open(os.path.join(EMBED_DIR, "embedding_records.json"), "w", encoding="utf-8") as f:
#         json.dump(embed_records, f, indent=2)

#     np.save(os.path.join(EMBED_DIR, "embeddings.npy"), np.array(embeddings))

#     print("Embeddings saved")
#     return documents, embeddings

# ############################################
# # STEP 5: VECTOR DATABASE
# ############################################

# def build_vectorstore(documents, embeddings):

#     print("Building FAISS index...")

#     vectorstore = FAISS.from_embeddings(
#         text_embeddings=[
#             (doc.page_content, emb)
#             for doc, emb in zip(documents, embeddings)
#         ],
#         embedding=None,
#         metadatas=[doc.metadata for doc in documents]
#     )

#     vectorstore.save_local(VECTOR_DIR)
#     print("Vectorstore saved")

#     return vectorstore

# ############################################
# # STEP 6: QUERY
# ############################################

# def query_rag(vectorstore, query):

#     query_embedding = embed_text(query)

#     results = vectorstore.similarity_search_by_vector(
#         embedding=query_embedding,
#         k=5
#     )

#     context = "\n\n".join([r.page_content for r in results])

#     response = ollama.chat(
#         model="llama3:latest",
#         messages=[
#             {
#                 "role": "user",
#                 "content": f"""
# Answer using only this context:

# {context}

# Question:
# {query}
# """
#             }
#         ]
#     )

#     print("\nAnswer:\n", response["message"]["content"])

# ############################################
# # MAIN
# ############################################

# if __name__ == "__main__":

#     print("STEP 1: Extraction")
#     text_pages, images = extract_pdf(PDF_PATH)

#     print("STEP 2: Chunking")
#     text_chunks = chunk_text(text_pages)

#     print("STEP 3: Captioning")
#     captions = caption_images(images)

#     print("STEP 4: Embedding")
#     documents, embeddings = create_embeddings(text_chunks, captions)

#     print("STEP 5: Vector DB")
#     vectorstore = build_vectorstore(documents, embeddings)

#     print("STEP 6: Query Test")
#     query_rag(vectorstore, "Summarize this document")



############################################
# Multimodal RAG Pipeline (Fixed Version)
############################################

import fitz
import os
import json
import numpy as np
from PIL import Image
import io
from tqdm import tqdm
import ollama

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

############################################
# CONFIGURATION
############################################

PDF_PATH = r"D:\Desktop\Multimodal RAG\data\01_ml-overview_notes.pdf"

ROOT_DIR = "extracted"
TEXT_DIR = os.path.join(ROOT_DIR, "text_chunks")
IMAGE_DIR = os.path.join(ROOT_DIR, "images")
CAPTION_DIR = os.path.join(ROOT_DIR, "captions")
EMBED_DIR = os.path.join(ROOT_DIR, "embeddings")
VECTOR_DIR = "vectorstore"

for d in [TEXT_DIR, IMAGE_DIR, CAPTION_DIR, EMBED_DIR, VECTOR_DIR]:
    os.makedirs(d, exist_ok=True)

############################################
# TEXT CLEANING (Important)
############################################

def clean_text(text):
    lines = text.split("\n")
    cleaned = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        # Remove common headers/footers
        if "Sebastian Raschka" in line:
            continue
        if "STAT" in line:
            continue
        if line.startswith("Page"):
            continue

        cleaned.append(line)

    return "\n".join(cleaned)

############################################
# HELPER: SAVE IMAGE
############################################

def save_image(image, filename):
    path = os.path.join(IMAGE_DIR, filename)
    image.save(path, "PNG")
    return path

############################################
# STEP 1: EXTRACTION
############################################

def extract_pdf(pdf_path):

    print("Opening PDF...")
    doc = fitz.open(pdf_path)

    text_pages = []
    images = []

    for page_num, page in enumerate(doc):

        page_number = page_num + 1
        print(f"Scanning Page {page_number}...")

        # TEXT
        page_text = page.get_text()
        page_text = clean_text(page_text)

        if page_text.strip():
            text_pages.append({
                "page": page_number,
                "text": page_text
            })

        # IMAGES
        image_list = page.get_images(full=True)

        for img_index, img in enumerate(image_list):
            try:
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]

                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

                filename = f"page_{page_number}_img_{img_index}.png"
                img_path = save_image(image, filename)

                images.append({
                    "page": page_number,
                    "image_path": img_path,
                    "type": "embedded"
                })

                print("   ✔ Embedded image extracted")

            except Exception as e:
                print("Skipped image:", e)

        # VECTOR DIAGRAM DETECTION
        drawings = page.get_drawings()

        if len(drawings) > 5:
            pix = page.get_pixmap(dpi=250)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            filename = f"page_{page_number}_diagram.png"
            img_path = save_image(image, filename)

            images.append({
                "page": page_number,
                "image_path": img_path,
                "type": "vector_diagram"
            })

    doc.close()

    print(f"\nExtracted {len(text_pages)} text pages and {len(images)} visuals\n")
    return text_pages, images

############################################
# STEP 2: CHUNKING (Improved)
############################################

def chunk_text(text_pages):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,  # INCREASED for better context
        chunk_overlap=200  # INCREASED overlap
    )

    chunks = []

    for page in text_pages:
        texts = splitter.split_text(page["text"])

        for i, chunk in enumerate(texts):

            record = {
                "page": page["page"],
                "chunk_id": f"page{page['page']}_chunk{i}",
                "text": chunk
            }

            chunks.append(record)

            # Save chunk to file
            with open(f"{TEXT_DIR}/{record['chunk_id']}.txt", "w", encoding="utf-8") as f:
                f.write(chunk)

    print(f"Created {len(chunks)} chunks")
    
    # SAVE chunks metadata as JSON
    with open(os.path.join(TEXT_DIR, "chunks_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)
    
    return chunks

############################################
# STEP 3: IMAGE CAPTIONING (FIXED)
############################################

def caption_images(images):

    captions = []

    for img in tqdm(images, desc="Captioning Images"):

        try:
            response = ollama.chat(
                model="llava:latest",
                messages=[
                    {
                        "role": "user",
                        "content": "Describe this technical diagram in detail. Focus on key concepts, labels, and visual elements.",
                        "images": [open(img["image_path"], "rb").read()]
                    }
                ]
            )

            caption = response["message"]["content"]

            record = {
                "page": img["page"],
                "image_path": img["image_path"],
                "caption": caption,
                "type": img["type"],
                "caption_id": f"page{img['page']}_{img['type']}"
            }

            captions.append(record)
            
            # ✅ FIX: SAVE EACH CAPTION TO FILE
            caption_filename = f"page{img['page']}_{img['type']}.txt"
            with open(os.path.join(CAPTION_DIR, caption_filename), "w", encoding="utf-8") as f:
                f.write(caption)

        except Exception as e:
            print(f"Caption error for {img['image_path']}: {e}")

    print(f"Generated {len(captions)} captions")
    
    # ✅ FIX: SAVE ALL CAPTIONS METADATA AS JSON
    with open(os.path.join(CAPTION_DIR, "captions_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(captions, f, indent=2)
    
    return captions

############################################
# STEP 4: EMBEDDING (IMPROVED)
############################################

def embed_text(text):
    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )
    return response["embedding"]

def create_embeddings(text_chunks, captions):

    documents = []
    embeddings = []
    embedding_metadata = []  # ✅ NEW: Track metadata for JSON export

    print("Embedding text...")
    for chunk in tqdm(text_chunks):
        emb = embed_text(chunk["text"])

        doc = Document(
            page_content=chunk["text"],
            metadata={
                "page": chunk["page"], 
                "type": "text",
                "chunk_id": chunk["chunk_id"]
            }
        )
        
        documents.append(doc)
        embeddings.append(emb)
        
        # ✅ FIX: Store embedding metadata for JSON
        embedding_metadata.append({
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "type": "text",
            "embedding": emb
        })

    print("Embedding captions...")
    for cap in tqdm(captions):
        emb = embed_text(cap["caption"])

        doc = Document(
            page_content=cap["caption"],
            metadata={
                "page": cap["page"], 
                "type": "image",
                "image_path": cap["image_path"],
                "caption_id": cap.get("caption_id", f"page{cap['page']}_image")
            }
        )
        
        documents.append(doc)
        embeddings.append(emb)
        
        # ✅ FIX: Store embedding metadata for JSON
        embedding_metadata.append({
            "caption_id": cap.get("caption_id", f"page{cap['page']}_image"),
            "page": cap["page"],
            "type": "image",
            "image_path": cap["image_path"],
            "embedding": emb
        })

    # Save embeddings as NumPy (for backup)
    np.save(os.path.join(EMBED_DIR, "embeddings.npy"), np.array(embeddings))
    
    # ✅ FIX: SAVE EMBEDDINGS AS JSON
    with open(os.path.join(EMBED_DIR, "embeddings.json"), "w") as f:
        json.dump(embedding_metadata, f, indent=2)
    
    print(f"✅ Saved {len(embeddings)} embeddings to JSON and NumPy formats")
    
    return documents, embeddings

############################################
# STEP 5: VECTOR DB
############################################

def build_vectorstore(documents, embeddings):

    vectorstore = FAISS.from_embeddings(
        text_embeddings=[
            (doc.page_content, emb)
            for doc, emb in zip(documents, embeddings)
        ],
        embedding=None,
        metadatas=[doc.metadata for doc in documents]
    )

    vectorstore.save_local(VECTOR_DIR)
    print(f"✅ Vector store saved with {len(documents)} documents")
    return vectorstore

############################################
# STEP 6: QUERY (FIXED RETRIEVAL)
############################################

def query_rag(vectorstore, query):

    # ✅ FIX: Use ACTUAL query, not hardcoded expansion
    query_embedding = embed_text(query)

    # ✅ FIX: Increase k and use MMR for diversity
    results = vectorstore.max_marginal_relevance_search_by_vector(
        embedding=query_embedding,
        k=8,  # Get more results
        fetch_k=40,  # Search wider pool
        lambda_mult=0.7  # Balance relevance vs diversity
    )

    print("\n" + "="*60)
    print("RETRIEVED CHUNKS:")
    print("="*60)
    
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] Page {r.metadata.get('page')} | Type: {r.metadata.get('type')}")
        print(f"Content: {r.page_content[:300]}...")
        print("-" * 60)

    # ✅ FIX: Better context assembly with metadata
    context_parts = []
    for r in results:
        page_num = r.metadata.get('page', 'Unknown')
        content_type = r.metadata.get('type', 'unknown')
        context_parts.append(f"[Page {page_num} - {content_type}]\n{r.page_content}")
    
    context = "\n\n---\n\n".join(context_parts)

    # ✅ FIX: Improved prompt engineering
    response = ollama.chat(
        model="llama3:latest",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful AI assistant. Answer questions based ONLY on the provided context. If the answer is not in the context, say so clearly."
            },
            {
                "role": "user",
                "content": f"""Context from the document:

{context}

Question: {query}

Instructions:
- Answer based ONLY on the context above
- If the context contains the answer, provide a comprehensive response
- If the answer is not in the context, say "I could not find this information in the provided context"
- Cite page numbers when relevant

Answer:"""
            }
        ]
    )

    print("\n" + "="*60)
    print("ANSWER:")
    print("="*60)
    print(response["message"]["content"])
    print("="*60 + "\n")

############################################
# MAIN
############################################

if __name__ == "__main__":

    text_pages, images = extract_pdf(PDF_PATH)
    text_chunks = chunk_text(text_pages)
    captions = caption_images(images)
    documents, embeddings = create_embeddings(text_chunks, captions)
    vectorstore = build_vectorstore(documents, embeddings)

    # Test with the problematic query
    query_rag(vectorstore, "What are the applications of machine learning?")