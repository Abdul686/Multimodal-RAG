# ================== app.py - ABSOLUTELY FINAL WORKING VERSION ==================
# Multimodal RAG Ingestion Pipeline
# ===============================================================================

import os
import fitz  # PyMuPDF
import pickle
import faiss
import torch
import io
import base64
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import requests


# ================= CONFIG =================
PDF_PATH = r"D:\Desktop\Multimodal RAG\data\01_ml-overview_notes.pdf"
DB_PATH = "vector_db.pkl"


# ================= MODELS =================
print("🔧 Loading models...")

# Nomic → Text Embeddings
text_embedder = OllamaEmbeddings(model="nomic-embed-text")

# CLIP → Image Embeddings
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

print("✅ Models loaded\n")


# ============ HELPER FUNCTIONS ============
def pil_to_base64(image):
    """Convert PIL Image to base64 string for Ollama"""
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str


# ============ PDF LOADER ==================
def extract_text_and_images(pdf_path):
    """Extract text and images from PDF"""
    doc = fitz.open(pdf_path)
    full_text = ""
    images = []

    for page_num, page in enumerate(doc):
        # Extract text
        page_text = page.get_text()
        full_text += page_text + "\n\n"

        # Render page as image
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        
        images.append({
            "image": img,
            "page_num": page_num + 1,
            "has_text": bool(page_text.strip())
        })

    doc.close()
    return full_text, images


# ============ TEXT CHUNKING ===============
def chunk_text(text):
    """Splits text into overlapping chunks"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    return splitter.split_text(text)


# ============ LLAVA IMAGE CAPTION =========
def generate_caption_llava(image, page_num=None):
    """Generate caption for image using LLaVA via Ollama"""
    try:
        img_base64 = pil_to_base64(image)
        
        prompt = (
            "Describe this document page in detail. "
            "Include any diagrams, flowcharts, tables, equations, or visual elements. "
            "Be specific and comprehensive."
        )
        
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                'model': 'llava:latest',
                'prompt': prompt,
                'images': [img_base64],
                'stream': False
            },
            timeout=120
        )
        
        if response.status_code == 200:
            return response.json().get('response', f"Page {page_num} visual content")
        else:
            return f"Page {page_num} visual content"
            
    except Exception:
        # Silent fallback - don't spam console
        return f"Page {page_num} visual content"


# ============ CLIP IMAGE EMBEDDING ========
def clip_image_embed(image):
    """
    Converts PIL image → CLIP embedding vector
    
    BULLETPROOF VERSION: Works with any CLIP output format
    """
    try:
        # Process image
        inputs = clip_processor(images=image, return_tensors="pt")
        
        with torch.no_grad():
            # Get image features - this might return different types
            outputs = clip_model.get_image_features(**inputs)
        
        # Convert to numpy FIRST (most reliable approach)
        # Handle different output types
        if isinstance(outputs, torch.Tensor):
            embedding = outputs.cpu().numpy().astype("float32").squeeze()
        else:
            # If it's a special object, try to extract the tensor
            try:
                embedding = outputs.cpu().numpy().astype("float32").squeeze()
            except:
                # Last resort - access internal tensor
                if hasattr(outputs, 'data'):
                    embedding = outputs.data.cpu().numpy().astype("float32").squeeze()
                elif hasattr(outputs, 'last_hidden_state'):
                    embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy().astype("float32").squeeze()
                else:
                    # Try direct conversion
                    embedding = np.array(outputs).astype("float32").squeeze()
        
        # Normalize in numpy (most reliable)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
        
    except Exception as e:
        print(f"\n      ⚠️ CLIP error: {str(e)[:80]}")
        # Return zero vector as fallback
        return np.zeros(512, dtype="float32")


# ============ INGESTION PIPELINE ==========
def ingest(pdf_path):
    print("="*60)
    print("🚀 MULTIMODAL RAG INGESTION PIPELINE")
    print("="*60 + "\n")
    
    # Step 1: Extract
    print("📄 Step 1: Loading PDF...")
    full_text, images = extract_text_and_images(pdf_path)
    print(f"   ✅ Extracted {len(images)} pages")
    print(f"   ✅ Total text: {len(full_text):,} characters\n")

    # Step 2: Chunk
    print("✂️  Step 2: Chunking text...")
    text_chunks = chunk_text(full_text)
    print(f"   ✅ Created {len(text_chunks)} text chunks\n")

    records = []
    vectors = []

    # Step 3: Text Embeddings
    if text_chunks:
        print("🔢 Step 3: Embedding text chunks (Nomic)...")
        text_vectors = text_embedder.embed_documents(text_chunks)

        for txt, vec in zip(text_chunks, text_vectors):
            records.append({
                "type": "text",
                "content": txt,
                "metadata": {"source": "text_chunk"}
            })
            vectors.append(np.array(vec, dtype="float32"))
        
        print(f"   ✅ Embedded {len(text_chunks)} chunks\n")

    # Step 4: Image Processing
    print(f"🖼️  Step 4: Processing {len(images)} page images...")
    
    success_count = 0
    
    for i, img_data in enumerate(images):
        img = img_data["image"]
        page_num = img_data["page_num"]
        
        print(f"   📄 Page {page_num:2d}/{len(images)}... ", end="", flush=True)

        # Generate caption (silent errors)
        caption = generate_caption_llava(img, page_num)
        
        # Generate CLIP embedding
        vec = clip_image_embed(img)
        
        # Check if embedding is valid (not all zeros)
        if vec is not None and not np.all(vec == 0):
            success_count += 1
            print("✅")
        else:
            print("⚠️")

        # Store
        records.append({
            "type": "image",
            "content": caption,
            "metadata": {
                "page_num": page_num,
                "source": "page_image"
            }
        })
        vectors.append(vec)

    print(f"\n   ✅ Processed {len(images)} images ({success_count} successful embeddings)\n")

    # Step 5: Build FAISS Index
    print("🔧 Step 5: Building FAISS index...")
    
    text_dim = len(vectors[0]) if vectors else 0
    image_dim = len(vectors[len(text_chunks)]) if len(vectors) > len(text_chunks) else 0
    
    print(f"   Text dimension:  {text_dim}")
    print(f"   Image dimension: {image_dim}")
    
    if text_dim != image_dim and text_dim > 0 and image_dim > 0:
        print(f"   ⚠️  Dimension mismatch - using separate indices\n")
        
        # Separate indices
        text_vectors = vectors[:len(text_chunks)]
        image_vectors = vectors[len(text_chunks):]
        
        text_records = records[:len(text_chunks)]
        image_records = records[len(text_chunks):]
        
        if text_vectors:
            text_index = faiss.IndexFlatIP(text_dim)
            text_index.add(np.vstack(text_vectors))
        else:
            text_index = None
        
        if image_vectors:
            image_index = faiss.IndexFlatIP(image_dim)
            image_index.add(np.vstack(image_vectors))
        else:
            image_index = None
        
        # Save
        with open(DB_PATH, "wb") as f:
            pickle.dump({
                "text_index": text_index,
                "text_records": text_records,
                "image_index": image_index,
                "image_records": image_records,
                "metadata": {
                    "text_dim": text_dim,
                    "image_dim": image_dim,
                    "num_text_chunks": len(text_chunks),
                    "num_images": len(images)
                }
            }, f)
    else:
        print(f"   ✅ Unified dimension: {len(vectors[0])}\n")
        
        # Single index
        dim = len(vectors[0])
        index = faiss.IndexFlatIP(dim)
        index.add(np.vstack(vectors))

        with open(DB_PATH, "wb") as f:
            pickle.dump({
                "index": index,
                "records": records,
                "metadata": {
                    "dim": dim,
                    "num_text_chunks": len(text_chunks),
                    "num_images": len(images)
                }
            }, f)

    # Summary
    file_size = os.path.getsize(DB_PATH) / 1024 / 1024
    
    print("\n" + "="*60)
    print("✅ INGESTION COMPLETED!")
    print("="*60)
    print(f"📊 Summary:")
    print(f"   • Text chunks:      {len(text_chunks)}")
    print(f"   • Page images:      {len(images)}")
    print(f"   • Successful CLIP:  {success_count}/{len(images)}")
    print(f"   • Total vectors:    {len(vectors)}")
    print(f"   • Database file:    {DB_PATH}")
    print(f"   • File size:        {file_size:.2f} MB")
    print("="*60 + "\n")


# ============ RUN SCRIPT ==================
if __name__ == "__main__":
    # Check Ollama
    try:
        response = requests.get('http://localhost:11434/api/tags', timeout=2)
        if response.status_code == 200:
            print("✅ Ollama server detected\n")
        else:
            print("⚠️  Ollama may not be running properly\n")
    except:
        print("⚠️  Cannot connect to Ollama - captions will be generic")
        print("   (This is OK - CLIP embeddings are more important)\n")
    
    # Run
    try:
        ingest(PDF_PATH)
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ FATAL ERROR: {e}")
        import traceback
        traceback.print_exc()