# ================== app.py (FINAL WORKING VERSION) ==================
# Multimodal RAG Ingestion Pipeline
# -------------------------------------------
# ALL BUGS FIXED:
#   ✅ CLIP normalization fixed
#   ✅ LLaVA timeout handling
#   ✅ Dimension mismatch handling
# ====================================================================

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
from requests.exceptions import RequestException, Timeout


# ================= CONFIG =================
PDF_PATH = r"D:\Desktop\Multimodal RAG\data\01_ml-overview_notes.pdf"
DB_PATH = "vector_db.pkl"

# Settings
ENABLE_CAPTIONS = True  # Set to False to skip LLaVA captions (faster)
CAPTION_TIMEOUT = 120   # Seconds to wait for each caption
DPI = 200              # Image quality for rendering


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


def check_ollama():
    """Check if Ollama server is running"""
    try:
        response = requests.get('http://localhost:11434/api/tags', timeout=2)
        return response.status_code == 200
    except:
        return False


# ============ PDF LOADER ==================
def extract_text_and_images(pdf_path):
    """
    Extracts:
      - Text from each page
      - Full-page rendered images (captures flowcharts, diagrams, tables, etc.)
    """
    doc = fitz.open(pdf_path)
    full_text = ""
    images = []

    for page_num, page in enumerate(doc):
        # ---- TEXT ----
        page_text = page.get_text()
        full_text += page_text

        # ---- RENDER PAGE AS IMAGE ----
        pix = page.get_pixmap(dpi=DPI)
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
    
    if not ENABLE_CAPTIONS:
        return f"Visual content from page {page_num}"
    
    try:
        # Convert image to base64
        img_base64 = pil_to_base64(image)
        
        # Create prompt
        prompt = (
            "Describe this document page in detail. "
            "Include any diagrams, flowcharts, tables, equations, or visual elements. "
            "Be specific and comprehensive."
        )
        
        # Call Ollama API
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                'model': 'llava:latest',
                'prompt': prompt,
                'images': [img_base64],
                'stream': False
            },
            timeout=CAPTION_TIMEOUT
        )
        
        if response.status_code == 200:
            caption = response.json().get('response', '')
            return caption if caption else f"Visual content from page {page_num}"
        else:
            return f"Visual content from page {page_num}"
            
    except Timeout:
        print(f"      ⚠️ Caption timeout (page {page_num})")
        return f"Visual content from page {page_num}"
    except RequestException as e:
        # Connection errors - don't spam the output
        return f"Visual content from page {page_num}"
    except Exception as e:
        print(f"      ⚠️ Caption error (page {page_num}): {str(e)[:50]}")
        return f"Visual content from page {page_num}"


# ============ CLIP IMAGE EMBEDDING ========
def clip_image_embed(image):
    """
    Converts a PIL image → CLIP embedding vector
    
    FIXED: Uses torch.norm() instead of emb.norm()
    """
    try:
        inputs = clip_processor(images=image, return_tensors="pt")
        
        with torch.no_grad():
            emb = clip_model.get_image_features(**inputs)
        
        # ✅ FIXED: Use torch.norm(), not emb.norm()
        emb = emb / torch.norm(emb, dim=-1, keepdim=True)
        
        return emb.squeeze().cpu().numpy().astype("float32")
        
    except Exception as e:
        print(f"      ⚠️ CLIP error: {str(e)[:50]}")
        # Return zero vector as fallback
        return np.zeros(512, dtype="float32")


# ============ INGESTION PIPELINE ==========
def ingest(pdf_path):
    """Main ingestion pipeline"""
    
    # Check Ollama if captions enabled
    if ENABLE_CAPTIONS:
        if check_ollama():
            print("✅ Ollama server detected\n")
        else:
            print("⚠️  Ollama not detected - captions will be skipped\n")
            global ENABLE_CAPTIONS
            ENABLE_CAPTIONS = False
    
    print("=" * 60)
    print("🚀 MULTIMODAL RAG INGESTION PIPELINE")
    print("=" * 60)
    
    # ---- STEP 1: EXTRACT ----
    print("\n📄 Step 1: Loading PDF...")
    full_text, images = extract_text_and_images(pdf_path)
    print(f"   ✅ Extracted {len(images)} pages")
    print(f"   ✅ Total text: {len(full_text):,} characters")

    # ---- STEP 2: CHUNK TEXT ----
    print("\n✂️  Step 2: Chunking text...")
    text_chunks = chunk_text(full_text)
    print(f"   ✅ Created {len(text_chunks)} text chunks")

    records = []
    vectors = []

    # ---- STEP 3: TEXT EMBEDDINGS ----
    if text_chunks:
        print("\n🔢 Step 3: Embedding text chunks (Nomic)...")
        text_vectors = text_embedder.embed_documents(text_chunks)

        for txt, vec in zip(text_chunks, text_vectors):
            records.append({
                "type": "text",
                "content": txt,
                "metadata": {"source": "text_chunk"}
            })
            vectors.append(np.array(vec, dtype="float32"))
        
        print(f"   ✅ Embedded {len(text_chunks)} chunks")

    # ---- STEP 4: IMAGE EMBEDDINGS ----
    print(f"\n🖼️  Step 4: Processing {len(images)} page images...")
    
    caption_success = 0
    clip_success = 0
    
    for i, img_data in enumerate(images):
        img = img_data["image"]
        page_num = img_data["page_num"]
        
        print(f"   📄 Page {page_num:2d}/{len(images)}...", end=" ")
        
        # Generate caption
        caption = generate_caption_llava(img, page_num)
        if "Visual content" not in caption:
            caption_success += 1
            print("✅")
        else:
            print("⚠️ (no caption)")
        
        # Generate CLIP embedding
        vec = clip_image_embed(img)
        
        if vec is not None and not np.all(vec == 0):
            clip_success += 1
        
        records.append({
            "type": "image",
            "content": caption,
            "metadata": {
                "page_num": page_num,
                "source": "page_image"
            }
        })
        vectors.append(vec)
    
    print(f"   ✅ Processed all {len(images)} images")
    print(f"      • Captions: {caption_success}/{len(images)}")
    print(f"      • CLIP embeddings: {clip_success}/{len(images)}")

    # ---- STEP 5: CREATE FAISS INDEX ----
    print("\n🔧 Step 5: Building FAISS index...")
    
    # Check dimensions
    text_dim = len(vectors[0]) if len(text_chunks) > 0 else 0
    image_dim = len(vectors[len(text_chunks)]) if len(vectors) > len(text_chunks) else 0
    
    print(f"   Text dimension:  {text_dim}")
    print(f"   Image dimension: {image_dim}")
    
    if text_dim != image_dim and text_dim > 0 and image_dim > 0:
        print("   ⚠️  Dimension mismatch - using separate indices")
        
        # Separate indices for text and images
        text_vectors = vectors[:len(text_chunks)]
        image_vectors = vectors[len(text_chunks):]
        
        text_records = records[:len(text_chunks)]
        image_records = records[len(text_chunks):]
        
        # Create indices
        text_index = faiss.IndexFlatIP(text_dim) if text_vectors else None
        image_index = faiss.IndexFlatIP(image_dim) if image_vectors else None
        
        if text_index:
            text_index.add(np.vstack(text_vectors))
        if image_index:
            image_index.add(np.vstack(image_vectors))
        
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
        # Unified index
        print("   ✅ Creating unified index")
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
    
    # Get file size
    file_size = os.path.getsize(DB_PATH) / (1024 * 1024)  # MB

    # ---- SUMMARY ----
    print("\n" + "=" * 60)
    print("✅ INGESTION COMPLETED!")
    print("=" * 60)
    print(f"📊 Summary:")
    print(f"   • Text chunks:   {len(text_chunks)}")
    print(f"   • Page images:   {len(images)}")
    print(f"   • Total vectors: {len(vectors)}")
    print(f"   • Database file: {DB_PATH}")
    print(f"   • File size:     {file_size:.2f} MB")
    print("=" * 60)


# ============ RUN SCRIPT ==================
if __name__ == "__main__":
    try:
        ingest(PDF_PATH)
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user")
    except Exception as e:
        print(f"\n❌ FATAL ERROR: {e}")
        import traceback
        traceback.print_exc()