from pathlib import Path
import pickle
import re

import faiss
from sentence_transformers import SentenceTransformer

from chunker import create_chunks
from document_processor import process_all_documents


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

VECTORSTORE_FOLDER = BASE_DIR / "vectorstore"

INDEX_FILE = VECTORSTORE_FOLDER / "index.faiss"
METADATA_FILE = VECTORSTORE_FOLDER / "metadata.pkl"

MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

def load_embedding_model():
    print("\n================================")
    print("LOADING EMBEDDING MODEL")
    print("================================")
    model = SentenceTransformer(MODEL_NAME)
    print("✅ Embedding model loaded")
    return model


# ============================================================
# GET SAFE METADATA
# ============================================================

def get_chunk_metadata(chunk):
    metadata = chunk.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    return metadata


# ============================================================
# CREATE SEARCH TEXT
# ============================================================

def create_search_text(chunk):
    content = chunk.get("content", "")
    metadata = get_chunk_metadata(chunk)
    
    source = metadata.get("source", chunk.get("source", ""))
    doc_type = metadata.get("file_type", metadata.get("type", chunk.get("type", "")))
    page = metadata.get("page", metadata.get("page_number", chunk.get("page", "")))
    sheet = metadata.get("sheet", metadata.get("sheet_name", chunk.get("sheet", "")))
    
    search_text = f"""Source: {source}
Type: {doc_type}
Page: {page}
Sheet: {sheet}
Content:
{content}"""
    
    return search_text.strip()


# ============================================================
# CREATE VECTOR STORE
# ============================================================

def create_vector_store():
    # Create vectorstore folder
    VECTORSTORE_FOLDER.mkdir(parents=True, exist_ok=True)
    
    # STEP 1: READ DOCUMENTS
    print("\n================================")
    print("READING DOCUMENTS")
    print("================================")
    documents = process_all_documents()
    print(f"\n📚 Documents/sections: {len(documents)}")
    
    # STEP 2: CREATE CHUNKS
    print("\n================================")
    print("CREATING CHUNKS")
    print("================================")
    chunks = create_chunks(documents)
    print(f"🧩 Total chunks: {len(chunks)}")
    
    if not chunks:
        print("❌ No chunks found.")
        return
    
    # STEP 3: LOAD EMBEDDING MODEL
    model = load_embedding_model()
    
    # STEP 4: PREPARE SEARCH TEXT
    print("\n================================")
    print("PREPARING SEARCH TEXT")
    print("================================")
    
    texts = []
    for chunk in chunks:
        search_text = create_search_text(chunk)
        texts.append(search_text)
    
    print(f"✅ Search texts prepared: {len(texts)}")
    
    # STEP 5: CREATE EMBEDDINGS
    print("\n================================")
    print("CREATING EMBEDDINGS")
    print("================================")
    print("⏳ Please wait...")
    
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        batch_size=32
    )
    
    print("✅ Embeddings created")
    print(f"Embedding shape: {embeddings.shape}")
    
    # STEP 6: CREATE FAISS INDEX
    print("\n================================")
    print("CREATING FAISS INDEX")
    print("================================")
    
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    print(f"✅ Vectors stored: {index.ntotal}")
    
    # STEP 7: SAVE FAISS INDEX
    faiss.write_index(index, str(INDEX_FILE))
    print(f"✅ FAISS index saved: {INDEX_FILE}")
    
    # STEP 8: SAVE METADATA
    print("\n================================")
    print("SAVING METADATA")
    print("================================")
    
    metadata_list = []
    
    for chunk in chunks:
        metadata = dict(get_chunk_metadata(chunk))
        
        # Ensure consistent metadata fields
        if "source" not in metadata:
            metadata["source"] = chunk.get("source", "Unknown")
        
        if "type" not in metadata:
            # Use file_type as type
            if "file_type" in metadata:
                metadata["type"] = metadata["file_type"]
            else:
                metadata["type"] = chunk.get("type", "Unknown")
        
        if "page" not in metadata:
            if "page_number" in metadata:
                metadata["page"] = metadata["page_number"]
            else:
                metadata["page"] = chunk.get("page", "Unknown")
        
        if "sheet" not in metadata:
            if "sheet_name" in metadata:
                metadata["sheet"] = metadata["sheet_name"]
            else:
                metadata["sheet"] = chunk.get("sheet", "Unknown")
        
        metadata_list.append({
            "content": chunk.get("content", ""),
            "metadata": metadata
        })
    
    with open(METADATA_FILE, "wb") as file:
        pickle.dump(metadata_list, file)
    
    print(f"✅ Metadata saved: {METADATA_FILE}")
    
    # STEP 9: VERIFY
    print("\n================================")
    print("VERIFYING METADATA")
    print("================================")
    
    if metadata_list:
        first = metadata_list[0]
        print(f"📄 Source: {first['metadata'].get('source')}")
        print(f"📂 Type: {first['metadata'].get('type')}")
        print(f"📍 Page: {first['metadata'].get('page')}")
        print(f"📑 Sheet: {first['metadata'].get('sheet')}")
        print(f"📝 Content length: {len(first['content'])}")
    
    print("\n================================")
    print("🎉 VECTOR STORE CREATED")
    print("================================")
    print(f"FAISS index : {INDEX_FILE}")
    print(f"Metadata    : {METADATA_FILE}")
    print(f"Vectors     : {index.ntotal}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    create_vector_store()