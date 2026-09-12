from pathlib import Path
import pickle
import sys

import faiss
from sentence_transformers import SentenceTransformer

try:
    from src.config import (
        VECTORSTORE_DIR,
        INDEX_FILE,
        METADATA_FILE,
        EMBEDDING_MODEL_NAME,
        ensure_directories
    )
    from src.document_processor import process_all_documents
    from src.chunker import create_chunks
except ImportError:
    from config import (
        VECTORSTORE_DIR,
        INDEX_FILE,
        METADATA_FILE,
        EMBEDDING_MODEL_NAME,
        ensure_directories
    )
    from document_processor import process_all_documents
    from chunker import create_chunks


# --------------------------------------------------
# Load Embedding Model
# --------------------------------------------------

_EMBEDDER = None

def get_embedding_model(model_name=EMBEDDING_MODEL_NAME):
    """Singleton getter for the SentenceTransformer embedding model."""
    global _EMBEDDER
    if _EMBEDDER is None:
        print(f"\n📦 Loading embedding model: {model_name}")
        _EMBEDDER = SentenceTransformer(model_name)
        print("✅ Embedding model ready.")
    return _EMBEDDER


# --------------------------------------------------
# Prepare Search Text
# --------------------------------------------------

def create_search_text(chunk):
    """
    Format a chunk with context-rich headers to optimize dense embedding alignment.
    """
    content = chunk.get("content", "")
    metadata = chunk.get("metadata", {})

    source = metadata.get("source", "Unknown")
    doc_type = metadata.get("file_type", metadata.get("type", "Unknown"))
    category = metadata.get("category", "General")
    year = metadata.get("year", "N/A")
    page = metadata.get("page", "N/A")
    sheet = metadata.get("sheet", "N/A")
    day = metadata.get("day", "")

    header_parts = [
        f"Department: Computer Science & Engineering (CSE)",
        f"Source: {source}",
        f"Type: {doc_type}",
        f"Category: {category}",
    ]
    if year and year != "N/A":
        header_parts.append(f"Year: {year}")
    if page and page != "N/A":
        header_parts.append(f"Page: {page}")
    if sheet and sheet != "N/A":
        header_parts.append(f"Sheet: {sheet}")
    if day:
        header_parts.append(f"Day: {day}")

    header = " | ".join(header_parts)
    return f"{header}\n\n{content}"


# --------------------------------------------------
# Create Vector Store
# --------------------------------------------------

def create_vector_store(rebuild=True):
    """
    Full pipeline to read documents, generate chunks, compute normalized embeddings,
    and persist the FAISS index and metadata.
    """
    ensure_directories()

    # Step 1: Read and process documents
    print("\n" + "="*50)
    print("STEP 1: READING AND PROCESSING DOCUMENTS")
    print("="*50)
    documents = process_all_documents()

    if not documents:
        print("❌ No documents found to index.")
        return None, None

    # Step 2: Create chunks
    print("\n" + "="*50)
    print("STEP 2: CREATING CHUNKS")
    print("="*50)
    chunks = create_chunks(documents)
    print(f"🧩 Total chunks created: {len(chunks)}")

    if not chunks:
        print("❌ Chunking produced zero chunks.")
        return None, None

    # Step 3: Load embedding model
    model = get_embedding_model()

    # Step 4: Prepare search texts
    print("\n" + "="*50)
    print("STEP 3: PREPARING EMBEDDINGS")
    print("="*50)
    texts = [create_search_text(c) for c in chunks]

    # Step 5: Compute normalized embeddings
    print("⏳ Computing dense vector embeddings (batch_size=32)...")
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        batch_size=32
    )

    dimension = embeddings.shape[1]
    print(f"✅ Generated embeddings with shape: {embeddings.shape}")

    # Step 6: Create FAISS index (Inner Product on L2-normalized vectors = Cosine Similarity)
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    print(f"✅ Stored {index.ntotal} vectors in FAISS IndexFlatIP")

    # Step 7: Persist FAISS index and metadata
    faiss.write_index(index, str(INDEX_FILE))
    print(f"💾 Saved FAISS index: {INDEX_FILE}")

    # Step 8: Standardize and save metadata
    metadata_list = []
    for chunk in chunks:
        meta = chunk.get("metadata", {}).copy()
        metadata_list.append({
            "content": chunk.get("content", ""),
            "metadata": meta
        })

    with open(METADATA_FILE, "wb") as f:
        pickle.dump(metadata_list, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"💾 Saved metadata list: {METADATA_FILE}")

    # Step 9: Verify consistency
    verify_vector_store()

    return index, metadata_list


# --------------------------------------------------
# Verification
# --------------------------------------------------

def verify_vector_store():
    """Verify integrity between FAISS index and metadata."""
    if not INDEX_FILE.exists() or not METADATA_FILE.exists():
        print("❌ Vector store files missing.")
        return False

    index = faiss.read_index(str(INDEX_FILE))
    with open(METADATA_FILE, "rb") as f:
        meta = pickle.load(f)

    if index.ntotal != len(meta):
        print(f"⚠️ Vector/Metadata count mismatch! Index: {index.ntotal}, Meta: {len(meta)}")
        return False

    print(f"\n🎉 Verification Successful:")
    print(f"   • Index Vectors:  {index.ntotal}")
    print(f"   • Metadata Count: {len(meta)}")
    print(f"   • Dimension:      {index.d}")
    return True


# --------------------------------------------------
# CLI Entrypoint
# --------------------------------------------------

if __name__ == "__main__":
    create_vector_store()