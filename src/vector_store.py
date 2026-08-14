from pathlib import Path
import pickle

import faiss
from sentence_transformers import SentenceTransformer

from chunker import create_chunks
from document_processor import process_all_documents


# ============================================================
# CONFIGURATION
# ============================================================

VECTORSTORE_FOLDER = Path("vectorstore")

INDEX_FILE = VECTORSTORE_FOLDER / "index.faiss"
METADATA_FILE = VECTORSTORE_FOLDER / "metadata.pkl"

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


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
# CREATE SEARCH TEXT
# ============================================================

def create_search_text(chunk):
    """
    Create better embedding text by combining
    document metadata + actual content.

    This helps semantic retrieval understand
    what the chunk is about.
    """

    content = chunk.get("content", "")

    metadata = chunk.get("metadata", {})

    if not isinstance(metadata, dict):
        metadata = {}

    source = metadata.get(
        "source",
        ""
    )

    document_type = metadata.get(
        "type",
        metadata.get(
            "document_type",
            ""
        )
    )

    page = metadata.get(
        "page",
        ""
    )

    sheet = metadata.get(
        "sheet",
        metadata.get(
            "sheet_name",
            ""
        )
    )

    # --------------------------------------------------------
    # Build metadata context
    # --------------------------------------------------------

    metadata_context = []

    if source:
        metadata_context.append(
            f"Source: {source}"
        )

    if document_type:
        metadata_context.append(
            f"Document Type: {document_type}"
        )

    if page:
        metadata_context.append(
            f"Page: {page}"
        )

    if sheet:
        metadata_context.append(
            f"Sheet: {sheet}"
        )

    metadata_text = "\n".join(
        metadata_context
    )

    # --------------------------------------------------------
    # Final embedding text
    # --------------------------------------------------------

    if metadata_text:

        return (
            metadata_text
            + "\n"
            + "Content:\n"
            + content
        )

    return content


# ============================================================
# CREATE FAISS VECTOR STORE
# ============================================================

def create_vector_store():

    # --------------------------------------------------------
    # Create vectorstore folder
    # --------------------------------------------------------

    VECTORSTORE_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # STEP 1 — PROCESS DOCUMENTS
    # ========================================================

    print("\n================================")
    print("READING DOCUMENTS")
    print("================================")

    documents = process_all_documents()

    print(
        f"\n📚 Documents/sections: {len(documents)}"
    )

    if not documents:

        print("❌ No documents found.")

        return

    # ========================================================
    # STEP 2 — CREATE CHUNKS
    # ========================================================

    print("\n================================")
    print("CREATING CHUNKS")
    print("================================")

    chunks = create_chunks(
        documents
    )

    print(
        f"🧩 Total chunks: {len(chunks)}"
    )

    if not chunks:

        print("❌ No chunks found.")

        return

    # ========================================================
    # STEP 3 — LOAD EMBEDDING MODEL
    # ========================================================

    model = load_embedding_model()

    # ========================================================
    # STEP 4 — CREATE SEARCH TEXT
    # ========================================================

    print("\n================================")
    print("PREPARING SEARCH TEXT")
    print("================================")

    search_texts = []

    for chunk in chunks:

        search_text = create_search_text(
            chunk
        )

        search_texts.append(
            search_text
        )

    print(
        f"✅ Search texts prepared: {len(search_texts)}"
    )

    # ========================================================
    # SHOW SAMPLE SEARCH TEXT
    # ========================================================

    print("\n================================")
    print("SAMPLE SEARCH TEXT")
    print("================================")

    print(
        search_texts[0][:1000]
    )

    # ========================================================
    # STEP 5 — CREATE EMBEDDINGS
    # ========================================================

    print("\n================================")
    print("CREATING EMBEDDINGS")
    print("================================")

    print("⏳ Please wait...")

    embeddings = model.encode(
        search_texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print(
        "✅ Embeddings created"
    )

    print(
        f"Embedding shape: {embeddings.shape}"
    )

    # ========================================================
    # STEP 6 — CREATE FAISS INDEX
    # ========================================================

    print("\n================================")
    print("CREATING FAISS INDEX")
    print("================================")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(
        embeddings
    )

    print(
        f"✅ Vectors stored: {index.ntotal}"
    )

    # ========================================================
    # STEP 7 — SAVE FAISS INDEX
    # ========================================================

    faiss.write_index(
        index,
        str(INDEX_FILE)
    )

    print(
        f"✅ FAISS index saved: {INDEX_FILE}"
    )

    # ========================================================
    # STEP 8 — SAVE CORRECT METADATA
    # ========================================================

    print("\n================================")
    print("SAVING METADATA")
    print("================================")

    metadata = []

    for chunk in chunks:

        chunk_metadata = chunk.get(
            "metadata",
            {}
        )

        if not isinstance(
            chunk_metadata,
            dict
        ):
            chunk_metadata = {}

        record = {

            # Actual text
            "content": chunk.get(
                "content",
                ""
            ),

            # Keep complete metadata
            "metadata": chunk_metadata,

            # ------------------------------------------------
            # Also store common fields directly
            # ------------------------------------------------

            "source": chunk_metadata.get(
                "source",
                "Unknown"
            ),

            "type": chunk_metadata.get(
                "type",
                chunk_metadata.get(
                    "document_type",
                    "Unknown"
                )
            ),

            "page": chunk_metadata.get(
                "page",
                "Unknown"
            ),

            "sheet": chunk_metadata.get(
                "sheet",
                chunk_metadata.get(
                    "sheet_name",
                    "Unknown"
                )
            )
        }

        metadata.append(
            record
        )

    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    with open(
        METADATA_FILE,
        "wb"
    ) as file:

        pickle.dump(
            metadata,
            file
        )

    print(
        f"✅ Metadata saved: {METADATA_FILE}"
    )

    # ========================================================
    # VERIFY METADATA
    # ========================================================

    print("\n================================")
    print("VERIFYING METADATA")
    print("================================")

    if metadata:

        first = metadata[0]

        print(
            f"📄 Source: {first['source']}"
        )

        print(
            f"📂 Type: {first['type']}"
        )

        print(
            f"📍 Page: {first['page']}"
        )

        print(
            f"📝 Content length: "
            f"{len(first['content'])}"
        )

    # ========================================================
    # COMPLETED
    # ========================================================

    print("\n================================")
    print("🎉 VECTOR STORE CREATED")
    print("================================")

    print(
        f"FAISS index : {INDEX_FILE}"
    )

    print(
        f"Metadata    : {METADATA_FILE}"
    )

    print(
        f"Vectors     : {index.ntotal}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    create_vector_store()