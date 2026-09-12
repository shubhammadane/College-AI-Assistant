from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from src.config import CHUNK_SIZE, CHUNK_OVERLAP
    from src.document_processor import process_all_documents
except ImportError:
    from config import CHUNK_SIZE, CHUNK_OVERLAP
    from document_processor import process_all_documents


# --------------------------------------------------
# Text Splitter Factory
# --------------------------------------------------

def get_text_splitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Create a configured RecursiveCharacterTextSplitter."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            "; ",
            " ",
            ""
        ]
    )


# --------------------------------------------------
# Create Chunks
# --------------------------------------------------

def create_chunks(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """
    Split processed documents into overlapping chunks while faithfully
    propagating all metadata fields (source, page, sheet, category, year, department, etc.).
    """
    splitter = get_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []

    for doc in documents:
        content = doc.get("content", "").strip()
        metadata = doc.get("metadata", {}).copy()

        if not content:
            continue

        # For structured timetable day-sections, if they are already small and self-contained,
        # keep them whole so the table rows are not fragmented!
        if metadata.get("category") == "timetable" and len(content) <= chunk_size * 1.2:
            chunk_meta = metadata.copy()
            chunk_meta["chunk"] = 1
            chunk_meta["total_chunks_in_section"] = 1
            chunks.append({
                "content": content,
                "metadata": chunk_meta
            })
            continue

        # Standard splitting
        text_chunks = splitter.split_text(content)
        total_chunks = len(text_chunks)

        for chunk_num, text in enumerate(text_chunks, start=1):
            cleaned = text.strip()
            if not cleaned:
                continue

            chunk_meta = metadata.copy()
            chunk_meta["chunk"] = chunk_num
            chunk_meta["total_chunks_in_section"] = total_chunks

            chunks.append({
                "content": cleaned,
                "metadata": chunk_meta
            })

    return chunks


# --------------------------------------------------
# CLI Demonstration
# --------------------------------------------------

if __name__ == "__main__":
    print("\n================================")
    print("STEP 4: INTELLIGENT CHUNKING")
    print("================================")

    docs = process_all_documents()
    chunks = create_chunks(docs)

    print(f"\n🧩 Total chunks created: {len(chunks)}")

    if chunks:
        sample = chunks[0]
        print(f"\nSample Chunk 1:")
        print(f"  Source:   {sample['metadata'].get('source')}")
        print(f"  Category: {sample['metadata'].get('category')}")
        print(f"  Year:     {sample['metadata'].get('year')}")
        print(f"  Page:     {sample['metadata'].get('page')}")
        print(f"  Sheet:    {sample['metadata'].get('sheet')}")
        print(f"  Content preview: {sample['content'][:200]}...")