from document_processor import process_all_documents
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# Chunking Configuration
# --------------------------------------------------

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


# --------------------------------------------------
# Create Text Splitter
# --------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]
)


# --------------------------------------------------
# Create Chunks
# --------------------------------------------------

def create_chunks(documents):

    chunks = []

    for document in documents:

        content = document["content"]
        metadata = document["metadata"]

        # Split content
        text_chunks = text_splitter.split_text(content)

        for chunk_number, chunk_text in enumerate(
            text_chunks,
            start=1
        ):

            chunk_metadata = metadata.copy()

            chunk_metadata["chunk"] = chunk_number

            chunks.append({
                "content": chunk_text,
                "metadata": chunk_metadata
            })

    return chunks


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    print("\n================================")
    print("STEP 4: INTELLIGENT CHUNKING")
    print("================================")

    # Get processed documents
    documents = process_all_documents()

    print(f"\n📚 Documents/sections received: {len(documents)}")

    # Create chunks
    chunks = create_chunks(documents)

    print(f"🧩 Total chunks created: {len(chunks)}")

    print("\n================================")
    print("SAMPLE CHUNKS")
    print("================================")

    for i, chunk in enumerate(chunks[:5], start=1):

        print(f"\n--- Chunk {i} ---")

        print("Source:",
              chunk["metadata"].get("source"))

        print("Type:",
              chunk["metadata"].get("file_type"))

        print("Page/Sheet:",
              chunk["metadata"].get(
                  "page",
                  chunk["metadata"].get("sheet", "N/A")
              ))

        print("\nContent:")

        print(chunk["content"][:500])

        print("\n----------------")