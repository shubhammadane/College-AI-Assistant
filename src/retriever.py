from pathlib import Path
import pickle

import faiss
from sentence_transformers import SentenceTransformer


# ==================================================
# CONFIGURATION
# ==================================================

VECTORSTORE_FOLDER = Path("vectorstore")

INDEX_FILE = VECTORSTORE_FOLDER / "index.faiss"
METADATA_FILE = VECTORSTORE_FOLDER / "metadata.pkl"

MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


# ==================================================
# LOAD EMBEDDING MODEL
# ==================================================

def load_model():

    print("\n================================")
    print("LOADING EMBEDDING MODEL")
    print("================================")

    model = SentenceTransformer(MODEL_NAME)

    print("✅ Embedding model loaded")

    return model


# ==================================================
# LOAD VECTOR STORE
# ==================================================

def load_vector_store():

    print("\n================================")
    print("LOADING VECTOR STORE")
    print("================================")

    if not INDEX_FILE.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {INDEX_FILE}"
        )

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    # Load FAISS
    index = faiss.read_index(
        str(INDEX_FILE)
    )

    print(
        f"✅ FAISS index loaded"
    )

    print(
        f"📊 Vectors: {index.ntotal}"
    )

    # Load metadata
    with open(
        METADATA_FILE,
        "rb"
    ) as file:

        metadata = pickle.load(file)

    print(
        f"✅ Metadata loaded: {len(metadata)}"
    )

    return index, metadata


# ==================================================
# QUERY ENHANCEMENT
# ==================================================

def enhance_query(query):

    q = query.lower().strip()

    enhanced_query = query

    # ----------------------------------------------
    # Year detection
    # ----------------------------------------------

    if (
        "2nd year" in q
        or "second year" in q
        or "sy" in q
        or "s.y" in q
    ):

        enhanced_query += (
            " SY B.Tech CSE "
            "Second Year "
            "Semester III Semester IV "
            "curriculum syllabus"
        )

    elif (
        "1st year" in q
        or "first year" in q
        or "fy" in q
        or "f.y" in q
    ):

        enhanced_query += (
            " FY B.Tech CSE "
            "First Year "
            "Semester I Semester II "
            "curriculum syllabus"
        )

    elif (
        "3rd year" in q
        or "third year" in q
        or "ty" in q
        or "t.y" in q
    ):

        enhanced_query += (
            " TY B.Tech CSE "
            "Third Year "
            "Semester V Semester VI "
            "curriculum syllabus"
        )

    elif (
        "4th year" in q
        or "fourth year" in q
        or "final year" in q
    ):

        enhanced_query += (
            " Final Year B.Tech CSE "
            "Semester VII Semester VIII "
            "curriculum syllabus"
        )

    # ----------------------------------------------
    # Syllabus detection
    # ----------------------------------------------

    if (
        "syllabus" in q
        or "curriculum" in q
        or "subjects" in q
        or "course" in q
    ):

        enhanced_query += (
            " course code course title "
            "teaching scheme credits "
            "semester curriculum structure"
        )

    return enhanced_query


# ==================================================
# GET METADATA VALUE
# ==================================================

def get_metadata_value(metadata, key):

    if not isinstance(metadata, dict):
        return "Unknown"

    value = metadata.get(key)

    if value is None:
        return "Unknown"

    return value


# ==================================================
# SEARCH DOCUMENTS
# ==================================================

def search_documents(
    query,
    model,
    index,
    metadata,
    top_k=5
):

    print("\n================================")
    print("SEARCHING DOCUMENTS")
    print("================================")

    print(f"🔎 Query: {query}")

    # ----------------------------------------------
    # Enhance query
    # ----------------------------------------------

    enhanced_query = enhance_query(query)

    print(
        f"🔍 Enhanced Query: {enhanced_query}"
    )

    # ----------------------------------------------
    # Create query embedding
    # ----------------------------------------------

    query_embedding = model.encode(
        [enhanced_query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # ----------------------------------------------
    # Search FAISS
    # ----------------------------------------------

    search_k = min(
        top_k * 4,
        index.ntotal
    )

    scores, indices = index.search(
        query_embedding,
        search_k
    )

    results = []

    # ----------------------------------------------
    # Process results
    # ----------------------------------------------

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx < 0:
            continue

        if idx >= len(metadata):
            continue

        item = metadata[idx]

        content = item.get(
            "content",
            ""
        )

        item_metadata = item.get(
            "metadata",
            {}
        )

        source = get_metadata_value(
            item_metadata,
            "source"
        )

        page = item_metadata.get(
            "page",
            item_metadata.get(
                "sheet",
                "Unknown"
            )
        )

        # ------------------------------------------
        # Simple relevance filtering
        # ------------------------------------------

        content_lower = content.lower()
        source_lower = str(source).lower()

        bonus = 0.0

        q = query.lower()

        # CSE bonus
        if "cse" in q:
            if "cse" in source_lower:
                bonus += 0.05

        # Syllabus bonus
        if (
            "syllabus" in q
            or "curriculum" in q
        ):

            if (
                "sy" in source_lower
                or "syllabus" in source_lower
                or "curriculum" in source_lower
            ):
                bonus += 0.10

        # Second year bonus
        if (
            "2nd year" in q
            or "second year" in q
        ):

            if (
                "s.y" in source_lower
                or "sy" in source_lower
                or "second" in content_lower
                or "semester – iii" in content_lower
                or "semester iii" in content_lower
                or "semester – iv" in content_lower
                or "semester iv" in content_lower
            ):
                bonus += 0.15

        final_score = float(score) + bonus

        results.append({
            "score": final_score,
            "original_score": float(score),
            "content": content,
            "metadata": item_metadata
        })

    # ----------------------------------------------
    # Sort by final score
    # ----------------------------------------------

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:top_k]


# ==================================================
# DISPLAY RESULTS
# ==================================================

def display_results(results):

    print("\n================================")
    print("SEARCH RESULTS")
    print("================================")

    if not results:

        print(
            "❌ No relevant documents found."
        )

        return

    for i, result in enumerate(
        results,
        start=1
    ):

        metadata_info = result[
            "metadata"
        ]

        source = get_metadata_value(
            metadata_info,
            "source"
        )

        page = metadata_info.get(
            "page",
            metadata_info.get(
                "sheet",
                "Unknown"
            )
        )

        doc_type = metadata_info.get(
            "type",
            "Unknown"
        )

        print(
            f"\n#{i}"
        )

        print(
            f"Score: {result['score']:.4f}"
        )

        print(
            f"Original Score: "
            f"{result['original_score']:.4f}"
        )

        print(
            f"📄 Source: {source}"
        )

        print(
            f"📂 Type: {doc_type}"
        )

        print(
            f"📍 Page/Sheet: {page}"
        )

        print("\n📝 Content:")

        print(
            result["content"][:1200]
        )

        print(
            "\n------------------------------"
        )


# ==================================================
# MAIN CHAT LOOP
# ==================================================

def main():

    print("\n================================")
    print("🤖 COLLEGE AI ASSISTANT")
    print("================================")

    # Load model
    model = load_model()

    # Load vector database
    index, metadata = load_vector_store()

    print("\n================================")
    print("✅ RETRIEVER READY")
    print("================================")

    print(
        "\nAsk questions about CSE documents."
    )

    print(
        "Type 'exit' to stop."
    )

    # ----------------------------------------------
    # Chat loop
    # ----------------------------------------------

    while True:

        try:

            question = input(
                "\nEnter your question: "
            )

        except KeyboardInterrupt:

            print(
                "\n\n👋 Exiting..."
            )

            break

        # ------------------------------------------
        # Exit
        # ------------------------------------------

        if question.lower().strip() == "exit":

            print(
                "\n👋 Goodbye!"
            )

            break

        # ------------------------------------------
        # Empty question
        # ------------------------------------------

        if not question.strip():

            print(
                "⚠️ Please enter a question."
            )

            continue

        # ------------------------------------------
        # Search
        # ------------------------------------------

        results = search_documents(
            query=question,
            model=model,
            index=index,
            metadata=metadata,
            top_k=5
        )

        # ------------------------------------------
        # Display
        # ------------------------------------------

        display_results(
            results
        )


# ==================================================
# RUN
# ==================================================

if __name__ == "__main__":

    main()