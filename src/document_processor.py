from pathlib import Path
import re

try:
    from src.config import DOCUMENTS_DIR
    from src.pdf_reader import read_all_pdfs
    from src.excel_reader import read_all_excel_files, extract_structured_timetable
except ImportError:
    from config import DOCUMENTS_DIR
    from pdf_reader import read_all_pdfs
    from excel_reader import read_all_excel_files, extract_structured_timetable


# --------------------------------------------------
# Advanced Text Cleaning
# --------------------------------------------------

# Invisible and zero-width characters to strip
ZERO_WIDTH_CHARS = re.compile(r"[\u200b\u200c\u200d\ufeff\u200e\u200f\u00ad]")

def clean_text(text):
    """
    Thoroughly clean extracted text:
    - Strips invisible zero-width unicode characters
    - Preserves Devanagari and English alphanumeric text
    - Normalizes horizontal spaces and linebreaks
    """
    if not text:
        return ""

    text = str(text)

    # 1. Remove zero-width spaces and control characters
    text = ZERO_WIDTH_CHARS.sub("", text)

    # 2. Normalize non-breaking spaces
    text = text.replace("\u00a0", " ")

    # 3. Collapse consecutive spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # 4. Collapse consecutive newlines (preserve at most double newline)
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    return text.strip()


# --------------------------------------------------
# Metadata Inference
# --------------------------------------------------

def infer_document_metadata(source_name, page_text=""):
    """
    Infer academic year, category, and department for a document source.
    """
    src_lower = source_name.lower()
    text_lower = page_text.lower()[:300] if page_text else ""

    category = "general"
    year = None

    # Category classification
    if "faculty" in src_lower or "staff" in src_lower:
        category = "faculty"
    elif "course" in src_lower:
        category = "courses"
    elif "lab" in src_lower:
        category = "labs"
    elif "vision" in src_lower or "mission" in src_lower:
        category = "vision_mission"
    elif "about" in src_lower or "dept" in src_lower:
        category = "department"
    elif "honour" in src_lower or "honor" in src_lower:
        category = "honours"
    elif "m tech" in src_lower or "mtech" in src_lower or "m.tech" in src_lower:
        category = "syllabus"
        year = "mtech"
    elif "timetable" in src_lower or "tt" in src_lower or ".xlsx" in src_lower:
        category = "timetable"
    elif "syllabus" in src_lower or "curriculum" in src_lower or "structure" in src_lower:
        category = "syllabus"

    # Year classification
    if not year:
        if any(k in src_lower for k in ["f.y", "fy", "first year", "1st"]):
            year = "first"
        elif any(k in src_lower for k in ["s.y", "sy", "second year", "2nd"]):
            year = "second"
        elif any(k in src_lower for k in ["t.y", "ty", "third year", "3rd"]):
            year = "third"
        elif any(k in src_lower for k in ["final year", "fourth year", "4th"]):
            year = "final"
        elif any(k in src_lower for k in ["m tech", "mtech", "m.tech"]):
            year = "mtech"

    return {
        "category": category,
        "year": year,
        "department": "CSE"
    }


# --------------------------------------------------
# Process PDF Documents
# --------------------------------------------------

def process_pdf_documents(documents_folder=None):
    """Process and clean all PDF documents from the documents folder."""
    documents = read_all_pdfs(documents_folder)
    processed_documents = []

    for document in documents:
        source = document["source"]
        doc_inferred = infer_document_metadata(source)

        for page_data in document["pages"]:
            cleaned = clean_text(page_data["text"])
            if not cleaned:
                continue

            page_num = page_data["page"]
            metadata = {
                "source": source,
                "file_type": "pdf",
                "type": "pdf",
                "page": page_num,
                "sheet": "N/A",
                "department": "CSE",
                "category": doc_inferred["category"],
                "year": doc_inferred["year"]
            }

            processed_documents.append({
                "content": cleaned,
                "metadata": metadata
            })

    return processed_documents


# --------------------------------------------------
# Process Excel Documents
# --------------------------------------------------

def process_excel_documents(documents_folder=None):
    """Process and clean all Excel documents with structured timetable extraction."""
    documents = read_all_excel_files(documents_folder)
    processed_documents = []

    for document in documents:
        source = document["source"]

        for sheet_name, df in document["sheets"].items():
            # Check if this is a timetable sheet
            if "tt" in source.lower() or "time" in source.lower() or "timetable" in sheet_name.lower():
                structured_tts = extract_structured_timetable(df, sheet_name, source)
                for sec in structured_tts:
                    cleaned_content = clean_text(sec["content"])
                    if cleaned_content:
                        sec["content"] = cleaned_content
                        sec["metadata"]["page"] = "N/A"
                        processed_documents.append(sec)
            else:
                # General Excel fallback
                table_text = df.to_string(index=False, header=False)
                cleaned_text = clean_text(table_text)
                if not cleaned_text:
                    continue

                doc_inferred = infer_document_metadata(source)
                processed_documents.append({
                    "content": cleaned_text,
                    "metadata": {
                        "source": source,
                        "file_type": "excel",
                        "type": "excel",
                        "sheet": sheet_name,
                        "page": "N/A",
                        "department": "CSE",
                        "category": doc_inferred["category"],
                        "year": doc_inferred["year"]
                    }
                })

    return processed_documents


# --------------------------------------------------
# Process All Documents
# --------------------------------------------------

def process_all_documents(documents_folder=None):
    """Aggregate, clean, and enrich all PDF and Excel documents."""
    print("\n================================")
    print("DOCUMENT PROCESSING STARTED")
    print("================================")

    pdf_docs = process_pdf_documents(documents_folder)
    print(f"📄 PDF sections processed: {len(pdf_docs)}")

    excel_docs = process_excel_documents(documents_folder)
    print(f"📊 Excel sections processed: {len(excel_docs)}")

    all_documents = pdf_docs + excel_docs
    print(f"📚 Total document sections: {len(all_documents)}")
    print("================================")

    return all_documents


# --------------------------------------------------
# CLI Demonstration
# --------------------------------------------------

if __name__ == "__main__":
    docs = process_all_documents()
    print(f"\n✅ Total processed document sections: {len(docs)}")

    # Show category distribution
    categories = {}
    for d in docs:
        cat = d["metadata"].get("category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1

    print("\nCategory Distribution:")
    for cat, count in categories.items():
        print(f"  • {cat:<15}: {count} sections")