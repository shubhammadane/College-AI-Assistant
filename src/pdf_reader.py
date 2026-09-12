from pathlib import Path
import pymupdf

try:
    from src.config import DOCUMENTS_DIR
except ImportError:
    from config import DOCUMENTS_DIR


# --------------------------------------------------
# Read Single PDF
# --------------------------------------------------

def read_pdf(pdf_path):
    """
    Extract text from a single PDF file page by page.
    Returns a list of dicts: [{"page": page_num, "text": page_text}, ...]
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        print(f"⚠️ File does not exist: {pdf_path}")
        return []

    pages = []
    document = None
    try:
        document = pymupdf.open(str(pdf_path))
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text")
            if text and text.strip():
                pages.append({
                    "page": page_number,
                    "text": text
                })
    except Exception as e:
        print(f"⚠️ Error reading PDF {pdf_path.name}: {e}")
    finally:
        if document:
            try:
                document.close()
            except Exception:
                pass

    return pages


# --------------------------------------------------
# Read All PDFs
# --------------------------------------------------

def read_all_pdfs(documents_folder=None):
    """Read all PDF files from the CSE documents folder."""
    folder = Path(documents_folder) if documents_folder else DOCUMENTS_DIR

    all_documents = []
    if not folder.exists():
        print(f"⚠️ Documents folder does not exist: {folder}")
        return all_documents

    pdf_files = sorted(list(folder.glob("*.pdf")))
    print(f"\nFound {len(pdf_files)} PDF files in {folder.name}.\n")

    for pdf_file in pdf_files:
        print(f"Reading PDF: {pdf_file.name}")
        pages = read_pdf(pdf_file)
        all_documents.append({
            "source": pdf_file.name,
            "pages": pages
        })
        print(f"  -> Extracted {len(pages)} pages")

    return all_documents


# --------------------------------------------------
# CLI Demonstration
# --------------------------------------------------

if __name__ == "__main__":
    documents = read_all_pdfs()
    print("\n================================")
    print("PDF READING COMPLETED")
    print("================================")

    for doc in documents:
        print(f"\n📄 {doc['source']} ({len(doc['pages'])} pages)")
        if doc["pages"]:
            sample = doc["pages"][0]
            print(f"  Page {sample['page']} preview: {sample['text'][:200].strip()}...")