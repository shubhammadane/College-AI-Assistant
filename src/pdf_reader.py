import pymupdf
from pathlib import Path


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DOCUMENTS_FOLDER = Path("documents/CSE")


# --------------------------------------------------
# Read Single PDF
# --------------------------------------------------

def read_pdf(pdf_path):
    """Extract text from a single PDF file."""

    document = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text")

        if text.strip():
            pages.append({
                "page": page_number,
                "text": text
            })

    document.close()

    return pages


# --------------------------------------------------
# Read All PDFs
# --------------------------------------------------

def read_all_pdfs():
    """Read all PDF files from the CSE documents folder."""

    all_documents = []

    pdf_files = list(DOCUMENTS_FOLDER.glob("*.pdf"))

    print(f"\nFound {len(pdf_files)} PDF files.\n")

    for pdf_file in pdf_files:

        print(f"Reading: {pdf_file.name}")

        pages = read_pdf(pdf_file)

        all_documents.append({
            "source": pdf_file.name,
            "pages": pages
        })

        print(f"Pages extracted: {len(pages)}")


    return all_documents


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    documents = read_all_pdfs()

    print("\n================================")
    print("PDF READING COMPLETED")
    print("================================")

    for document in documents:

        print(f"\n📄 {document['source']}")

        for page in document["pages"][:1]:

            print(f"Page {page['page']}:")

            print(page["text"][:500])

            print("\n...")