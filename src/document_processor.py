from pathlib import Path
import re

from pdf_reader import read_all_pdfs
from excel_reader import read_all_excel_files


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DOCUMENTS_FOLDER = Path("documents/CSE")


# --------------------------------------------------
# Text Cleaning
# --------------------------------------------------

def clean_text(text):
    """Clean extracted text."""

    if not text:
        return ""

    # Replace multiple spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    return text.strip()


# --------------------------------------------------
# Create PDF Documents
# --------------------------------------------------

def process_pdf_documents():

    documents = read_all_pdfs()

    processed_documents = []

    for document in documents:

        source = document["source"]

        for page_data in document["pages"]:

            text = clean_text(page_data["text"])

            if not text:
                continue

            processed_documents.append({
                "content": text,

                "metadata": {
                    "source": source,
                    "file_type": "pdf",
                    "page": page_data["page"],
                    "department": "CSE"
                }
            })

    return processed_documents


# --------------------------------------------------
# Create Excel Documents
# --------------------------------------------------

def process_excel_documents():

    documents = read_all_excel_files()

    processed_documents = []

    for document in documents:

        source = document["source"]

        for sheet_name, df in document["sheets"].items():

            # Convert dataframe into readable text
            table_text = df.to_string(
                index=False,
                header=False
            )

            table_text = clean_text(table_text)

            if not table_text:
                continue

            processed_documents.append({
                "content": table_text,

                "metadata": {
                    "source": source,
                    "file_type": "excel",
                    "sheet": sheet_name,
                    "department": "CSE"
                }
            })

    return processed_documents


# --------------------------------------------------
# Process All Documents
# --------------------------------------------------

def process_all_documents():

    print("\n================================")
    print("DOCUMENT PROCESSING STARTED")
    print("================================")

    pdf_documents = process_pdf_documents()

    print(f"\n📄 PDF sections: {len(pdf_documents)}")

    excel_documents = process_excel_documents()

    print(f"📊 Excel sections: {len(excel_documents)}")

    all_documents = pdf_documents + excel_documents

    print(f"\n📚 Total sections: {len(all_documents)}")

    return all_documents


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    documents = process_all_documents()

    print("\n================================")
    print("✅ DOCUMENT PROCESSING COMPLETED")
    print("================================")

    for i, document in enumerate(documents[:5], start=1):

        print(f"\n--- Document {i} ---")

        print("Source:",
              document["metadata"]["source"])

        print("Type:",
              document["metadata"]["file_type"])

        print("Content:")

        print(document["content"][:500])

        print("\n...")