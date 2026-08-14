import pandas as pd
from pathlib import Path


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DOCUMENTS_FOLDER = Path("documents/CSE")


# --------------------------------------------------
# Read Single Excel File
# --------------------------------------------------

def read_excel(excel_path):
    """Read all sheets from an Excel file."""

    print(f"\n📊 Reading: {excel_path.name}")

    excel_file = pd.ExcelFile(excel_path)

    print(f"Sheets found: {excel_file.sheet_names}")

    all_sheets = {}

    for sheet_name in excel_file.sheet_names:

        print(f"\n📄 Reading Sheet: {sheet_name}")

        df = pd.read_excel(
            excel_path,
            sheet_name=sheet_name,
            header=None
        )

        # Remove completely empty rows and columns
        df = df.dropna(how="all")
        df = df.dropna(axis=1, how="all")

        all_sheets[sheet_name] = df

        print(f"Rows: {len(df)} | Columns: {len(df.columns)}")

    return all_sheets


# --------------------------------------------------
# Read All Excel Files
# --------------------------------------------------

def read_all_excel_files():

    excel_files = list(DOCUMENTS_FOLDER.glob("*.xlsx"))

    print(f"\nFound {len(excel_files)} Excel files.\n")

    all_documents = []

    for excel_file in excel_files:

        sheets = read_excel(excel_file)

        all_documents.append({
            "source": excel_file.name,
            "sheets": sheets
        })

    return all_documents


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    documents = read_all_excel_files()

    print("\n================================")
    print("✅ EXCEL READING COMPLETED")
    print("================================")

    for document in documents:

        print(f"\n📊 Source: {document['source']}")

        for sheet_name, df in document["sheets"].items():

            print(f"\n--- Sheet: {sheet_name} ---")

            print(df.head(10).to_string(index=False, header=False))