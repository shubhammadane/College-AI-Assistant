from pathlib import Path
import re
import pandas as pd

try:
    from src.config import DOCUMENTS_DIR
except ImportError:
    from config import DOCUMENTS_DIR


# --------------------------------------------------
# Timetable Structure Extraction
# --------------------------------------------------

def extract_structured_timetable(df, sheet_name, source_name):
    """
    Intelligently parses the CSE Odd Semester timetable from Excel.
    Extracts Second Year (3rd Sem), Third Year (5th Sem), and Final Year (7th Sem)
    schedules day-by-day with time slots, subjects, batches, and faculty allocations.
    """
    structured_sections = []

    # Clean df to raw values
    raw_rows = []
    for _, row in df.iterrows():
        cleaned_row = [str(val).strip() if pd.notna(val) else "" for val in row]
        raw_rows.append(cleaned_row)

    # Detect year blocks
    current_year = None
    current_sem = None
    header_slots = []
    faculty_notes = []

    # First pass: collect faculty notes from right columns (cols 14-17)
    for row in raw_rows:
        row_str = " ".join(row)
        for val in row[12:]:
            if val and len(val) > 3 and not val.startswith("Unnamed") and val != "nan":
                # Look for faculty name or subject allocation pattern
                if any(k in val for k in ["Dr.", "Prof.", "Mr.", "Mrs.", "Faculty", "Contact", "Lab", "PEC", "OE", "Allocation"]):
                    faculty_notes.append(val)

    # Day mapping
    days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

    for r_idx, row in enumerate(raw_rows):
        first_cells = " ".join(row[:4]).lower()

        # Check for year headers
        if "second year" in first_cells or "2nd year" in first_cells or "3rd semester" in first_cells:
            current_year = "second"
            current_sem = "3rd Semester (SY B.Tech)"
            continue
        elif "third year" in first_cells or "3rd year" in first_cells or "5th semester" in first_cells:
            current_year = "third"
            current_sem = "5th Semester (TY B.Tech)"
            continue
        elif "final year" in first_cells or "4th year" in first_cells or "7th semester" in first_cells:
            current_year = "final"
            current_sem = "7th Semester (Final Year B.Tech)"
            continue

        # Check for slot header row
        if "day/time" in first_cells or "day / time" in first_cells or any("8:00" in c for c in row):
            header_slots = []
            for col_idx, cell in enumerate(row):
                if cell and cell != "Day/Time" and "interval" not in cell.lower() and cell != "nan":
                    header_slots.append((col_idx, cell))
            continue

        # Check for day rows
        day_match = None
        for day in days_order:
            if row and row[0].strip().lower() == day.lower() or (len(row) > 1 and row[1].strip().lower() == day.lower()):
                day_match = day
                break

        if day_match and current_year:
            # Found a day row for the current year
            day_slots = []
            row_items = []
            for col_idx, cell_text in enumerate(row):
                if not cell_text or cell_text == day_match or cell_text == "nan" or "interval" in cell_text.lower():
                    continue

                # Find matching time slot if available
                slot_time = "Scheduled Slot"
                for h_col, h_time in header_slots:
                    if h_col == col_idx:
                        slot_time = h_time
                        break

                if cell_text:
                    day_slots.append(f"  • {slot_time}: {cell_text}")
                    row_items.append(cell_text)

            schedule_text = (
                f"CSE DEPARTMENT TIMETABLE (AY 2026-27 ODD SEMESTER)\n"
                f"Program: B.Tech Computer Science & Engineering\n"
                f"Class / Year: {current_sem}\n"
                f"Academic Year: {current_year.capitalize()} Year\n"
                f"Day: {day_match}\n"
                f"Schedule:\n" + "\n".join(day_slots) if day_slots else f"  • No regular lectures scheduled for {day_match}."
            )

            structured_sections.append({
                "content": schedule_text,
                "metadata": {
                    "source": source_name,
                    "sheet": sheet_name,
                    "type": "excel",
                    "file_type": "excel",
                    "category": "timetable",
                    "department": "CSE",
                    "year": current_year,
                    "semester": current_sem,
                    "day": day_match.lower()
                }
            })

    # Add a general timetable summary chunk for each year if found
    years_found = list(dict.fromkeys(s["metadata"]["year"] for s in structured_sections))
    for yr in years_found:
        yr_sections = [s for s in structured_sections if s["metadata"]["year"] == yr]
        summary_text = (
            f"CSE DEPARTMENT WEEKLY TIMETABLE OVERVIEW (AY 2026-27 ODD SEMESTER)\n"
            f"Class: {yr_sections[0]['metadata']['semester']}\n"
            f"Department: Computer Science & Engineering (CSE)\n\n"
            + "\n\n".join(s["content"] for s in yr_sections)
        )
        structured_sections.append({
            "content": summary_text,
            "metadata": {
                "source": source_name,
                "sheet": sheet_name,
                "type": "excel",
                "file_type": "excel",
                "category": "timetable",
                "department": "CSE",
                "year": yr,
                "semester": yr_sections[0]["metadata"]["semester"],
                "day": "weekly_all"
            }
        })

    return structured_sections


# --------------------------------------------------
# Read Single Excel File
# --------------------------------------------------

def read_excel(excel_path):
    """Read all sheets from an Excel file safely."""
    excel_path = Path(excel_path)
    if not excel_path.exists():
        print(f"⚠️ File does not exist: {excel_path}")
        return {}

    all_sheets = {}
    try:
        excel_file = pd.ExcelFile(excel_path)
        for sheet_name in excel_file.sheet_names:
            try:
                df = pd.read_excel(excel_path, sheet_name=sheet_name, header=None)
                df = df.dropna(how="all")
                df = df.dropna(axis=1, how="all")
                all_sheets[sheet_name] = df
            except Exception as se:
                print(f"⚠️ Error reading sheet '{sheet_name}' in {excel_path.name}: {se}")
    except Exception as e:
        print(f"⚠️ Error opening Excel {excel_path.name}: {e}")

    return all_sheets


# --------------------------------------------------
# Read All Excel Files
# --------------------------------------------------

def read_all_excel_files(documents_folder=None):
    """Read all Excel files from the CSE documents folder."""
    folder = Path(documents_folder) if documents_folder else DOCUMENTS_DIR

    all_documents = []
    if not folder.exists():
        print(f"⚠️ Documents folder does not exist: {folder}")
        return all_documents

    excel_files = sorted(list(folder.glob("*.xlsx")) + list(folder.glob("*.xls")))
    print(f"\nFound {len(excel_files)} Excel files in {folder.name}.\n")

    for excel_file in excel_files:
        print(f"Reading Excel: {excel_file.name}")
        sheets = read_excel(excel_file)
        all_documents.append({
            "source": excel_file.name,
            "sheets": sheets
        })
        print(f"  -> Loaded {len(sheets)} sheets: {list(sheets.keys())}")

    return all_documents


# --------------------------------------------------
# CLI Demonstration
# --------------------------------------------------

if __name__ == "__main__":
    documents = read_all_excel_files()
    print("\n================================")
    print("EXCEL READING COMPLETED")
    print("================================")

    for doc in documents:
        print(f"\n📊 {doc['source']}")
        for sheet_name, df in doc["sheets"].items():
            print(f"\n--- Sheet: {sheet_name} (Rows: {len(df)}, Cols: {len(df.columns)}) ---")
            parsed = extract_structured_timetable(df, sheet_name, doc["source"])
            print(f"  -> Structured timetable sections generated: {len(parsed)}")
            if parsed:
                print("\nSample Section:\n" + parsed[0]["content"][:300])