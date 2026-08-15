from pathlib import Path
import pickle
import re
from collections import Counter

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

VECTORSTORE_FOLDER = BASE_DIR / "vectorstore"

INDEX_FILE = VECTORSTORE_FOLDER / "index.faiss"

METADATA_FILE = VECTORSTORE_FOLDER / "metadata.pkl"

MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

TOP_K = 5
CANDIDATE_MULTIPLIER = 10


# ============================================================
# SOURCE PRIORITY MAP
# ============================================================

SOURCE_PRIORITY = {
    "Faculty data.pdf": ["hod", "faculty", "staff", "professor"],
    "Courses.pdf": ["courses", "programs", "programmes", "offered"],
    "Vision mission.pdf": ["vision", "mission"],
    "Labs.pdf": ["labs", "laboratories", "lab"],
    "Revised CSE Odd sem 26-27 TT + Honors (4) (2).xlsx": ["timetable", "schedule"],
    "S.Y.B.Tech__CSE_Syllabus_w.e.f._A.Y._2024-2025_Updated.pdf": ["syllabus", "second_year", "sy", "2nd", "second"],
    "TY B.Tech.CSE)NEP  Curriculum &Structure.pdf": ["syllabus", "third_year", "ty", "3rd", "third"],
    "Final Year Y.B.Tech__CSE_Syllabus_NEW CBCS.pdf": ["syllabus", "final_year", "4th", "fourth"],
    "M TECH CSE  Updated Syllabus.pdf": ["syllabus", "mtech", "m.tech", "m tech"],
    "CSE _ Honours NEP Curriculum.pdf": ["honours", "honors"],
}

# Map years to their source pattern
YEAR_MAP = {
    "first": ["F.Y.B.Tech", "First Year", "1st", "FY"],
    "second": ["S.Y.B.Tech", "Second Year", "2nd", "SY"],
    "third": ["TY B.Tech", "Third Year", "3rd", "TY"],
    "final": ["Final Year", "Fourth Year", "4th"],
    "mtech": ["M TECH", "M.Tech", "MTech"],
}


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

print("\n================================")
print("LOADING RETRIEVER")
print("================================")

model = SentenceTransformer(MODEL_NAME)
print("✅ Embedding model loaded")


# ============================================================
# LOAD FAISS INDEX AND METADATA
# ============================================================

def load_index_and_metadata():
    """Load FAISS index and metadata with error handling."""
    
    if not INDEX_FILE.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {INDEX_FILE}\n"
            "Run: python src/vector_store.py"
        )
    
    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}\n"
            "Run: python src/vector_store.py"
        )
    
    index = faiss.read_index(str(INDEX_FILE))
    
    with open(METADATA_FILE, "rb") as file:
        metadata = pickle.load(file)
    
    print("✅ FAISS index loaded")
    print("✅ Metadata loaded")
    print(f"📊 Vectors: {index.ntotal}")
    print(f"📊 Metadata: {len(metadata)}")
    
    return index, metadata


INDEX, METADATA = load_index_and_metadata()


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):
    """Normalize text for comparison."""
    if not text:
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# METADATA HELPERS
# ============================================================

def get_metadata(item):
    """Safely get metadata from item."""
    metadata = item.get("metadata", {})
    if not isinstance(metadata, dict):
        return {}
    return metadata


def get_source(item):
    """Get source from item with fallback."""
    metadata = get_metadata(item)
    source = metadata.get("source", item.get("source", "Unknown"))
    return str(source)


def get_type(item):
    """Get document type from item with fallback."""
    metadata = get_metadata(item)
    doc_type = metadata.get("type", metadata.get("file_type", item.get("type", "Unknown")))
    return str(doc_type)


def get_page(item):
    """Get page number from item with fallback."""
    metadata = get_metadata(item)
    page = metadata.get("page", metadata.get("page_number", item.get("page", "Unknown")))
    return str(page) if page is not None else "Unknown"


def get_sheet(item):
    """Get sheet name from item with fallback."""
    metadata = get_metadata(item)
    sheet = metadata.get("sheet", metadata.get("sheet_name", item.get("sheet", "Unknown")))
    return str(sheet) if sheet is not None else "Unknown"


def get_location(item):
    """Get page/sheet location."""
    doc_type = get_type(item)
    if doc_type == "pdf":
        return f"Page {get_page(item)}"
    elif doc_type == "excel":
        sheet = get_sheet(item)
        return f"Sheet: {sheet}" if sheet and sheet != "Unknown" else "Excel Sheet"
    return get_page(item)


# ============================================================
# QUERY INTENT CLASSIFICATION
# ============================================================

def detect_intent(query):
    """Classify query intent using rule-based detection."""
    q = normalize_text(query)
    
    # HOD
    if any(phrase in q for phrase in [
        "who is the hod", "who is hod", "hod of cse", "cse hod",
        "head of department", "head of the department", "department head",
        "head of cse", "cse department head"
    ]):
        return "hod"
    
    # Faculty
    if any(phrase in q for phrase in [
        "faculty", "faculty members", "professors", "professor",
        "teaching staff", "staff members", "faculty data",
        "who are the faculty", "list of faculty", "teachers"
    ]):
        return "faculty"
    
    # Courses/Programs
    if any(phrase in q for phrase in [
        "courses offered", "courses are offered", "what courses",
        "available courses", "programs offered", "programmes offered",
        "what programs", "course list", "program list",
        "which courses", "which programs"
    ]):
        return "courses"
    
    # Vision
    if "vision" in q and "mission" not in q:
        return "vision"
    
    # Mission
    if "mission" in q and "vision" not in q:
        return "mission"
    
    # Vision and Mission together
    if "vision" in q and "mission" in q:
        return "vision_mission"
    
    # Timetable
    if any(phrase in q for phrase in [
        "timetable", "time table", "class schedule", "lecture schedule",
        "lecture timetable", "schedule", "today timetable", "weekly timetable"
    ]):
        return "timetable"
    
    # Labs
    if any(phrase in q for phrase in [
        "labs", "lab", "laboratories", "laboratory",
        "what labs", "available labs"
    ]):
        return "labs"
    
    # M.Tech
    if any(phrase in q for phrase in ["mtech", "m.tech", "m tech", "master of technology"]):
        return "mtech"
    
    # Honours
    if any(phrase in q for phrase in ["honours", "honors", "honour", "honor"]):
        return "honours"
    
    # Syllabus
    if any(phrase in q for phrase in [
        "syllabus", "curriculum", "course structure", "semester syllabus",
        "subjects", "course content", "topics", "paper pattern"
    ]):
        return "syllabus"
    
    return "general"


def detect_year(query):
    """Detect year mentioned in query."""
    q = normalize_text(query)
    
    # Second year detection
    if any(phrase in q for phrase in ["2nd", "second", "sy", "s.y"]):
        return "second"
    
    # Third year detection
    if any(phrase in q for phrase in ["3rd", "third", "ty", "t.y"]):
        return "third"
    
    # Final year detection
    if any(phrase in q for phrase in ["4th", "fourth", "final"]):
        return "final"
    
    # First year detection
    if any(phrase in q for phrase in ["1st", "first", "fy", "f.y"]):
        return "first"
    
    # M.Tech
    if any(phrase in q for phrase in ["mtech", "m.tech", "m tech"]):
        return "mtech"
    
    return None


# ============================================================
# QUERY EXPANSION
# ============================================================

def expand_query(query, intent, year):
    """Generate search variants for better retrieval."""
    variants = [query]
    q = normalize_text(query)
    
    # Add variant for HOD
    if intent == "hod":
        variants.append("HOD CSE Head of Department")
        variants.append("CSE Department Head")
        variants.append("Head of Computer Science Engineering Department")
    
    # Add variant for faculty
    if intent == "faculty":
        variants.append("CSE faculty members list")
        variants.append("Computer Science Engineering teaching staff")
    
    # Add variant for courses
    if intent == "courses":
        variants.append("Courses offered by CSE department")
        variants.append("CSE program list")
        variants.append("Computer Science Engineering courses")
    
    # Add variant for vision/mission
    if intent in ["vision", "vision_mission"]:
        variants.append("Vision of CSE Department")
    if intent in ["mission", "vision_mission"]:
        variants.append("Mission of CSE Department")
    
    # Add variant for timetable
    if intent == "timetable":
        variants.append("CSE class schedule")
        variants.append("CSE lecture timetable")
        variants.append("Semester timetable CSE")
    
    # Add variant for labs
    if intent == "labs":
        variants.append("CSE laboratories")
        variants.append("Computer Science labs")
    
    # Add year to variants
    if year:
        year_variants = {
            "first": ["First Year", "FY", "1st Year", "I Year"],
            "second": ["Second Year", "SY", "2nd Year", "II Year"],
            "third": ["Third Year", "TY", "3rd Year", "III Year"],
            "final": ["Final Year", "Fourth Year", "4th Year", "IV Year"],
            "mtech": ["M.Tech", "MTech", "M Tech"],
        }
        if year in year_variants:
            for year_term in year_variants[year]:
                variants.append(f"{year_term} CSE")
                variants.append(f"CSE {year_term}")
    
    # Deduplicate
    return list(dict.fromkeys(variants))


# ============================================================
# KEYWORD SCORING
# ============================================================

def get_keyword_score(query, item, intent, year):
    """Calculate keyword-based relevance score."""
    query_normalized = normalize_text(query)
    query_words = query_normalized.split()
    
    content = normalize_text(item.get("content", ""))
    source = normalize_text(get_source(item))
    doc_type = normalize_text(get_type(item))
    
    # Combine all text for matching
    search_text = f"{source} {doc_type} {content}"
    
    if not search_text:
        return 0.0
    
    score = 0.0
    
    # 1. Exact phrase matching
    if query_normalized and query_normalized in search_text:
        score += 0.4
    
    # 2. Word matching ratio
    matched_words = 0
    for word in query_words:
        if len(word) >= 2 and word in search_text:
            matched_words += 1
    
    if query_words:
        match_ratio = matched_words / len(query_words)
        score += match_ratio * 0.3
    
    # 3. Important term boosting
    important_terms = ["hod", "faculty", "courses", "vision", "mission", 
                       "timetable", "labs", "syllabus", "curriculum"]
    for term in important_terms:
        if term in query_normalized and term in search_text:
            score += 0.2
    
    # 4. Year boosting
    if year:
        year_patterns = {
            "first": ["f.y", "first year", "1st"],
            "second": ["s.y", "second year", "2nd"],
            "third": ["t.y", "third year", "3rd"],
            "final": ["final year", "fourth year", "4th"],
            "mtech": ["m tech", "m.tech", "mtech"],
        }
        if year in year_patterns:
            for pattern in year_patterns[year]:
                if pattern in search_text:
                    score += 0.5
                    break
    
    return score


# ============================================================
# METADATA SOURCE BOOSTING
# ============================================================

def get_source_boost(source, intent, year, query):
    """Calculate boost based on source relevance to query."""
    source_normalized = normalize_text(source)
    q_normalized = normalize_text(query)
    
    # Check source priority map
    for source_pattern, intents in SOURCE_PRIORITY.items():
        # Use flexible matching
        if source_pattern.lower() in source_normalized or source_normalized in source_pattern.lower():
            # Check if any intent matches
            if intent in intents:
                return 1.5
            # Check query contains any intent words
            for intent_word in intents:
                if intent_word in q_normalized:
                    return 1.2
            return 0.5
    
    # Year-based boosting
    if year == "second" and "s.y" in source_normalized:
        return 1.5
    if year == "third" and "t.y" in source_normalized:
        return 1.5
    if year == "final" and "final" in source_normalized:
        return 1.5
    if year == "mtech" and "m tech" in source_normalized:
        return 1.5
    if year == "first" and "f.y" in source_normalized:
        return 1.2
    
    # Excel/Timetable boosting
    if intent == "timetable" and ".xlsx" in source_normalized:
        return 1.8
    if ".xlsx" in source_normalized and "timetable" in q_normalized:
        return 1.5
    
    return 0.0


# ============================================================
# SEARCH DOCUMENTS
# ============================================================

def search_documents(query, top_k=TOP_K):
    """Main retrieval function with hybrid search."""
    
    print("\n================================")
    print("QUERY ANALYSIS")
    print("================================")
    print(f"Original Query: {query}")
    
    # ========================================================
    # QUERY ANALYSIS
    # ========================================================
    
    intent = detect_intent(query)
    year = detect_year(query)
    variants = expand_query(query, intent, year)
    
    print(f"Detected Intent: {intent}")
    print(f"Detected Year: {year}")
    print(f"Search Variants: {len(variants)}")
    for v in variants[:3]:
        print(f"  - {v}")
    
    # ========================================================
    # EMBED ALL VARIANTS
    # ========================================================
    
    # Get embeddings for all variants
    variant_embeddings = model.encode(
        variants,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    
    # Average the embeddings
    query_embedding = np.mean(variant_embeddings, axis=0)
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    query_embedding = query_embedding.reshape(1, -1)
    
    # ========================================================
    # FAISS SEARCH
    # ========================================================
    
    # Get more candidates for reranking
    candidate_k = min(
        max(top_k * CANDIDATE_MULTIPLIER, 20),
        INDEX.ntotal
    )
    
    scores, indices = INDEX.search(query_embedding, candidate_k)
    
    candidates = []
    
    # ========================================================
    # SCORE EACH CANDIDATE
    # ========================================================
    
    for vector_score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(METADATA):
            continue
        
        item = METADATA[idx]
        source = get_source(item)
        doc_type = get_type(item)
        
        # Calculate all scores
        keyword_sc = get_keyword_score(query, item, intent, year)
        source_boost_sc = get_source_boost(source, intent, year, query)
        
        # Final score: semantic + keyword + metadata
        # Normalize semantic score to [0, 1] range
        semantic_sc = float(vector_score) / 1.5  # Approximate normalization
        semantic_sc = max(0, min(1, semantic_sc))
        
        final_score = (
            semantic_sc * 0.55 +
            keyword_sc * 0.30 +
            source_boost_sc * 0.15
        )
        
        candidates.append({
            "index": int(idx),
            "vector_score": float(vector_score),
            "keyword_score": keyword_sc,
            "source_boost": source_boost_sc,
            "score": final_score,
            "content": item.get("content", ""),
            "metadata": get_metadata(item),
            "source": source,
            "type": doc_type,
            "page": get_page(item),
            "sheet": get_sheet(item),
            "location": get_location(item),
        })
    
    # ========================================================
    # SORT AND DE-DUPLICATE
    # ========================================================
    
    candidates.sort(key=lambda x: x["score"], reverse=True)
    
    results = []
    seen_content = set()
    seen_sources = Counter()
    
    for item in candidates:
        content_key = normalize_text(item["content"])[:200]
        
        if content_key in seen_content:
            continue
        seen_content.add(content_key)
        
        # Limit same source
        source_key = item["source"]
        if seen_sources[source_key] >= 2:
            # Allow only 2 chunks per source
            continue
        seen_sources[source_key] += 1
        
        results.append(item)
        
        if len(results) >= top_k:
            break
    
    # ========================================================
    # PRINT RESULTS
    # ========================================================
    
    print("\n================================")
    print("RETRIEVAL RESULTS")
    print("================================")
    
    if not results:
        print("❌ No relevant documents found.")
        return []
    
    print(f"\n{'Rank':<6} {'Final':<8} {'Semantic':<10} {'Keyword':<10} {'Source':<35} {'Location'}")
    print("-" * 90)
    
    for rank, result in enumerate(results, 1):
        print(
            f"{rank:<6} {result['score']:.3f}   {result['vector_score']:.3f}    "
            f"{result['keyword_score']:.3f}    {result['source'][:35]:<35} {result['location']}"
        )
    
    return results


# ============================================================
# RETRIEVE CONTEXT (API)
# ============================================================

def retrieve_context(query, top_k=5):
    """Retrieve context for answer generation."""
    return search_documents(query, top_k=top_k)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("\n================================")
    print("🎓 CSE COLLEGE AI RETRIEVER")
    print("================================")
    print("\nType 'exit' to stop.")
    
    while True:
        try:
            query = input("\nEnter your question: ").strip()
        except KeyboardInterrupt:
            print("\n\n👋 Exiting...")
            break
        
        if query.lower() == "exit":
            print("\n👋 Exiting...")
            break
        
        if not query:
            print("⚠️ Please enter a question.")
            continue
        
        results = search_documents(query, top_k=5)
        
        if results:
            print("\n📝 TOP RESULT:")
            print("-" * 50)
            print(f"Source: {results[0]['source']}")
            print(f"Location: {results[0]['location']}")
            print(f"\n{results[0]['content'][:500]}...")