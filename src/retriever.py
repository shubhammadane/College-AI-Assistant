from pathlib import Path
import pickle
import re
from datetime import datetime
from collections import Counter

import faiss
import numpy as np

try:
    from src.config import (
        INDEX_FILE,
        METADATA_FILE,
        TOP_K,
        CANDIDATE_MULTIPLIER
    )
    from src.vector_store import get_embedding_model
except ImportError:
    from config import (
        INDEX_FILE,
        METADATA_FILE,
        TOP_K,
        CANDIDATE_MULTIPLIER
    )
    from vector_store import get_embedding_model


# ============================================================
# SOURCE PRIORITY MAP
# ============================================================

SOURCE_PRIORITY = {
    "Faculty data.pdf": ["hod", "faculty", "staff", "professor", "teacher"],
    "Courses.pdf": ["courses", "programs", "programmes", "offered", "intake"],
    "Vision mission.pdf": ["vision", "mission", "peo", "pso"],
    "Labs.pdf": ["labs", "laboratories", "lab", "computer centre"],
    "Revised CSE Odd sem 26-27 TT + Honors (4) (2).xlsx": ["timetable", "schedule", "timing", "lecture"],
    "F.Y.B.Tech__CSE_Syllabus_w.e.f._A.Y._2023-2024_Updated-1 (1).pdf": ["syllabus", "first_year", "fy", "1st"],
    "S.Y.B.Tech__CSE_Syllabus_w.e.f._A.Y._2024-2025_Updated.pdf": ["syllabus", "second_year", "sy", "2nd"],
    "TY B.Tech.CSE)NEP  Curriculum &Structure.pdf": ["syllabus", "third_year", "ty", "3rd"],
    "Final Year Y.B.Tech__CSE_Syllabus_NEW CBCS.pdf": ["syllabus", "final_year", "4th", "fourth"],
    "M TECH CSE  Updated Syllabus.pdf": ["syllabus", "mtech", "m.tech", "m tech"],
    "CSE _ Honours NEP Curriculum.pdf": ["honours", "honors"],
    "About Dept.pdf": ["department", "dept", "established", "about"]
}

# Days map (English + Marathi/Hindi)
DAYS_MAP = {
    "monday": ["monday", "सोमवार", "somwar", "somvaar"],
    "tuesday": ["tuesday", "मंगळवार", "mangalwar", "mangalvaar"],
    "wednesday": ["wednesday", "बुधवार", "budhwar", "budhvaar"],
    "thursday": ["thursday", "गुरुवार", "गुरूवार", "guruwar", "guruvaar"],
    "friday": ["friday", "शुक्रवार", "shukrawar", "shukravaar"],
    "saturday": ["saturday", "शनिवार", "shaniwar", "shanivaar"],
    "sunday": ["sunday", "रविवार", "raviwar"]
}


# ============================================================
# SAFE TEXT NORMALIZATION (PRESERVES DEVANAGARI)
# ============================================================

def normalize_text(text):
    """
    Safely normalize text for keyword matching:
    - Lowercase text
    - Preserves English alphanumeric characters AND Devanagari Unicode block (\\u0900-\\u097F)
    - Collapses extra whitespace
    """
    if not text:
        return ""
    text = str(text).lower()
    # Keep standard ASCII alphanumeric + Devanagari script (\u0900-\u097F) + spaces
    text = re.sub(r"[^\w\s\u0900-\u097F]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# METADATA EXTRACTION HELPERS
# ============================================================

def get_metadata(item):
    """Safely return metadata dictionary."""
    meta = item.get("metadata", {})
    return meta if isinstance(meta, dict) else {}

def get_source(item):
    return str(get_metadata(item).get("source", item.get("source", "Unknown")))

def get_type(item):
    meta = get_metadata(item)
    return str(meta.get("type", meta.get("file_type", item.get("type", "Unknown"))))

def get_page(item):
    meta = get_metadata(item)
    page = meta.get("page", item.get("page", "N/A"))
    return str(page) if page is not None and str(page) != "Unknown" else "N/A"

def get_sheet(item):
    meta = get_metadata(item)
    sheet = meta.get("sheet", item.get("sheet", "N/A"))
    return str(sheet) if sheet is not None and str(sheet) != "Unknown" else "N/A"

def get_category(item):
    source = get_source(item).lower()
    doc_type = get_type(item).lower()
    if doc_type == "excel" or ".xlsx" in source:
        return "timetable"
    if "honours" in source or "honor" in source:
        return "honours"
    if "syllabus" in source or "curriculum" in source or "structure" in source:
        return "syllabus"
    if "faculty" in source:
        return "faculty"
    if "courses" in source:
        return "courses"
    if "vision" in source or "mission" in source:
        return "vision_mission"
    if "about dept" in source:
        return "department"
    if "labs.pdf" in source:
        return "labs"
    return str(get_metadata(item).get("category", item.get("category", "general"))).lower()

def get_year(item):
    source = get_source(item).lower()
    doc_type = get_type(item).lower()
    if doc_type == "excel" or ".xlsx" in source:
        return get_metadata(item).get("year", item.get("year", None))
    if "m tech" in source or "mtech" in source:
        return "mtech"
    if "s.y" in source:
        return "second"
    if "f.y" in source:
        return "first"
    if "ty b.tech" in source or "t.y" in source:
        return "third"
    if "final year" in source:
        return "final"
    if any(k in source for k in ["faculty", "courses", "labs", "vision", "about dept", "honours"]):
        return None
    return get_metadata(item).get("year", item.get("year", None))

def get_day(item):
    return get_metadata(item).get("day", item.get("day", None))

def get_location(item):
    """Returns human-readable location (Page N or Sheet: Name)."""
    doc_type = get_type(item).lower()
    page = get_page(item)
    sheet = get_sheet(item)

    if doc_type == "pdf" and page != "N/A":
        return f"Page {page}"
    elif doc_type == "excel" and sheet != "N/A":
        return f"Sheet: {sheet}"
    elif page != "N/A":
        return f"Page {page}"
    elif sheet != "N/A":
        return f"Sheet: {sheet}"
    return "Document Section"


# ============================================================
# QUERY INTENT CLASSIFICATION
# ============================================================

def has_pattern(pattern, text):
    """
    Match pattern safely:
    Uses word boundary for short alphanumeric tokens (<= 4 chars)
    to prevent 'lab' or 'sy' matching inside 'syllabus', or 'ty' inside 'faculty'.
    """
    if len(pattern) <= 4 and re.match(r'^[a-zA-Z0-9]+$', pattern):
        return re.search(r'\b' + re.escape(pattern) + r'\b', text) is not None
    return pattern in text


def detect_intent(query):
    """
    Classify query intent supporting English, Marathi, and Hindi.
    """
    q = normalize_text(query)

    # 1. HOD Intent
    hod_patterns = [
        "hod", "head of department", "head of the department", "department head",
        "cse hod", "hod of cse", "head of cse", "head of cs", "head of dept",
        "cse dept head", "department chief",
        "विभाग प्रमुख", "विभागप्रमुख", "विभागाचे प्रमुख", "विभाग प्रमुख कोण",
        "hod kon aahe", "hod kon", "hod kaun hai", "kaun hai hod", "विभागाध्यक्ष"
    ]
    if any(has_pattern(p, q) for p in hod_patterns):
        return "hod"

    if re.search(r'\bhead\s+(?:of\s+)?(?:the\s+)?(?:computer\s+(?:science\s+)?(?:and\s+engineering\s+)?|cse\s+|cs\s+)?(?:department|dept)\b', q):
        return "hod"
    if re.search(r'\b(?:computer\s+science|cse|cs)\s+(?:department\s+|dept\s+)?head\b', q):
        return "hod"
    if re.search(r'\bhead\s+of\s+(?:computer\s+science|cse|cs)\b', q):
        return "hod"

    # 2. Timetable Intent
    tt_patterns = [
        "timetable", "time table", "schedule", "class schedule", "lecture schedule",
        "today timetable", "todays timetable", "today's timetable",
        "वेळापत्रक", "वेळा पत्रक", "velapatrak", "samay sarni", "samay-sarni",
        "aajche velapatrak", "aaj ka timetable", "today's schedule"
    ]
    if any(has_pattern(p, q) for p in tt_patterns):
        return "timetable"

    # 3. Syllabus Intent (Check before labs/courses to avoid 'lab' in 'syllabus')
    syllabus_patterns = [
        "syllabus", "curriculum", "subjects", "course structure", "topics",
        "अभ्यासक्रम", "विषय", "vishay", "konta vishay", "syllabus dakhav",
        "syllabus dikhao", "course content", "paper pattern"
    ]
    if any(has_pattern(p, q) for p in syllabus_patterns):
        return "syllabus"

    # 4. Faculty Intent
    faculty_patterns = [
        "faculty", "faculties", "professor", "professors", "teacher", "teachers",
        "teaching staff", "staff", "who teaches", "who is teaching",
        "प्राध्यापक", "शिक्षक", "shikshak", "shikavtat", "kon shikavtat",
        "padhate hain", "kaun padhate"
    ]
    if any(has_pattern(p, q) for p in faculty_patterns):
        return "faculty"

    # 5. Courses Intent
    course_patterns = [
        "course", "courses", "programs", "programmes", "degree", "b.tech", "btech",
        "courses offered", "programs offered", "intake", "seats",
        "अभ्यासक्रम", "konta course", "available courses"
    ]
    if any(has_pattern(p, q) for p in course_patterns) and "syllabus" not in q:
        return "courses"

    # 6. Vision / Mission Intent
    if "vision" in q and "mission" not in q:
        return "vision"
    if "mission" in q and "vision" not in q:
        return "mission"
    if ("vision" in q and "mission" in q) or "ध्येय" in q or "उद्दिष्ट" in q:
        return "vision_mission"

    # 7. Honours Intent
    if any(has_pattern(p, q) for p in ["honours", "honors", "honour", "honor", "ऑनर्स"]):
        return "honours"

    # 8. M.Tech Intent
    if any(has_pattern(p, q) for p in ["mtech", "m.tech", "m tech", "master of technology"]):
        return "mtech"

    # 9. Labs Intent (Strict whole-word matching)
    lab_patterns = [
        "lab", "labs", "laboratory", "laboratories", "computer centre",
        "प्रयोगशाळा", "prayogshala"
    ]
    if any(has_pattern(p, q) for p in lab_patterns):
        return "labs"

    # 10. Department Overview Intent
    dept_patterns = [
        "about dept", "about department", "department information", "established",
        "history", "विभागाची माहिती", "cse department"
    ]
    if any(has_pattern(p, q) for p in dept_patterns):
        return "department"

    return "general"


# ============================================================
# ACADEMIC YEAR DETECTION
# ============================================================

def detect_year(query):
    """
    Detect academic year from query supporting FY, SY, TY, Final Year, M.Tech
    in English, Marathi, and Hindi.
    Uses word boundaries to prevent 'sy' from matching inside 'syllabus'.
    """
    q = normalize_text(query)

    # First year
    if any(has_pattern(p, q) for p in ["1st", "first", "fy", "f y", "प्रथम वर्ष", "pahila varsh", "pehla saal"]):
        return "first"

    # Third year (check before second to prioritize explicit 3rd/third/ty)
    if any(has_pattern(p, q) for p in ["3rd", "third", "ty", "t y", "तृतीय वर्ष", "tisra varsh", "teesra saal"]):
        return "third"

    # Final year / Fourth year
    if any(has_pattern(p, q) for p in ["4th", "fourth", "final", "अंतिम वर्ष", "shevatche varsh", "aakhri saal"]):
        return "final"

    # Second year (safe word-boundary matching)
    if any(has_pattern(p, q) for p in ["2nd", "second", "sy", "s y", "द्वितीय वर्ष", "dusra varsh", "doosra saal"]):
        return "second"

    # M.Tech
    if any(has_pattern(p, q) for p in ["mtech", "m.tech", "m tech"]):
        return "mtech"

    return None


# ============================================================
# DAY & "TODAY" DETECTION FOR TIMETABLES
# ============================================================

def detect_day(query):
    """
    Detect target day of week for timetable queries.
    If 'today' or 'आज' is present, uses the actual current system day.
    """
    q = normalize_text(query)

    # Check for "today"
    if any(p in q for p in ["today", "आज", "aaj", "aajche", "aajcha"]):
        current_day_name = datetime.now().strftime("%A").lower()
        return current_day_name, True

    # Check for specific days
    for day_canonical, aliases in DAYS_MAP.items():
        if any(alias in q for alias in aliases):
            return day_canonical, False

    return None, False


# ============================================================
# QUERY EXPANSION & MULTILINGUAL BRIDGING
# ============================================================

def expand_query(query, intent, year, target_day=None, is_today=False):
    """
    Generate search variants with rich academic domain keywords.
    Bridges Marathi and Hindi queries to English document vocabulary.
    """
    variants = [query]
    q_norm = normalize_text(query)

    # Add English canonical variants based on intent
    if intent == "hod":
        variants.append("HOD CSE Head of Department Faculty profile designation")
        variants.append("Head of Computer Science and Engineering Department")

    elif intent == "faculty":
        variants.append("CSE faculty members professors teaching staff qualifications")
        variants.append("Computer Science Engineering teachers faculty list")

    elif intent == "courses":
        variants.append("Courses offered B.Tech M.Tech Ph.D. intake capacity CSE department")

    elif intent in ["vision", "vision_mission"]:
        variants.append("Vision of Computer Science and Engineering department")

    if intent in ["mission", "vision_mission"]:
        variants.append("Mission of Computer Science and Engineering department")

    elif intent == "timetable":
        tt_base = "CSE Department Timetable schedule"
        if target_day:
            day_cap = target_day.capitalize()
            variants.append(f"{day_cap} CSE Timetable {day_cap} schedule")
            if is_today:
                variants.append(f"Today {day_cap} CSE lecture schedule")
        if year:
            variants.append(f"{year.capitalize()} Year Timetable {target_day or ''}")
        variants.append(tt_base)

    elif intent == "labs":
        variants.append("CSE laboratories Computer Centre Labs hardware software network lab")

    elif intent == "honours":
        variants.append("CSE Honours NEP Curriculum degree subjects credit structure")

    elif intent == "mtech":
        variants.append("M.Tech CSE syllabus curriculum subjects Master of Technology")

    elif intent == "syllabus":
        variants.append("CSE Syllabus curriculum subjects course structure")
        if year:
            year_labels = {
                "first": "F.Y.B.Tech First Year Syllabus",
                "second": "S.Y.B.Tech Second Year Syllabus",
                "third": "TY B.Tech Third Year Syllabus Curriculum",
                "final": "Final Year B.Tech Syllabus CBCS",
                "mtech": "M TECH CSE Updated Syllabus"
            }
            if year in year_labels:
                variants.append(year_labels[year])

    elif intent == "department":
        variants.append("About Department of Computer Science and Engineering established 1986")

    # Add year-specific anchors
    if year:
        yr_map = {
            "first": ["FY CSE", "First Year B.Tech CSE"],
            "second": ["SY CSE", "Second Year B.Tech CSE"],
            "third": ["TY CSE", "Third Year B.Tech CSE"],
            "final": ["Final Year B.Tech CSE", "4th Year CSE"],
            "mtech": ["M.Tech CSE", "MTech Computer Science"]
        }
        if year in yr_map:
            for term in yr_map[year]:
                variants.append(term)

    # Deduplicate while preserving order
    return list(dict.fromkeys(variants))


# ============================================================
# KEYWORD SCORING (BM25-INSPIRED)
# ============================================================

def get_keyword_score(query, item, intent, year, target_day=None):
    """
    Calculate normalized keyword relevance score in [0, 1].
    Uses word boundaries and token sets to avoid accidental substring collisions
    such as 'sy' or 'lab' inside 'syllabus', or 'ty' inside 'faculty'.
    """
    q_norm = normalize_text(query)
    q_tokens = [w for w in q_norm.split() if len(w) >= 2]
    if not q_tokens:
        return 0.0

    content_norm = normalize_text(item.get("content", ""))
    source_norm = normalize_text(get_source(item))
    doc_type_norm = normalize_text(get_type(item))
    category_norm = get_category(item)
    search_space = f"{source_norm} {category_norm} {doc_type_norm} {content_norm}"
    search_words = set(search_space.split())

    score = 0.0

    # 1. Exact phrase matching in content or header (up to 0.40)
    if q_norm and q_norm in search_space:
        score += 0.40

    # 2. Token overlap ratio (up to 0.35) using safe token matching
    matched = 0
    for token in q_tokens:
        if token in search_words:
            matched += 1
        elif len(token) > 4 and token in search_space:
            matched += 1
    score += (matched / len(q_tokens)) * 0.35

    # 3. Intent term match (up to 0.15) using word boundary pattern matching
    intent_terms = {
        "hod": ["hod", "head of department", "head of dept", "head of"],
        "faculty": ["faculty", "professor", "teaching", "staff"],
        "courses": ["courses", "intake", "duration", "b.tech", "m.tech"],
        "vision": ["vision"],
        "mission": ["mission"],
        "vision_mission": ["vision", "mission"],
        "timetable": ["timetable", "schedule", "slot", "lecture"],
        "labs": ["lab", "laboratory", "laboratories"],
        "honours": ["honours", "honors"],
        "mtech": ["m.tech", "mtech"],
        "syllabus": ["syllabus", "curriculum", "course structure"]
    }
    if intent in intent_terms:
        if any(has_pattern(term, search_space) for term in intent_terms[intent]):
            score += 0.15

    # 4. Day match for timetable (up to 0.10)
    if target_day and has_pattern(target_day, search_space):
        score += 0.10

    return min(1.0, score)


# ============================================================
# METADATA BOOSTING
# ============================================================

def get_metadata_boost(item, intent, year, target_day=None):
    """
    Calculate metadata boost in [0, 1] based on structured category,
    academic year, and timetable day matching.
    """
    item_category = get_category(item)
    item_year = get_year(item)
    item_day = get_day(item)
    source = get_source(item)
    boost = 0.0

    # Category match
    if intent == "hod" and ("faculty" in item_category or "Faculty data" in source):
        boost += 0.45
    elif intent == "faculty" and ("faculty" in item_category or "Faculty data" in source):
        boost += 0.45
    elif intent == "timetable":
        if item_category == "timetable" or ".xlsx" in source:
            boost += 0.45
        elif item_category == "syllabus":
            boost -= 0.15
    elif intent in ["courses", "programs"] and ("course" in item_category or "Courses" in source):
        boost += 0.45
    elif intent in ["vision", "mission", "vision_mission"] and ("vision" in item_category or "Vision" in source):
        boost += 0.45
    elif intent == "labs" and ("lab" in item_category or "Labs" in source):
        boost += 0.45
    elif intent == "honours" and ("honour" in item_category or "Honours" in source):
        boost += 0.45
    elif intent in ["mtech", "m.tech"] and ("m tech" in source.lower() or str(item_year).lower() == "mtech"):
        boost += 0.45
    elif intent == "syllabus":
        if item_category == "syllabus" or "syllabus" in source.lower() or "curriculum" in source.lower():
            boost += 0.40
        elif item_category == "timetable":
            boost -= 0.15

    # Year match
    if year and item_year:
        if str(year).lower() == str(item_year).lower():
            boost += 0.35
    elif year and not item_year:
        # Check source string for year pattern
        yr_patterns = {
            "first": ["f.y", "first"],
            "second": ["s.y", "second"],
            "third": ["t.y", "third"],
            "final": ["final", "fourth"],
            "mtech": ["m tech", "mtech"]
        }
        if year in yr_patterns and any(p in source.lower() for p in yr_patterns[year]):
            boost += 0.35

    # Timetable Day match
    if target_day and item_day:
        if str(target_day).lower() == str(item_day).lower():
            boost += 0.20

    return min(1.0, boost)


# ============================================================
# LAZY RETRIEVER MANAGER
# ============================================================

class RetrieverManager:
    """Manages lazy-loading of FAISS index, metadata, and embedding model."""

    def __init__(self):
        self._index = None
        self._metadata = None
        self._model = None

    def initialize(self):
        """Loads vector index and metadata with proper validation."""
        if not INDEX_FILE.exists():
            raise FileNotFoundError(
                f"FAISS index file not found at: {INDEX_FILE}\n"
                "Please generate the index by running: python src/vector_store.py"
            )
        if not METADATA_FILE.exists():
            raise FileNotFoundError(
                f"Metadata file not found at: {METADATA_FILE}\n"
                "Please generate the metadata by running: python src/vector_store.py"
            )

        if self._index is None:
            self._index = faiss.read_index(str(INDEX_FILE))
        if self._metadata is None:
            with open(METADATA_FILE, "rb") as f:
                self._metadata = pickle.load(f)
        if self._model is None:
            self._model = get_embedding_model()

        return self._index, self._metadata, self._model

    @property
    def index(self):
        if self._index is None:
            self.initialize()
        return self._index

    @property
    def metadata(self):
        if self._metadata is None:
            self.initialize()
        return self._metadata

    @property
    def model(self):
        if self._model is None:
            self.initialize()
        return self._model


# Global singleton manager
retriever_manager = RetrieverManager()


# ============================================================
# MAIN SEARCH PIPELINE
# ============================================================

def search_documents(query, top_k=TOP_K):
    """
    Domain-specific hybrid retrieval for the CSE Department:
    1. Multilingual intent classification (English/Marathi/Hindi)
    2. Academic year detection (FY, SY, TY, Final, M.Tech)
    3. Day & 'today' timetable detection with dynamic calendar resolution
    4. Dense semantic embedding search using FAISS
    5. Keyword matching (Devanagari-safe)
    6. Metadata boosting (category, year, timetable day)
    7. Mathematically sound score aggregation
    8. Context de-duplication
    """
    if not query or not query.strip():
        return []

    q_clean = normalize_text(query)
    if len(q_clean) < 2:
        return []

    # Ensure resources are loaded
    index, metadata_list, model = retriever_manager.initialize()

    # Step 1: Query analysis
    intent = detect_intent(query)
    year = detect_year(query)
    target_day, is_today = detect_day(query)

    # Step 2: Query expansion
    variants = expand_query(query, intent, year, target_day=target_day, is_today=is_today)

    # Step 3: Embed search variants
    variant_embeddings = model.encode(
        variants,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    # Average variants and re-normalize
    query_vector = np.mean(variant_embeddings, axis=0)
    norm = np.linalg.norm(query_vector)
    if norm > 0:
        query_vector = query_vector / norm
    query_vector = query_vector.reshape(1, -1)

    # Step 4: Hybrid candidate pooling (Dense FAISS + Intent/Keyword coverage)
    candidate_k = min(
        max(top_k * 12, 60),
        index.ntotal
    )
    raw_scores, indices = index.search(query_vector, candidate_k)

    candidate_indices_set = set(indices[0])
    candidate_pairs = list(zip(raw_scores[0], indices[0]))

    # If intent or specific terms match high-priority document categories, ensure those chunks are pooled
    if intent in ["courses", "hod", "faculty", "labs", "vision", "mission", "timetable"]:
        for idx, item in enumerate(metadata_list):
            if idx not in candidate_indices_set:
                item_cat = get_category(item)
                if item_cat == intent or (intent == "courses" and "Courses" in get_source(item)):
                    try:
                        vec = index.reconstruct(int(idx))
                        v_score = float(np.dot(query_vector[0], vec))
                        candidate_pairs.append((v_score, idx))
                        candidate_indices_set.add(idx)
                    except Exception:
                        pass

    # Step 5: Hybrid scoring
    candidates = []
    for vector_score, idx in candidate_pairs:
        if idx < 0 or idx >= len(metadata_list):
            continue

        item = metadata_list[idx]
        source = get_source(item)
        doc_type = get_type(item)

        # 1. Semantic score: Inner Product on normalized vectors is cosine similarity in [-1, 1]
        # Map to [0, 1] via max(0.0, score)
        semantic_score = max(0.0, min(1.0, float(vector_score)))

        # 2. Keyword score in [0, 1]
        keyword_score = get_keyword_score(query, item, intent, year, target_day=target_day)

        # 3. Metadata boost in [0, 1]
        meta_boost = get_metadata_boost(item, intent, year, target_day=target_day)

        # Final balanced hybrid score
        final_score = (
            0.50 * semantic_score +
            0.30 * keyword_score +
            0.20 * meta_boost
        )

        candidates.append({
            "index": int(idx),
            "vector_score": float(vector_score),
            "semantic_score": semantic_score,
            "keyword_score": keyword_score,
            "meta_boost": meta_boost,
            "score": final_score,
            "content": item.get("content", ""),
            "metadata": get_metadata(item),
            "source": source,
            "type": doc_type,
            "page": get_page(item),
            "sheet": get_sheet(item),
            "location": get_location(item),
            "category": get_category(item),
            "year": get_year(item),
            "day": get_day(item)
        })

    # Step 6: Filter out-of-domain noise and rerank
    MIN_RELEVANCE_THRESHOLD = 0.22
    candidates = [c for c in candidates if c["score"] >= MIN_RELEVANCE_THRESHOLD]
    candidates.sort(key=lambda x: x["score"], reverse=True)

    results = []
    seen_snippets = set()
    source_chunk_counts = Counter()

    # Determine max chunks per source based on intent (syllabus and timetables benefit from up to 3 chunks)
    max_per_source = 3 if intent in ["syllabus", "timetable"] else 2

    for cand in candidates:
        snippet_key = normalize_text(cand["content"][:150])
        if snippet_key in seen_snippets:
            continue
        seen_snippets.add(snippet_key)

        src = cand["source"]
        if source_chunk_counts[src] >= max_per_source:
            continue
        source_chunk_counts[src] += 1

        results.append(cand)
        if len(results) >= top_k:
            break

    return results


def retrieve_context(query, top_k=TOP_K):
    """API function to retrieve top-k context passages for question answering."""
    return search_documents(query, top_k=top_k)


# ============================================================
# CLI INTERACTION
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🎓 CSE COLLEGE AI ASSISTANT RETRIEVER")
    print("="*60)
    print("Type a question (English / मराठी / हिंदी) or 'exit' to quit.\n")

    while True:
        try:
            user_input = input("\n❓ Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Exiting...")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("👋 Exiting...")
            break

        res = search_documents(user_input, top_k=5)
        print(f"\nRetrieved {len(res)} results:")
        for i, r in enumerate(res, 1):
            print(f"\n[{i}] Score: {r['score']:.3f} | Sem: {r['semantic_score']:.3f} | Kw: {r['keyword_score']:.3f} | Meta: {r['meta_boost']:.3f}")
            print(f"    Source: {r['source']} ({r['location']})")
            print(f"    Snippet: {r['content'][:180]}...")