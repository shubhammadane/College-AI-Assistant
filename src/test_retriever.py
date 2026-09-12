#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Comprehensive automated test suite for the College AI Assistant (CSE Department).
Validates all 20 core requirements:
1. HOD query
2. Faculty query
3. Course query
4. FY syllabus query
5. SY syllabus query
6. TY syllabus query
7. Final year syllabus query
8. M.Tech query
9. Honours query
10. Lab query
11. Timetable query
12. Marathi query
13. Hindi query
14. English query
15. Empty query
16. Unknown query
17. Missing context query
18. Source/page tracking
19. FAISS load
20. Metadata consistency
"""

import sys
from pathlib import Path

# Add project root and src directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.retriever import (
    search_documents,
    detect_intent,
    detect_year,
    detect_day,
    retriever_manager
)
from src.chatbot import CollegeChatbot
from src.config import INDEX_FILE, METADATA_FILE


def check_test(test_id, name, condition, details=""):
    """Format and print test result."""
    status = "✅ PASS" if condition else "❌ FAIL"
    print(f"[{test_id:02d}] {status}: {name}")
    if details:
        print(f"     Details: {details}")
    return condition


def run_all_tests():
    print("\n" + "="*75)
    print("🎓 COLLEGE AI ASSISTANT (CSE DEPARTMENT) - 20 CORE TESTS")
    print("="*75 + "\n")

    results = []

    # -------------------------------------------------------------
    # Test 19: FAISS Index Load Test
    # -------------------------------------------------------------
    try:
        index, meta, model = retriever_manager.initialize()
        t19_pass = index is not None and index.ntotal > 0
        details = f"Loaded {index.ntotal} vectors of dimension {index.d}"
    except Exception as e:
        t19_pass = False
        details = str(e)
    results.append(check_test(19, "FAISS Index Load Test", t19_pass, details))

    # -------------------------------------------------------------
    # Test 20: Metadata Consistency Test
    # -------------------------------------------------------------
    try:
        t20_pass = len(meta) == index.ntotal and len(meta) > 0
        details = f"Index count: {index.ntotal} | Metadata count: {len(meta)}"
        # Verify required metadata fields exist on samples
        sample = meta[0]["metadata"]
        required_fields = ["source", "category", "type"]
        has_fields = all(k in sample for k in required_fields)
        t20_pass = t20_pass and has_fields
        details += f" | Sample keys: {list(sample.keys())[:5]}"
    except Exception as e:
        t20_pass = False
        details = str(e)
    results.append(check_test(20, "Metadata Consistency Test", t20_pass, details))

    # -------------------------------------------------------------
    # Helper to check if source in top-k
    # -------------------------------------------------------------
    def verify_retrieval(query, expected_substring, top_k=5):
        res = search_documents(query, top_k=top_k)
        if not res:
            return False, "No results returned"
        for rank, r in enumerate(res, 1):
            src = r.get("source", "").lower()
            if expected_substring.lower() in src:
                return True, f"Found '{r['source']}' at rank {rank} ({r.get('location')})"
        return False, f"Expected '{expected_substring}' not in top-{top_k} (Top: '{res[0]['source']}')"

    # -------------------------------------------------------------
    # Test 01: HOD Query
    # -------------------------------------------------------------
    passed, det = verify_retrieval("Who is the HOD of the CSE Department?", "Faculty data")
    results.append(check_test(1, "HOD Query Test", passed, det))

    # -------------------------------------------------------------
    # Test 02: Faculty Query
    # -------------------------------------------------------------
    passed, det = verify_retrieval("List teaching faculty members in CSE department", "Faculty data")
    results.append(check_test(2, "Faculty Query Test", passed, det))

    # -------------------------------------------------------------
    # Test 03: Course Query
    # -------------------------------------------------------------
    passed, det = verify_retrieval("What courses and degree programs are offered by CSE?", "Courses.pdf")
    results.append(check_test(3, "Course Query Test", passed, det))

    # -------------------------------------------------------------
    # Test 04: FY Syllabus Query
    # -------------------------------------------------------------
    passed, det = verify_retrieval("Show First Year FY B.Tech CSE syllabus", "F.Y.B.Tech")
    results.append(check_test(4, "First Year (FY) Syllabus Query Test", passed, det))

    # -------------------------------------------------------------
    # Test 05: SY Syllabus Query
    # -------------------------------------------------------------
    passed, det = verify_retrieval("Show Second Year SY B.Tech CSE syllabus subjects", "S.Y.B.Tech")
    results.append(check_test(5, "Second Year (SY) Syllabus Query Test", passed, det))

    # -------------------------------------------------------------
    # Test 06: TY Syllabus Query
    # -------------------------------------------------------------
    passed, det = verify_retrieval("Third Year TY B.Tech CSE curriculum and syllabus", "TY B.Tech")
    results.append(check_test(6, "Third Year (TY) Syllabus Query Test", passed, det))

    # -------------------------------------------------------------
    # Test 07: Final Year Syllabus Query
    # -------------------------------------------------------------
    passed, det = verify_retrieval("Final Year B.Tech CSE syllabus structure", "Final Year")
    results.append(check_test(7, "Final Year Syllabus Query Test", passed, det))

    # -------------------------------------------------------------
    # Test 08: M.Tech Query
    # -------------------------------------------------------------
    passed, det = verify_retrieval("Show M.Tech CSE updated syllabus curriculum", "M TECH CSE")
    results.append(check_test(8, "M.Tech Query Test", passed, det))

    # -------------------------------------------------------------
    # Test 09: Honours Query
    # -------------------------------------------------------------
    passed, det = verify_retrieval("What are the subjects for CSE Honours NEP curriculum?", "Honours")
    results.append(check_test(9, "Honours Query Test", passed, det))

    # -------------------------------------------------------------
    # Test 10: Lab Query
    # -------------------------------------------------------------
    passed, det = verify_retrieval("What laboratory facilities are available in CSE?", "Labs.pdf")
    results.append(check_test(10, "Lab Facilities Query Test", passed, det))

    # -------------------------------------------------------------
    # Test 11: Timetable Query
    # -------------------------------------------------------------
    passed, det = verify_retrieval("What is the CSE timetable schedule for Monday?", ".xlsx")
    results.append(check_test(11, "Timetable Query Test", passed, det))

    # -------------------------------------------------------------
    # Test 12: Marathi Query (Transliterated & Devanagari)
    # -------------------------------------------------------------
    passed1, det1 = verify_retrieval("CSE cha HOD kon aahe?", "Faculty data")
    passed2, det2 = verify_retrieval("CSE विभागाचे HOD कोण आहेत?", "Faculty data")
    results.append(check_test(12, "Marathi Query Test (Latin + Devanagari)", passed1 and passed2, f"{det1} | {det2}"))

    # -------------------------------------------------------------
    # Test 13: Hindi Query
    # -------------------------------------------------------------
    passed, det = verify_retrieval("CSE department ke HOD kaun hain?", "Faculty data")
    results.append(check_test(13, "Hindi Query Test", passed, det))

    # -------------------------------------------------------------
    # Test 14: English Query
    # -------------------------------------------------------------
    passed, det = verify_retrieval("What is the vision of the CSE Department?", "Vision mission")
    results.append(check_test(14, "English Query Test", passed, det))

    # -------------------------------------------------------------
    # Test 15: Empty Query
    # -------------------------------------------------------------
    empty_res = search_documents("", top_k=5)
    t15_pass = len(empty_res) == 0
    results.append(check_test(15, "Empty Query Handling Test", t15_pass, "Empty string returned 0 results"))

    # -------------------------------------------------------------
    # Test 16: Unknown / Out-of-Domain Query
    # -------------------------------------------------------------
    bot = CollegeChatbot(provider="mock")
    resp_unknown = bot.ask("How to bake a chocolate cake at home?")
    t16_pass = "I could not find" in resp_unknown or "cake" not in resp_unknown.lower()
    results.append(check_test(16, "Unknown/Out-of-Domain Query Guardrail Test", t16_pass, f"Response: {resp_unknown[:90]}..."))

    # -------------------------------------------------------------
    # Test 17: Missing Context Query Fallback
    # -------------------------------------------------------------
    resp_missing = bot.llm.generate_response("Quantum teleportation syllabus", "", [])
    t17_pass = "could not find this information" in resp_missing.lower()
    results.append(check_test(17, "Missing Context Fallback Test", t17_pass, f"Fallback output: '{resp_missing}'"))

    # -------------------------------------------------------------
    # Test 18: Source / Page Tracking Test
    # -------------------------------------------------------------
    sample_res = search_documents("Who is the HOD?", top_k=1)
    if sample_res:
        top_item = sample_res[0]
        has_src = bool(top_item.get("source"))
        has_loc = top_item.get("location") not in ["", "Unknown", None]
        has_page_or_sheet = (top_item.get("page") != "N/A") or (top_item.get("sheet") != "N/A")
        t18_pass = has_src and (has_loc or has_page_or_sheet)
        det = f"Source: {top_item.get('source')} | Location: {top_item.get('location')} | Page: {top_item.get('page')}"
    else:
        t18_pass = False
        det = "No sample result returned"
    results.append(check_test(18, "Source & Page/Sheet Tracking Test", t18_pass, det))

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------
    passed_count = sum(1 for r in results if r)
    total_count = len(results)
    percentage = (passed_count / total_count) * 100

    print("\n" + "="*75)
    print("TEST EXECUTION SUMMARY")
    print("="*75)
    print(f"Total Tests:   {total_count}")
    print(f"Passed:        {passed_count}")
    print(f"Failed:        {total_count - passed_count}")
    print(f"Success Rate:  {percentage:.1f}%")
    print("="*75 + "\n")

    return passed_count == total_count


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)