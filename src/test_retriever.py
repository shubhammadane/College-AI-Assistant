#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Test suite for the College AI Assistant Retriever.
Tests retrieval accuracy for all major query types.
"""

import sys
from pathlib import Path

# Add project root to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.retriever import search_documents, detect_intent, detect_year


def run_test(query, expected_source, test_name=None):
    """Run a single test case."""
    print("\n" + "="*70)
    print(f"TEST: {test_name or query}")
    print("="*70)
    
    results = search_documents(query, top_k=5)
    
    if not results:
        print(f"❌ FAIL: No results for '{query}'")
        return False
    
    top_result = results[0]
    top_source = top_result.get("source", "Unknown")
    
    # Check if expected source is in top results
    found = False
    for i, result in enumerate(results, 1):
        if expected_source.lower() in result.get("source", "").lower():
            found = True
            print(f"✅ PASS: Expected source found at rank {i}")
            print(f"   Source: {result['source']}")
            print(f"   Location: {result['location']}")
            break
    
    if not found:
        print(f"❌ FAIL: Expected source '{expected_source}' not found")
        print(f"   Top source: {top_source}")
        print(f"   All results:")
        for i, result in enumerate(results, 1):
            print(f"   {i}. {result.get('source', 'Unknown')}")
    
    return found


def run_all_tests():
    """Run all test cases."""
    print("="*70)
    print("COLLEGE AI ASSISTANT - RETRIEVER TESTS")
    print("="*70)
    
    tests = [
        ("Who is the HOD of CSE?", "Faculty data.pdf", "HOD Query"),
        ("Who are the faculty members in CSE?", "Faculty data.pdf", "Faculty Query"),
        ("What courses are offered by CSE?", "Courses.pdf", "Courses Query"),
        ("What programs are offered by the CSE department?", "Courses.pdf", "Programs Query"),
        ("What is the vision of CSE?", "Vision mission.pdf", "Vision Query"),
        ("What is the mission of CSE?", "Vision mission.pdf", "Mission Query"),
        ("What laboratories are available in CSE?", "Labs.pdf", "Labs Query"),
        ("CSE 2nd year syllabus", "S.Y.B.Tech", "Second Year Syllabus"),
        ("CSE 3rd year syllabus", "TY B.Tech", "Third Year Syllabus"),
        ("CSE final year syllabus", "Final Year", "Final Year Syllabus"),
        ("M.Tech CSE syllabus", "M TECH CSE", "M.Tech Syllabus"),
        ("Honours CSE subjects", "Honours", "Honours Query"),
        ("CSE timetable", ".xlsx", "Timetable Query"),
        ("Who teaches Machine Learning?", "Faculty data", "Faculty by Subject"),
    ]
    
    passed = 0
    failed = 0
    
    for query, expected, name in tests:
        if run_test(query, expected, name):
            passed += 1
        else:
            failed += 1
    
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"✅ Passed: {passed}")
    print(f"❌ Failed: {failed}")
    print(f"📊 Total: {passed + failed}")
    print(f"🎯 Accuracy: {passed/(passed+failed)*100:.1f}%")


def test_intent_detection():
    """Test the intent detection system."""
    print("\n" + "="*70)
    print("INTENT DETECTION TESTS")
    print("="*70)
    
    test_cases = [
        ("Who is the HOD?", "hod"),
        ("Who is Head of Department?", "hod"),
        ("Faculty members in CSE", "faculty"),
        ("What courses are offered?", "courses"),
        ("Vision of CSE", "vision"),
        ("Mission of CSE", "mission"),
        ("CSE timetable", "timetable"),
        ("CSE labs", "labs"),
        ("Second year syllabus", "syllabus"),
        ("M.Tech curriculum", "mtech"),
        ("Honours subjects", "honours"),
    ]
    
    passed = 0
    for query, expected in test_cases:
        result = detect_intent(query)
        status = "✅" if result == expected else "❌"
        print(f"{status} '{query}' → {result} (expected: {expected})")
        if result == expected:
            passed += 1
    
    print(f"\nIntent detection accuracy: {passed}/{len(test_cases)}")


def test_year_detection():
    """Test the year detection system."""
    print("\n" + "="*70)
    print("YEAR DETECTION TESTS")
    print("="*70)
    
    test_cases = [
        ("2nd year", "second"),
        ("second year", "second"),
        ("SY", "second"),
        ("3rd year", "third"),
        ("third year", "third"),
        ("TY", "third"),
        ("final year", "final"),
        ("4th year", "final"),
        ("M.Tech", "mtech"),
        ("First year", "first"),
        ("1st year", "first"),
    ]
    
    passed = 0
    for query, expected in test_cases:
        result = detect_year(query)
        status = "✅" if result == expected else "❌"
        print(f"{status} '{query}' → {result} (expected: {expected})")
        if result == expected:
            passed += 1
    
    print(f"\nYear detection accuracy: {passed}/{len(test_cases)}")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("COLLEGE AI ASSISTANT - TEST SUITE")
    print("="*70)
    
    # Run intent and year detection tests
    test_intent_detection()
    test_year_detection()
    
    # Run retrieval tests
    run_all_tests()
    
    print("\n" + "="*70)
    print("✅ ALL TESTS COMPLETE")
    print("="*70)