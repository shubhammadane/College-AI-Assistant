#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Quantitative Retrieval Evaluation Suite for College AI Assistant.
Measures:
- Hit@1
- Hit@3
- Hit@5
- Mean Reciprocal Rank (MRR)
across benchmark queries covering all CSE academic domains.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.retriever import search_documents

# Benchmark evaluation dataset
BENCHMARK_QUERIES = [
    {
        "query": "Who is the HOD of Computer Science and Engineering?",
        "expected_source": "Faculty data.pdf",
        "domain": "HOD"
    },
    {
        "query": "CSE cha HOD kon aahe?",
        "expected_source": "Faculty data.pdf",
        "domain": "HOD (Marathi Latin)"
    },
    {
        "query": "CSE विभागाचे HOD कोण आहेत?",
        "expected_source": "Faculty data.pdf",
        "domain": "HOD (Marathi Devanagari)"
    },
    {
        "query": "Who are the professors and faculty members in CSE?",
        "expected_source": "Faculty data.pdf",
        "domain": "Faculty"
    },
    {
        "query": "What academic programs and courses are offered by the CSE department?",
        "expected_source": "Courses.pdf",
        "domain": "Courses"
    },
    {
        "query": "What is the intake capacity for B.Tech and M.Tech in CSE?",
        "expected_source": "Courses.pdf",
        "domain": "Courses / Intake"
    },
    {
        "query": "What is the vision of the CSE Department?",
        "expected_source": "Vision mission.pdf",
        "domain": "Vision"
    },
    {
        "query": "What is the mission of the CSE department?",
        "expected_source": "Vision mission.pdf",
        "domain": "Mission"
    },
    {
        "query": "What computer laboratories and facilities are available in CSE?",
        "expected_source": "Labs.pdf",
        "domain": "Labs"
    },
    {
        "query": "First Year FY B.Tech CSE syllabus and subjects",
        "expected_source": "F.Y.B.Tech",
        "domain": "FY Syllabus"
    },
    {
        "query": "Show Second Year SY B.Tech CSE syllabus",
        "expected_source": "S.Y.B.Tech",
        "domain": "SY Syllabus"
    },
    {
        "query": "SY CSE cha syllabus dakhav",
        "expected_source": "S.Y.B.Tech",
        "domain": "SY Syllabus (Marathi Latin)"
    },
    {
        "query": "SY CSE चा अभ्यासक्रम दाखवा",
        "expected_source": "S.Y.B.Tech",
        "domain": "SY Syllabus (Marathi Devanagari)"
    },
    {
        "query": "Third Year TY B.Tech CSE syllabus curriculum structure",
        "expected_source": "TY B.Tech",
        "domain": "TY Syllabus"
    },
    {
        "query": "Final Year 4th year B.Tech CSE syllabus",
        "expected_source": "Final Year",
        "domain": "Final Year Syllabus"
    },
    {
        "query": "M.Tech CSE updated syllabus curriculum",
        "expected_source": "M TECH CSE",
        "domain": "M.Tech Syllabus"
    },
    {
        "query": "What are the courses under CSE Honours curriculum NEP?",
        "expected_source": "Honours",
        "domain": "Honours"
    },
    {
        "query": "What is the CSE timetable schedule for Monday?",
        "expected_source": ".xlsx",
        "domain": "Timetable (Monday)"
    },
    {
        "query": "CSE timetable for Second Year",
        "expected_source": ".xlsx",
        "domain": "Timetable (SY)"
    },
    {
        "query": "When was the CSE department established and what is its history?",
        "expected_source": "About Dept.pdf",
        "domain": "Department"
    }
]


def run_evaluation():
    print("\n" + "="*80)
    print("📊 COLLEGE AI ASSISTANT - RETRIEVAL EVALUATION (HIT@K & MRR)")
    print("="*80 + "\n")

    total_queries = len(BENCHMARK_QUERIES)
    hit_1 = 0
    hit_3 = 0
    hit_5 = 0
    reciprocal_ranks = []

    print(f"{'#':<3} {'Query Domain':<28} {'Rank':<6} {'RR':<6} {'Top Retrieved Source'}")
    print("-" * 80)

    for i, item in enumerate(BENCHMARK_QUERIES, 1):
        query = item["query"]
        expected = item["expected_source"].lower()
        domain = item["domain"]

        results = search_documents(query, top_k=5)

        rank_found = None
        for rank, res in enumerate(results, 1):
            src = res.get("source", "").lower()
            if expected in src:
                rank_found = rank
                break

        top_src = results[0]["source"] if results else "None"

        if rank_found == 1:
            hit_1 += 1
            hit_3 += 1
            hit_5 += 1
            rr = 1.0
        elif rank_found and rank_found <= 3:
            hit_3 += 1
            hit_5 += 1
            rr = 1.0 / rank_found
        elif rank_found and rank_found <= 5:
            hit_5 += 1
            rr = 1.0 / rank_found
        else:
            rr = 0.0

        reciprocal_ranks.append(rr)
        rank_str = str(rank_found) if rank_found else "Miss"
        print(f"{i:<3} {domain:<28} {rank_str:<6} {rr:<6.2f} {top_src[:34]}")

    mrr = sum(reciprocal_ranks) / total_queries if total_queries else 0.0

    print("\n" + "="*80)
    print("EVALUATION METRICS REPORT")
    print("="*80)
    print(f"Total Benchmark Queries: {total_queries}")
    print(f"Hit@1:  {hit_1}/{total_queries} ({hit_1/total_queries*100:.1f}%)")
    print(f"Hit@3:  {hit_3}/{total_queries} ({hit_3/total_queries*100:.1f}%)")
    print(f"Hit@5:  {hit_5}/{total_queries} ({hit_5/total_queries*100:.1f}%)")
    print(f"MRR:    {mrr:.3f}")
    print("="*80 + "\n")

    return {
        "total": total_queries,
        "hit@1": hit_1 / total_queries,
        "hit@3": hit_3 / total_queries,
        "hit@5": hit_5 / total_queries,
        "mrr": mrr
    }


if __name__ == "__main__":
    run_evaluation()
