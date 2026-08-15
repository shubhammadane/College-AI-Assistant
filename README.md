# 🤖 College AI Assistant

### Intelligent RAG-Based Academic Assistant for Computer Science & Engineering

An AI-powered **College Assistant** designed to provide accurate, document-grounded answers from official academic resources such as:

- 📚 Course Curricula
- 📖 University/Institute Syllabi
- 👨‍🏫 Faculty Information
- 🏫 Department Information
- 🎓 Honours Curriculum
- 🕐 Class Timetables
- 🧪 Laboratory Information
- 🎓 B.Tech / M.Tech / Ph.D. Academic Information

The system uses **Retrieval-Augmented Generation (RAG)** to search the college's official documents before generating an answer.

---

## 🌟 Project Overview

Students often need information from multiple academic documents.

For example:

> "Who is the HOD of CSE?"

> "What courses are offered by CSE?"

> "Show me the CSE 2nd year syllabus."

> "What are the Honours CSE subjects?"

> "What is today's CSE timetable?"

Instead of manually searching through dozens of PDFs and Excel files, the **College AI Assistant** provides a single intelligent interface for accessing this information.

---

# 🎯 Objectives

The main objectives of this project are:

1. Provide a centralized academic information system.
2. Search multiple PDF and Excel documents.
3. Retrieve relevant information using semantic search.
4. Reduce manual document searching.
5. Provide source-based answers.
6. Support multilingual academic queries.
7. Improve retrieval accuracy using metadata, keyword matching and semantic similarity.
8. Provide an extensible architecture for future AI features.

---

# 🧠 Core Technology

The project follows a **Retrieval-Augmented Generation (RAG)** architecture.

```text
                    USER QUERY
                        │
                        ▼
              ┌───────────────────┐
              │   Query Analyzer  │
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Query Enhancement │
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Semantic Search   │
              │   Embeddings      │
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │   FAISS Index     │
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Metadata Filtering│
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Context Selection │
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │   LLM / Generator │
              └─────────┬─────────┘
                        │
                        ▼
                 FINAL ANSWER
                        │
                        ▼
              📚 SOURCE / PAGE
