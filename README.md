# 🤖 College AI Assistant (CSE Department)

### Domain-Specific RAG Academic Assistant for Computer Science & Engineering
**Government College of Engineering, Chhatrapati Sambhajinagar (Aurangabad)**

An AI-powered academic assistant built with a **Retrieval-Augmented Generation (RAG)** architecture to provide reliable, source-grounded answers strictly from official CSE department documents.

---

## 🌟 Key Features

- 🏛️ **Domain-Specific**: Exclusively scoped for the Computer Science & Engineering (CSE) Department.
- 🔍 **Hybrid Retrieval Engine**: Combines dense vector semantic similarity (`FAISS` + `paraphrase-multilingual-MiniLM-L12-v2`), BM25-inspired keyword matching, and structured metadata/source boosting.
- 🗣️ **Multilingual Intelligence**: Full query understanding for **English**, **Marathi** (मराठी - Devanagari & Latin transliterations), and **Hindi** (हिंदी). Preserves Devanagari Unicode during normalization without loss.
- 📅 **Intelligent Timetable Reasoning**: Day-by-day timetable parser for Second Year (3rd Sem), Third Year (5th Sem), and Final Year (7th Sem). Supports dynamic calendar resolution for queries like *"What is today's timetable?"*.
- 🛡️ **Anti-Hallucination Guardrails**: Strict context boundary prompts. If information is absent from official documents, the assistant responds: *"I could not find this information in the official CSE documents."*
- 📚 **Page & Sheet Citations**: Every response includes exact source document citations with Page number (PDF) or Sheet name (Excel).
- ⚙️ **Multi-Provider Architecture**: Native support for **Google Gemini**, **OpenAI**, and a **Local Grounded Mock Engine** that works out-of-the-box without requiring API keys.

---

## 🧠 System Architecture

```text
                        USER QUERY
          (English / मराठी / हिंदी / "Today's Timetable")
                            │
                            ▼
                  ┌───────────────────┐
                  │  Query Analyzer   │ (Intent + Academic Year + Day)
                  └─────────┬─────────┘
                            │
                            ▼
                  ┌───────────────────┐
                  │ Query Enhancement │ (Multilingual Synonyms & Canonical Terms)
                  └─────────┬─────────┘
                            │
                            ▼
                  ┌───────────────────┐
                  │Dense & Kw Pooling │ (FAISS IndexFlatIP + Domain Candidates)
                  └─────────┬─────────┘
                            │
                            ▼
                  ┌───────────────────┐
                  │  Hybrid Ranking   │ (0.50 Sem + 0.30 Kw + 0.20 Meta)
                  └─────────┬─────────┘
                            │
                            ▼
                  ┌───────────────────┐
                  │ Context Assembly  │ (Deduplication + Source/Location Badges)
                  └─────────┬─────────┘
                            │
                            ▼
                  ┌───────────────────┐
                  │  Grounded LLM     │ (Gemini / OpenAI / Local Mock Engine)
                  └─────────┬─────────┘
                            │
                            ▼
                     FINAL ANSWER
                            │
                            ▼
                 📚 SOURCE & PAGE / SHEET
```

---

## 📂 Project Structure

```
College-AI-Assistant/
├── .env.example              # Environment variables template
├── .gitignore                # Git ignore for venv, .env, and caches
├── requirements.txt          # Modernized dependencies (clean UTF-8)
├── README.md                 # Complete documentation
├── app.py                    # Production Streamlit Web Application
├── vectorstore/
│   ├── app.py                # Backward-compatibility runner
│   ├── index.faiss           # Persisted FAISS vector index (1012 vectors)
│   └── metadata.pkl          # Enriched chunk metadata
├── documents/
│   └── CSE/                  # Official departmental documents (PDFs & Excel)
│       ├── Faculty data.pdf
│       ├── Courses.pdf
│       ├── Vision mission.pdf
│       ├── Labs.pdf
│       ├── About Dept.pdf
│       ├── CSE _ Honours NEP Curriculum.pdf
│       ├── F.Y.B.Tech__CSE_Syllabus_w.e.f._A.Y._2023-2024_Updated-1 (1).pdf
│       ├── S.Y.B.Tech__CSE_Syllabus_w.e.f._A.Y._2024-2025_Updated.pdf
│       ├── TY B.Tech.CSE)NEP Curriculum &Structure.pdf
│       ├── Final Year Y.B.Tech__CSE_Syllabus_NEW CBCS.pdf
│       ├── M TECH CSE Updated Syllabus.pdf
│       └── Revised CSE Odd sem 26-27 TT + Honors (4) (2).xlsx
└── src/
    ├── __init__.py           # Package marker
    ├── config.py             # Centralized paths and environment config
    ├── pdf_reader.py         # Robust PDF extractor with error handling
    ├── excel_reader.py       # Multi-tier structured timetable extractor
    ├── document_processor.py # Unicode cleaner (\u200b) & metadata enricher
    ├── chunker.py            # Overlapping chunker with metadata propagation
    ├── vector_store.py       # FAISS index builder & verification
    ├── retriever.py          # Multilingual hybrid search & date-aware logic
    ├── chatbot.py            # Multi-provider LLM integration & Mock engine
    ├── test_retriever.py     # 20-point automated test suite
    └── evaluate.py           # Quantitative evaluation (Hit@K & MRR)
```

---

## 🚀 Setup & Installation

### 1. Prerequisites
- Python **3.10 to 3.12** is recommended.

### 2. Clone Repository & Install Dependencies
```bash
git clone https://github.com/shubhammadane/College-AI-Assistant.git
cd College-AI-Assistant

pip install -r requirements.txt
```

### 3. Environment Configuration (Optional)
If you wish to use Google Gemini or OpenAI instead of the built-in Mock engine:
```bash
copy .env.example .env
```
Edit `.env`:
```ini
LLM_PROVIDER=gemini        # "gemini", "openai", or "mock"
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-1.5-flash
MOCK_MODE=false
```

---

## 💻 How to Run

### 1. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 2. Run the 20-Point Automated Test Suite
```bash
python -m src.test_retriever
```

### 3. Run the Quantitative Retrieval Evaluation
```bash
python -m src.evaluate
```

### 4. Interactive CLI Chatbot
```bash
python -m src.chatbot
```

### 5. Rebuild the Vector Store (if documents change)
```bash
python -m src.vector_store
```

---

## 📊 Evaluation & Verification Results

Evaluated across a benchmark dataset of 20 representative CSE academic queries:

| Metric | Measured Score | Status |
| :--- | :--- | :--- |
| **Hit@1** | **95.0%** (19/20) | ✅ Optimal |
| **Hit@3** | **100.0%** (20/20) | ✅ Perfect |
| **Hit@5** | **100.0%** (20/20) | ✅ Perfect |
| **MRR (Mean Reciprocal Rank)** | **0.967** | ✅ Exceptional |
| **20-Point Automated Test Suite** | **100.0%** (20/20 Passed) | ✅ Verified |

---

## 💬 Example Queries

### English
- *"Who is the HOD of the CSE Department?"*
- *"What is today's timetable for CSE?"*
- *"Show me the Second Year (SY) CSE syllabus subjects."*
- *"What are the laboratories available in the CSE department?"*
- *"What courses are offered and what is their intake capacity?"*

### Marathi (मराठी)
- *"CSE विभागाचे HOD कोण आहेत?"* (Devanagari)
- *"CSE cha HOD kon aahe?"* (Transliteration)
- *"SY CSE cha syllabus dakhav."*
- *"आजचे CSE चे वेळापत्रक काय आहे?"*

### Hindi (हिंदी)
- *"CSE department ke HOD kaun hain?"*
- *"CSE me kaun kaun se laboratories uplabdh hain?"*
- *"Second year syllabus ke subjects kya hain?"*

---

## 🔒 Security & Best Practices

- **Zero API Key Leakage**: Keys are exclusively loaded via `python-dotenv` from `.env` (ignored in `.gitignore`).
- **Safe Serialization**: Pickle metadata is loaded strictly from local project paths with internal schema validation.
- **Windows Portability**: Uses `pathlib.Path` anchored to `PROJECT_ROOT`, preventing CWD dependency issues.
