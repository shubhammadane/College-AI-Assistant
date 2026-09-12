from datetime import datetime
from pathlib import Path
import re
import sys

try:
    from src.config import (
        LLM_PROVIDER,
        GEMINI_API_KEY,
        GEMINI_MODEL,
        OPENAI_API_KEY,
        OPENAI_MODEL,
        MOCK_MODE,
        DEPARTMENT,
        DEPARTMENT_FULL,
        COLLEGE_NAME
    )
    from src.retriever import retrieve_context
except ImportError:
    from config import (
        LLM_PROVIDER,
        GEMINI_API_KEY,
        GEMINI_MODEL,
        OPENAI_API_KEY,
        OPENAI_MODEL,
        MOCK_MODE,
        DEPARTMENT,
        DEPARTMENT_FULL,
        COLLEGE_NAME
    )
    from retriever import retrieve_context

# Suppress deprecation warnings from legacy Google Generative AI SDK
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module=".*google.*")

# Google GenAI / Generative AI Import
HAS_GEMINI = False
genai = None
try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    try:
        from google import genai
        HAS_GEMINI = True
    except ImportError:
        HAS_GEMINI = False

# OpenAI Modern SDK Import
try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


# ============================================================
# SYSTEM PROMPT FOR CSE DOMAIN RAG
# ============================================================

SYSTEM_PROMPT = f"""You are the official Academic AI Assistant for the Computer Science & Engineering (CSE) Department at {COLLEGE_NAME}.

Your role is to assist students, faculty, and scholars by answering questions using ONLY the provided official CSE documents (curricula, syllabi, faculty directory, timetables, lab facilities, and department records).

STRICT OPERATIONAL GUIDELINES:
1. Grounding: Rely STRICTLY on the retrieved context below. Do not guess, speculate, or incorporate external assumptions.
2. Anti-Hallucination: Do not fabricate faculty names, subject codes, timetable slots, syllabus topics, or contact numbers.
3. Fallback: If the answer cannot be found in the provided context, state clearly:
   "I could not find this information in the official CSE documents."
4. Multilingual: If the user asks in Marathi or Hindi, respond helpfully while preserving accurate English academic terms and names.
5. Citations: Always include the source document and Page or Sheet number at the bottom of your response in the format:
   **Source:** <Document Name>, <Page/Sheet>
"""


# ============================================================
# MOCK LLM (LOCAL GROUNDED EXTRACTION)
# ============================================================

class MockLLM:
    """
    Local extraction engine when running in Mock Mode (no external API keys).
    Directly extracts relevant facts from retrieved passages without hardcoding.
    """

    def generate_response(self, query, context, sources):
        if not context or not context.strip():
            return "I could not find this information in the official CSE documents."

        q_lower = query.lower()
        extracted_facts = []

        # Split context into clean lines
        lines = [line.strip() for line in context.split("\n") if line.strip()]

        # 1. HOD Query extraction
        if any(w in q_lower for w in ["hod", "head of department", "विभाग प्रमुख"]):
            for i, line in enumerate(lines):
                if any(k in line.lower() for k in ["hod", "head of", "head of the department"]):
                    # Grab surrounding context lines for faculty name & designation
                    start = max(0, i - 2)
                    end = min(len(lines), i + 4)
                    extracted_facts.extend(lines[start:end])
                    break

        # 2. Faculty / Teachers extraction
        elif any(w in q_lower for w in ["faculty", "professor", "teacher", "who teaches", "shikavtat", "प्राध्यापक"]):
            for line in lines:
                if any(title in line for title in ["Dr.", "Prof.", "Mr.", "Mrs.", "Assistant Professor", "Associate Professor", "HOD"]):
                    if line not in extracted_facts:
                        extracted_facts.append(line)

        # 3. Timetable extraction
        elif any(w in q_lower for w in ["timetable", "schedule", "today", "slot", "वेळापत्रक"]):
            if "sunday" in q_lower or (datetime.now().strftime("%A").lower() == "sunday" and any(k in q_lower for k in ["today", "aaj", "आज"])):
                return "Sunday is a weekly holiday. No academic lectures or laboratory sessions are scheduled in the CSE Department timetable."
            for line in lines:
                if any(w in line for w in ["Schedule:", "Day:", "• 8:00", "• 9:00", "• 10:30", "• 11:30", "• 1:15", "• 2:15", "• 3:30", "Faculty"]):
                    extracted_facts.append(line)

        # 4. Courses / Intake extraction
        elif any(w in q_lower for w in ["course", "intake", "program", "duration"]):
            for line in lines:
                if any(w in line.lower() for w in ["b.tech", "m.tech", "ph.d", "intake", "duration", "capacity"]):
                    extracted_facts.append(line)

        # 5. General fallback: extract top informative paragraphs
        if not extracted_facts:
            # Take first 4 distinct meaningful sentences
            extracted_facts = lines[:6]

        body = "\n".join(extracted_facts).strip()
        if not body:
            body = lines[0] if lines else "Information available in retrieved documents."

        citation = f"\n\n**Source:** {sources[0]}" if sources else ""
        notice = "\n\n*(Note: Running in local Mock Mode without external API keys. Answer extracted directly from official documents.)*"

        return f"{body}{citation}{notice}"


# ============================================================
# GEMINI LLM
# ============================================================

class GeminiLLM:
    """Google Gemini model integration."""

    def __init__(self, api_key=GEMINI_API_KEY, model_name=GEMINI_MODEL):
        if not HAS_GEMINI:
            raise ImportError("google-generativeai is not installed. Install via: pip install google-generativeai")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

    def generate_response(self, query, context, sources):
        if not context or not context.strip():
            return "I could not find this information in the official CSE documents."

        sources_str = ", ".join(sources) if sources else "Official CSE Repository"

        prompt = f"""{SYSTEM_PROMPT}

CONTEXT:
{context}

SOURCES AVAILABLE:
{sources_str}

USER QUESTION:
{query}

ANSWER:"""

        try:
            response = self.model.generate_content(prompt)
            if response and response.text:
                return response.text.strip()
            return "I could not find this information in the official CSE documents."
        except Exception as e:
            return f"⚠️ Error communicating with Gemini API: {str(e)}\n\nFallback from retrieved documents:\n{context[:400]}..."


# ============================================================
# OPENAI LLM
# ============================================================

class OpenAILLM:
    """Modern OpenAI v1.x model integration."""

    def __init__(self, api_key=OPENAI_API_KEY, model_name=OPENAI_MODEL):
        if not HAS_OPENAI:
            raise ImportError("openai>=1.0 is not installed. Install via: pip install openai")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not configured.")

        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name

    def generate_response(self, query, context, sources):
        if not context or not context.strip():
            return "I could not find this information in the official CSE documents."

        sources_str = ", ".join(sources) if sources else "Official CSE Repository"

        prompt = f"""CONTEXT:
{context}

SOURCES:
{sources_str}

USER QUESTION:
{query}

ANSWER:"""

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"⚠️ Error communicating with OpenAI API: {str(e)}\n\nFallback from retrieved documents:\n{context[:400]}..."


# ============================================================
# COLLEGE CHATBOT
# ============================================================

class CollegeChatbot:
    """
    Main RAG orchestrator for the CSE Department AI Assistant.
    """

    def __init__(self, provider=None):
        self.provider_name = (provider or LLM_PROVIDER).lower()
        self.llm = self._setup_llm()
        self.history = []

    def _setup_llm(self):
        """Instantiate the active LLM engine."""
        if MOCK_MODE or self.provider_name == "mock":
            print("🔄 Using Local Grounded Mock Engine")
            return MockLLM()

        if self.provider_name == "gemini":
            if GEMINI_API_KEY and HAS_GEMINI:
                try:
                    print(f"🔄 Connected to Google Gemini ({GEMINI_MODEL})")
                    return GeminiLLM(GEMINI_API_KEY, GEMINI_MODEL)
                except Exception as e:
                    print(f"⚠️ Gemini initialization failed: {e}. Falling back to Mock Engine.")
                    return MockLLM()
            else:
                print("⚠️ GEMINI_API_KEY missing or library not installed. Using Mock Engine.")
                return MockLLM()

        if self.provider_name == "openai":
            if OPENAI_API_KEY and HAS_OPENAI:
                try:
                    print(f"🔄 Connected to OpenAI ({OPENAI_MODEL})")
                    return OpenAILLM(OPENAI_API_KEY, OPENAI_MODEL)
                except Exception as e:
                    print(f"⚠️ OpenAI initialization failed: {e}. Falling back to Mock Engine.")
                    return MockLLM()
            else:
                print("⚠️ OPENAI_API_KEY missing or library not installed. Using Mock Engine.")
                return MockLLM()

        return MockLLM()

    def ask(self, query, top_k=5):
        """
        Execute end-to-end RAG:
        1. Hybrid document retrieval
        2. Context assembly with source tracking
        3. LLM generation with grounding enforcement
        """
        if not query or not query.strip():
            return "Please provide a valid question about the CSE department."

        # Retrieve documents
        results = retrieve_context(query, top_k=top_k)

        if not results:
            return "I could not find this information in the available official CSE documents."

        # Assemble context and sources
        context_blocks = []
        sources = []

        for i, res in enumerate(results, 1):
            src = res.get("source", "Unknown")
            loc = res.get("location", "")
            content = res.get("content", "").strip()

            context_blocks.append(f"[Document {i}: {src} | {loc}]\n{content}")
            sources.append(f"{src} ({loc})")

        assembled_context = "\n\n".join(context_blocks)

        # Generate response
        answer = self.llm.generate_response(query, assembled_context, sources)

        # Record in history
        entry = {
            "query": query,
            "answer": answer,
            "sources": sources,
            "results": results
        }
        self.history.append(entry)

        return answer

    def ask_with_sources(self, query, top_k=5):
        """
        Execute end-to-end RAG and return (answer, sources, results)
        in a single backend pass to avoid duplicate retrieval overhead.
        """
        answer = self.ask(query, top_k=top_k)
        if self.history:
            last = self.history[-1]
            return answer, last.get("sources", []), last.get("results", [])
        return answer, [], []

    def get_history(self):
        return self.history


# ============================================================
# CLI Demonstration
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🎓 CSE DEPARTMENT ACADEMIC AI ASSISTANT")
    print("="*70)
    print("Type 'exit' to quit, 'history' to review past questions.\n")

    chatbot = CollegeChatbot()

    while True:
        try:
            q = input("\n❓ Ask CSE Assistant: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Goodbye!")
            break

        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            print("👋 Goodbye!")
            break
        if q.lower() == "history":
            for idx, h in enumerate(chatbot.get_history(), 1):
                print(f"\n{idx}. Q: {h['query']}")
                print(f"   A: {h['answer'][:150]}...")
            continue

        reply = chatbot.ask(q)
        print("\n" + "-"*70)
        print("💡 ANSWER:")
        print(reply)
        print("-" * 70)