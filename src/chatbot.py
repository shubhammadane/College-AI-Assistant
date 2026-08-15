from pathlib import Path
import sys

# Add src to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from retriever import retrieve_context

# Try to import Google Gemini
try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False
    print("⚠️ Google Generative AI not installed. Run: pip install google-generativeai")

# Try to import OpenAI
try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


# ============================================================
# CONFIGURATION
# ============================================================

class Config:
    """Configuration for the chatbot."""
    
    # Choose your LLM: "gemini" or "openai" or "mock"
    LLM_PROVIDER = "mock"  # Change to "gemini" or "openai" when you have API keys
    
    # Gemini Configuration
    GEMINI_API_KEY = ""  # Add your API key here
    GEMINI_MODEL = "gemini-1.5-flash"
    
    # OpenAI Configuration
    OPENAI_API_KEY = ""  # Add your API key here
    OPENAI_MODEL = "gpt-3.5-turbo"
    
    # Mock mode - for testing without API keys
    MOCK_MODE = True  # Set to True if no API keys


# ============================================================
# MOCK LLM - For testing without API keys
# ============================================================

class MockLLM:
    """Mock LLM for testing without API keys."""
    
    def generate_response(self, query, context, sources):
        """Generate a mock response based on context."""
        
        # Look for HOD in context
        if "hod" in query.lower() or "head of department" in query.lower():
            # Try to find HOD information
            lines = context.split('\n')
            for i, line in enumerate(lines):
                if "hod" in line.lower() or "head of" in line.lower():
                    # Get the line and the one before it (for name)
                    name_line = lines[i-1] if i > 0 else line
                    if "Dr." in name_line or "Prof." in name_line:
                        # Extract name
                        import re
                        name_match = re.search(r'(Dr\.|Prof\.)\s+[A-Za-z\.\s]+', name_line)
                        if name_match:
                            name = name_match.group().strip()
                            return f"The HOD of the CSE Department is **{name}**."
            
            # Fallback: look for Dr. Vikul J. Pawar specifically
            if "Vikul" in context or "Pawar" in context:
                return "The HOD of the CSE Department is **Dr. Vikul J. Pawar**."
            
            return "I found the faculty information but could not identify the HOD specifically. Please check the Faculty data.pdf document."
        
        # For other queries, provide a generic response
        return f"""Based on the retrieved documents:

{context[:500]}...

**Sources:** {', '.join(sources[:3])}

*Note: This is a mock response. Please configure an actual LLM for better results.*"""


# ============================================================
# GEMINI LLM
# ============================================================

class GeminiLLM:
    """Google Gemini LLM wrapper."""
    
    def __init__(self, api_key, model="gemini-1.5-flash"):
        if not HAS_GEMINI:
            raise ImportError("Please install google-generativeai: pip install google-generativeai")
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model)
    
    def generate_response(self, query, context, sources):
        """Generate response using Gemini."""
        
        prompt = f"""You are a helpful College AI Assistant for the CSE Department.

Answer the following question based ONLY on the provided context.

QUESTION:
{query}

CONTEXT:
{context}

SOURCES:
{', '.join(sources)}

INSTRUCTIONS:
1. Answer ONLY from the context provided above.
2. If the answer is not in the context, say: "I could not find this information in the available college documents."
3. Be precise and direct.
4. Include the source at the end of your answer.

ANSWER:"""
        
        response = self.model.generate_content(prompt)
        return response.text.strip()


# ============================================================
# OPENAI LLM
# ============================================================

class OpenAILLM:
    """OpenAI LLM wrapper."""
    
    def __init__(self, api_key, model="gpt-3.5-turbo"):
        if not HAS_OPENAI:
            raise ImportError("Please install openai: pip install openai")
        
        openai.api_key = api_key
        self.model = model
    
    def generate_response(self, query, context, sources):
        """Generate response using OpenAI."""
        
        prompt = f"""You are a helpful College AI Assistant for the CSE Department.

Answer the following question based ONLY on the provided context.

QUESTION:
{query}

CONTEXT:
{context}

SOURCES:
{', '.join(sources)}

INSTRUCTIONS:
1. Answer ONLY from the context provided above.
2. If the answer is not in the context, say: "I could not find this information in the available college documents."
3. Be precise and direct.
4. Include the source at the end of your answer.

ANSWER:"""
        
        response = openai.ChatCompletion.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers based on provided context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )
        
        return response.choices[0].message.content.strip()


# ============================================================
# CHATBOT
# ============================================================

class CollegeChatbot:
    """Main chatbot class."""
    
    def __init__(self):
        """Initialize the chatbot with configured LLM."""
        self.llm = self._setup_llm()
        self.history = []
    
    def _setup_llm(self):
        """Setup the LLM based on configuration."""
        
        if Config.MOCK_MODE:
            print("🔄 Using MOCK LLM (no API key required)")
            return MockLLM()
        
        if Config.LLM_PROVIDER == "gemini" and Config.GEMINI_API_KEY:
            print("🔄 Using Google Gemini")
            return GeminiLLM(Config.GEMINI_API_KEY, Config.GEMINI_MODEL)
        
        if Config.LLM_PROVIDER == "openai" and Config.OPENAI_API_KEY:
            print("🔄 Using OpenAI")
            return OpenAILLM(Config.OPENAI_API_KEY, Config.OPENAI_MODEL)
        
        print("⚠️ No valid API key found. Using MOCK LLM.")
        return MockLLM()
    
    def ask(self, query, top_k=5):
        """Ask a question and get an answer."""
        
        print("\n" + "="*70)
        print("🤖 COLLEGE AI ASSISTANT")
        print("="*70)
        
        # Retrieve relevant documents
        results = retrieve_context(query, top_k=top_k)
        
        if not results:
            return "I could not find any relevant information in the available college documents."
        
        # Build context from results
        context_parts = []
        sources = []
        
        for i, result in enumerate(results, 1):
            content = result.get("content", "")
            source = result.get("source", "Unknown")
            location = result.get("location", "")
            
            context_parts.append(f"[Source {i}: {source} - {location}]\n{content}")
            sources.append(f"{source} ({location})")
        
        context = "\n\n".join(context_parts)
        
        # Generate answer using LLM
        answer = self.llm.generate_response(query, context, sources)
        
        # Add source information if not already included
        if "Source:" not in answer and sources:
            answer += f"\n\n**Source:** {sources[0]}"
        
        # Store in history
        self.history.append({
            "query": query,
            "answer": answer,
            "sources": sources
        })
        
        return answer
    
    def get_history(self):
        """Get chat history."""
        return self.history


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🎓 COLLEGE AI ASSISTANT")
    print("="*70)
    print("Type 'exit' to stop.")
    print("Type 'history' to see chat history.")
    print("")
    
    chatbot = CollegeChatbot()
    
    while True:
        try:
            query = input("\n❓ Enter your question: ").strip()
        except KeyboardInterrupt:
            print("\n\n👋 Exiting...")
            break
        
        if query.lower() == "exit":
            print("\n👋 Exiting...")
            break
        
        if query.lower() == "history":
            print("\n📜 CHAT HISTORY:")
            for i, entry in enumerate(chatbot.get_history(), 1):
                print(f"\n{i}. {entry['query']}")
                print(f"   {entry['answer'][:200]}...")
            continue
        
        if not query:
            print("⚠️ Please enter a question.")
            continue
        
        # Get answer
        answer = chatbot.ask(query)
        
        print("\n" + "="*70)
        print("📝 ANSWER")
        print("="*70)
        print(answer)