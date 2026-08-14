import streamlit as st

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="College AI Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# Custom CSS
# --------------------------------------------------

st.markdown("""
<style>

    /* Main background */
    .stApp {
        background-color: #f7f8fc;
    }

    /* Header */
    .main-header {
        padding: 20px 10px;
        border-bottom: 1px solid #e5e7eb;
        margin-bottom: 20px;
    }

    .main-title {
        font-size: 28px;
        font-weight: 700;
        margin: 0;
    }

    .subtitle {
        color: #6b7280;
        margin-top: 5px;
        font-size: 14px;
    }

    /* Welcome card */
    .welcome-card {
        background: white;
        padding: 35px;
        border-radius: 18px;
        border: 1px solid #e5e7eb;
        text-align: center;
        margin-top: 40px;
    }

    .welcome-icon {
        font-size: 50px;
    }

    .welcome-title {
        font-size: 25px;
        font-weight: 700;
        margin-top: 10px;
    }

    .welcome-text {
        color: #6b7280;
        font-size: 15px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
    }

    .sidebar-title {
        font-size: 20px;
        font-weight: 700;
    }

    .status {
        color: #16a34a;
        font-size: 13px;
    }

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        '<div class="sidebar-title">🎓 College AI</div>',
        unsafe_allow_html=True
    )

    st.markdown("")

    if st.button("＋ New Chat", use_container_width=True):
        st.session_state.messages = []

    st.markdown("### 💬 Recent Chats")

    st.button("📅 CSE Timetable", use_container_width=True)
    st.button("📝 Exam Information", use_container_width=True)
    st.button("👨‍🏫 Faculty Information", use_container_width=True)

    st.markdown("---")

    st.markdown("### 📂 Documents")

    st.write("CSE Department")
    st.caption("Documents will appear here")

    st.markdown("---")

    st.markdown("### ⚙️ Settings")

    language = st.selectbox(
        "Language",
        ["Auto Detect", "English", "मराठी", "हिंदी"]
    )

# --------------------------------------------------
# Main Header
# --------------------------------------------------

st.markdown("""
<div class="main-header">

    <div class="main-title">
        🎓 College AI Assistant
    </div>

    <div class="subtitle">
        Ask questions about your college documents
        • English • मराठी • हिंदी
    </div>

</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Session State
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------------------------
# Welcome Screen
# --------------------------------------------------

if len(st.session_state.messages) == 0:

    st.markdown("""
    <div class="welcome-card">

        <div class="welcome-icon">🎓</div>

        <div class="welcome-title">
            Welcome to College AI Assistant
        </div>

        <div class="welcome-text">
            Ask about timetable, faculty, syllabus, notices,
            examinations and other college information.
        </div>

    </div>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# Display Messages
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --------------------------------------------------
# Chat Input
# --------------------------------------------------

question = st.chat_input(
    "Ask anything... / काहीही विचारा... / कुछ भी पूछें..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Temporary response
    response = """
    🤖 **College AI Assistant**

    Your question has been received.

    🔄 RAG and document intelligence will be connected in the next step.
    """

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    with st.chat_message("assistant"):
        st.markdown(response)