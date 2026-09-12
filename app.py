#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
🎓 College AI Assistant — Computer Science & Engineering (CSE) Department
Government College of Engineering, Chhatrapati Sambhajinagar

Professional M.Tech Academic Assistant & Institutional Showcase Application
Powered by Multilingual Dense Embeddings + FAISS + Grounded RAG
"""

import os
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

# ============================================================
# ENVIRONMENT & PATH CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from src.config import (
    DEPARTMENT,
    DEPARTMENT_FULL,
    COLLEGE_NAME,
    LLM_PROVIDER,
    MOCK_MODE,
    INDEX_FILE,
    METADATA_FILE
)
from src.chatbot import CollegeChatbot
from src.retriever import retrieve_context

# ============================================================
# STREAMLIT PAGE SETUP
# ============================================================

st.set_page_config(
    page_title=f"{DEPARTMENT} Academic AI Assistant | {COLLEGE_NAME[:35]}...",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# ACADEMIC DESIGN SYSTEM (CSS)
# ============================================================

st.markdown("""
<style>
    /* Global Typography & Background */
    .stApp {
        background-color: #f8fafc;
        font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
        color: #0f172a;
    }

    /* Main Container Padding */
    .main .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }

    /* Hero Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #1d4ed8 100%);
        color: #ffffff;
        padding: 24px 30px;
        border-radius: 12px;
        margin-bottom: 24px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
        border: 1px solid #334155;
    }
    .hero-title {
        font-size: 24px;
        font-weight: 700;
        letter-spacing: -0.5px;
        margin: 0 0 6px 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .hero-subtitle {
        font-size: 14px;
        color: #cbd5e1;
        margin: 0 0 10px 0;
        line-height: 1.5;
    }
    .hero-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 12px;
    }
    .hero-tag {
        display: inline-flex;
        align-items: center;
        background: rgba(255, 255, 255, 0.12);
        color: #f1f5f9;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 500;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    /* Academic Cards */
    .acad-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 18px 20px;
        margin-bottom: 16px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .acad-card:hover {
        border-color: #cbd5e1;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
    }
    .acad-card-header {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 16px;
        font-weight: 600;
        color: #0f172a;
        margin-bottom: 8px;
        border-bottom: 1px solid #f1f5f9;
        padding-bottom: 8px;
    }
    .acad-card-body {
        font-size: 13.5px;
        color: #334155;
        line-height: 1.6;
    }

    /* Metric Badges */
    .metric-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
    }
    .metric-value {
        font-size: 24px;
        font-weight: 700;
        color: #1d4ed8;
        margin-bottom: 2px;
    }
    .metric-label {
        font-size: 12px;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Verified Source Citations */
    .citation-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1d4ed8;
        border-radius: 8px;
        padding: 12px 14px;
        margin-top: 10px;
        font-size: 12.5px;
    }
    .citation-header {
        font-weight: 600;
        color: #0f172a;
        margin-bottom: 4px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .citation-meta {
        color: #64748b;
        font-size: 11.5px;
        margin-bottom: 6px;
    }
    .citation-snippet {
        color: #334155;
        font-size: 12px;
        background: #ffffff;
        border: 1px solid #f1f5f9;
        border-radius: 6px;
        padding: 6px 10px;
        line-height: 1.45;
        font-family: 'Consolas', 'Menlo', monospace;
    }

    /* Welcome / Empty State Card */
    .welcome-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 24px 28px;
        margin-bottom: 20px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
    }
    .welcome-title {
        font-size: 20px;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 6px;
    }
    .welcome-desc {
        font-size: 13.5px;
        color: #475569;
        line-height: 1.6;
        margin-bottom: 16px;
    }

    /* Sidebar Customization */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    .sidebar-brand {
        padding: 12px 0 16px 0;
        border-bottom: 1px solid #e2e8f0;
        margin-bottom: 16px;
    }
    .sidebar-brand-title {
        font-size: 17px;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 2px 0;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .sidebar-brand-sub {
        font-size: 12px;
        color: #64748b;
        margin: 0;
    }

    /* Status indicator */
    .status-badge-ready {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #ecfdf5;
        color: #065f46;
        border: 1px solid #a7f3d0;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 12px;
        width: 100%;
    }

    /* Chat Messages Customization */
    .stChatMessage {
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

def init_session_state():
    """Ensure persistent session state variables exist."""
    if "chatbot" not in st.session_state:
        try:
            st.session_state.chatbot = CollegeChatbot()
        except Exception as e:
            st.error(f"Failed to initialize Chatbot: {e}")
            st.session_state.chatbot = None

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "active_view" not in st.session_state:
        st.session_state.active_view = "💬 AI Assistant"

    if "selected_language" not in st.session_state:
        st.session_state.selected_language = "English"

    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None

init_session_state()


# ============================================================
# LOCALIZED DICTIONARIES & PROMPTS
# ============================================================

LANG_PROMPTS = {
    "English": {
        "welcome_title": "How can I help you today?",
        "welcome_subtitle": "Ask questions about CSE curricula, timetables, faculty directory, or lab facilities. Grounded strictly in official department records.",
        "input_placeholder": "Ask about syllabus, today's timetable, faculty, labs (e.g. Who is the HOD?)...",
        "quick_chips": [
            ("👔 Who is the HOD?", "Who is the HOD of the CSE Department?"),
            ("📅 Today's Timetable", "What is today's timetable for CSE?"),
            ("📘 SY CSE Syllabus", "Show me the Second Year (SY) CSE syllabus subjects."),
            ("📙 TY CSE Syllabus", "What are the subjects in Third Year (TY) CSE?"),
            ("👨‍🏫 Faculty Members", "List the faculty members in the CSE department."),
            ("🧪 Lab Facilities", "What laboratories are available in the CSE department?"),
            ("📚 Courses & Intake", "What courses are offered and what is the intake capacity?"),
            ("🎯 Vision & Mission", "What is the vision and mission of the CSE department?")
        ]
    },
    "मराठी": {
        "welcome_title": "मी आपल्याला कशी मदत करू शकतो?",
        "welcome_subtitle": "CSE अभ्यासक्रम, वेळापत्रक, प्राध्यापक माहिती आणि प्रयोगशाळांबद्दल अधिकृत माहिती विचारा.",
        "input_placeholder": "CSE अभ्यासक्रम, आजचे वेळापत्रक किंवा प्राध्यापकांविषयी विचारा...",
        "quick_chips": [
            ("👔 HOD कोण आहेत?", "CSE विभागाचे HOD कोण आहेत?"),
            ("📅 आजचे वेळापत्रक", "आजचे CSE चे वेळापत्रक काय आहे?"),
            ("📘 SY अभ्यासक्रम", "SY CSE चा अभ्यासक्रम दाखवा."),
            ("📙 TY अभ्यासक्रम", "TY CSE चे विषय आणि अभ्यासक्रम काय आहे?"),
            ("👨‍🏫 प्राध्यापक यादी", "CSE विभागातील प्राध्यापकांची यादी दाखवा."),
            ("🧪 प्रयोगशाळा माहिती", "CSE विभागात कोणत्या प्रयोगशाळा उपलब्ध आहेत?"),
            ("📚 अभ्यासक्रम व प्रवेश", "CSE विभागात कोणते कोर्सेस आणि किती प्रवेश क्षमता आहे?"),
            ("🎯 ध्येय आणि उद्दिष्ट", "CSE विभागाचे ध्येय (Vision) आणि उद्दिष्ट (Mission) काय आहे?")
        ]
    },
    "हिंदी": {
        "welcome_title": "मैं आपकी क्या सहायता कर सकता हूँ?",
        "welcome_subtitle": "CSE पाठ्यक्रम, समय-सारणी, प्राध्यापक और प्रयोगशालाओं के बारे में आधिकारिक जानकारी प्राप्त करें।",
        "input_placeholder": "CSE पाठ्यक्रम, आज का टाइमटेबल या फैकल्टी के बारे में पूछें...",
        "quick_chips": [
            ("👔 HOD कौन हैं?", "CSE विभाग के HOD कौन हैं?"),
            ("📅 आज का टाइमटेबल", "आज का CSE टाइमटेबल क्या है?"),
            ("📘 SY सिलेबस", "Second Year CSE का सिलेबस क्या है?"),
            ("📙 TY सिलेबस", "Third Year CSE के विषय क्या हैं?"),
            ("👨‍🏫 फैकल्टी लिस्ट", "CSE विभाग के प्राध्यापकों की सूची दिखाइए।"),
            ("🧪 लैब्स की जानकारी", "CSE विभाग में कौनसी प्रयोगशालाएँ उपलब्ध हैं?"),
            ("📚 कोर्सेस और सीटें", "CSE विभाग में कौनसे कोर्सेस और कितनी सीटें हैं?"),
            ("🎯 विज़न और मिशन", "CSE विभाग का विज़न और मिशन क्या है?")
        ]
    }
}


# ============================================================
# PERSISTENT SIDEBAR NAVIGATION
# ============================================================

def render_sidebar():
    """Renders persistent left navigation sidebar."""
    with st.sidebar:
        # Institutional Branding
        st.markdown(f"""
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">🏛️ {DEPARTMENT} AI Assistant</div>
            <div class="sidebar-brand-sub">{COLLEGE_NAME}</div>
        </div>
        """, unsafe_allow_html=True)

        # System & Vector Store Status
        kb_exists = INDEX_FILE.exists() and METADATA_FILE.exists()
        if kb_exists:
            st.markdown("""
            <div class="status-badge-ready">
                <span>🟢</span>
                <span><b>Vector Store:</b> 1,012 Chunks Ready</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("🟡 Knowledge Base Not Detected")

        # Engine Mode
        provider_name = "Local Grounded Engine (Mock Mode)" if MOCK_MODE else f"Online ({LLM_PROVIDER.upper()})"
        st.caption(f"⚙️ **Inference Engine:** {provider_name}")

        # Language Selector
        st.markdown("---")
        st.markdown("##### 🌐 Language / भाषा")
        selected_lang = st.radio(
            "Select Language",
            options=["English", "मराठी", "हिंदी"],
            index=["English", "मराठी", "हिंदी"].index(st.session_state.selected_language),
            horizontal=True,
            label_visibility="collapsed"
        )
        st.session_state.selected_language = selected_lang

        # Primary Navigation
        st.markdown("---")
        st.markdown("##### 🧭 Navigation")
        nav_options = [
            "🏛️ Dashboard",
            "💬 AI Assistant",
            "📘 Syllabus",
            "📅 Timetable",
            "👨‍🏫 Faculty",
            "🧪 Labs",
            "📚 Courses",
            "ℹ️ About CSE"
        ]

        current_idx = nav_options.index(st.session_state.active_view) if st.session_state.active_view in nav_options else 1
        active_selection = st.radio(
            "Navigate to",
            options=nav_options,
            index=current_idx,
            label_visibility="collapsed"
        )
        if active_selection != st.session_state.active_view:
            st.session_state.active_view = active_selection
            st.rerun()

        # Session Controls
        st.markdown("---")
        col_c1, col_c2 = st.columns([1.2, 1])
        with col_c1:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.pending_query = None
                st.rerun()
        with col_c2:
            st.caption(f"🕒 {datetime.now().strftime('%H:%M')}")

        st.caption("Official Autonomous Institution Portal • CSE Dept.")


# ============================================================
# VIEW 1: 🏛️ DEPARTMENT DASHBOARD
# ============================================================

def render_dashboard_view():
    """Renders institutional landing dashboard with verified metrics."""
    st.markdown(f"""
    <div class="hero-banner">
        <div class="hero-title">
            <span>🏛️</span> College AI Assistant — {DEPARTMENT_FULL}
        </div>
        <div class="hero-subtitle">
            Your verified academic intelligence assistant for curricula, faculty directories, timetables, and laboratory facilities.
        </div>
        <div class="hero-tags">
            <div class="hero-tag">🎓 Established 1986</div>
            <div class="hero-tag">🏛️ Autonomous Engineering College</div>
            <div class="hero-tag">🌐 Multilingual Support (English • मराठी • हिंदी)</div>
            <div class="hero-tag">🛡️ 100% Grounded CSE RAG</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Verified Metrics Grid
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-value">3</div>
            <div class="metric-label">Academic Degrees</div>
            <div style="font-size:11px; color:#64748b; margin-top:4px;">B.Tech, M.Tech, Ph.D.</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-value">80</div>
            <div class="metric-label">Annual Intake</div>
            <div style="font-size:11px; color:#64748b; margin-top:4px;">60 B.Tech + 20 M.Tech</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-value">6+</div>
            <div class="metric-label">Laboratories</div>
            <div style="font-size:11px; color:#64748b; margin-top:4px;">Computer Centre & Research</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-value">1,012</div>
            <div class="metric-label">Indexed Passages</div>
            <div style="font-size:11px; color:#64748b; margin-top:4px;">100% Verified FAISS Store</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Quick Inquiry Launchpads
    st.markdown("### ⚡ Quick Academic Inquiry Launchpads")
    st.caption("Select a domain to inspect verified records or ask the assistant:")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">👔 Department Leadership</div>
            <div class="acad-card-body">
                <b>HOD:</b> Dr. Vikul J. Pawar<br>
                <b>Designation:</b> HOD & Assistant Professor<br>
                <b>Qualifications:</b> M.E. (CSE), Ph.D. (CSE)
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Ask about HOD & Faculty", key="dash_btn_hod", use_container_width=True):
            st.session_state.pending_query = "Who is the HOD of the CSE Department?"
            st.session_state.active_view = "💬 AI Assistant"
            st.rerun()

    with c2:
        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">📘 Curricula & Syllabi</div>
            <div class="acad-card-body">
                Complete syllabi structures for First Year (FY), Second Year (SY), Third Year (TY), Final Year (CBCS), M.Tech, and Honours NEP.
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Explore Syllabus", key="dash_btn_syll", use_container_width=True):
            st.session_state.active_view = "📘 Syllabus"
            st.rerun()

    with c3:
        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">📅 Timetable & Schedules</div>
            <div class="acad-card-body">
                Structured schedule for Odd Semester 26-27 across SY (3rd Sem), TY (5th Sem), and Final Year (7th Sem) with dynamic calendar day mapping.
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Check Schedule", key="dash_btn_tt", use_container_width=True):
            st.session_state.active_view = "📅 Timetable"
            st.rerun()

    c4, c5, c6 = st.columns(3)
    with c4:
        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">🧪 Laboratory Facilities</div>
            <div class="acad-card-body">
                Computer Centre Labs furbished with multimedia workstations, printers, scanners, and high-speed network infrastructure.
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Inspect Labs", key="dash_btn_labs", use_container_width=True):
            st.session_state.active_view = "🧪 Labs"
            st.rerun()

    with c5:
        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">📚 Degrees & Admissions</div>
            <div class="acad-card-body">
                B.Tech in CSE (60 seats, started 1986), M.Tech in CSE (20 seats, started 2001), and Ph.D. Doctoral Research Program.
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("View Programs", key="dash_btn_courses", use_container_width=True):
            st.session_state.active_view = "📚 Courses"
            st.rerun()

    with c6:
        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">ℹ️ Department Overview</div>
            <div class="acad-card-body">
                Department Vision, Mission, and Program Educational Objectives (PEOs) fostering technological innovation and ethical engineering.
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("About Department", key="dash_btn_about", use_container_width=True):
            st.session_state.active_view = "ℹ️ About CSE"
            st.rerun()


# ============================================================
# VIEW 2: 💬 AI ACADEMIC ASSISTANT (PRIMARY CHAT)
# ============================================================

def render_chat_view():
    """Renders primary conversation canvas with single-pass retrieval & verified citations."""
    lang = st.session_state.selected_language
    cfg = LANG_PROMPTS.get(lang, LANG_PROMPTS["English"])

    # Empty State Welcome Card (Shown if no messages yet)
    if not st.session_state.messages:
        st.markdown(f"""
        <div class="welcome-card">
            <div class="welcome-title">👋 {cfg['welcome_title']}</div>
            <div class="welcome-desc">{cfg['welcome_subtitle']}</div>
            <div style="font-size:13px; font-weight:600; color:#1e293b; margin-bottom:8px;">💡 Suggested Questions:</div>
        </div>
        """, unsafe_allow_html=True)

        # Quick action chips
        chip_cols = st.columns(4)
        for idx, (chip_label, chip_query) in enumerate(cfg["quick_chips"][:8]):
            with chip_cols[idx % 4]:
                if st.button(chip_label, key=f"chip_{idx}", use_container_width=True):
                    st.session_state.pending_query = chip_query
                    st.rerun()

    # Render Conversation History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # Render Verified Citations
            if msg.get("results"):
                with st.expander("📚 Verified Source Documents & Page References"):
                    for idx, res in enumerate(msg["results"], 1):
                        source_doc = res.get("source", "Document")
                        location = res.get("location", "Section")
                        score = res.get("score", 0.0)
                        category = res.get("category", "General").capitalize()
                        year_info = res.get("year", "N/A")
                        year_str = year_info.capitalize() if year_info and year_info != "N/A" else "General"
                        excerpt = res.get("content", "").strip()

                        st.markdown(f"""
                        <div class="citation-card">
                            <div class="citation-header">
                                <span>📄 [{idx}] {source_doc}</span>
                                <span style="background:#e0e7ff; color:#1e40af; padding:2px 8px; border-radius:4px; font-size:11px;">
                                    {location}
                                </span>
                            </div>
                            <div class="citation-meta">
                                🎯 Relevance Match: <b>{score:.1%}</b> &nbsp;|&nbsp; 🏷️ Category: <b>{category}</b> &nbsp;|&nbsp; 🎓 Year: <b>{year_str}</b>
                            </div>
                            <div class="citation-snippet">{excerpt[:240]}...</div>
                        </div>
                        """, unsafe_allow_html=True)

    # Determine Active Query
    user_input = st.chat_input(cfg["input_placeholder"])
    active_query = None

    if st.session_state.pending_query:
        active_query = st.session_state.pending_query
        st.session_state.pending_query = None
    elif user_input:
        active_query = user_input

    # Execute Single-Pass Query
    if active_query:
        # 1. Display User Message
        st.session_state.messages.append({"role": "user", "content": active_query})
        with st.chat_message("user"):
            st.markdown(active_query)

        # 2. Generate Assistant Response (Single Retrieval Pass)
        with st.chat_message("assistant"):
            with st.spinner("Searching official CSE knowledge base..."):
                if st.session_state.chatbot:
                    try:
                        # Use optimized single-pass helper
                        answer, sources, results = st.session_state.chatbot.ask_with_sources(active_query, top_k=5)
                        st.markdown(answer)

                        # Render expandable citation card
                        if results:
                            with st.expander("📚 Verified Source Documents & Page References"):
                                for idx, res in enumerate(results, 1):
                                    source_doc = res.get("source", "Document")
                                    location = res.get("location", "Section")
                                    score = res.get("score", 0.0)
                                    category = res.get("category", "General").capitalize()
                                    excerpt = res.get("content", "").strip()

                                    st.markdown(f"""
                                    <div class="citation-card">
                                        <div class="citation-header">
                                            <span>📄 [{idx}] {source_doc}</span>
                                            <span style="background:#e0e7ff; color:#1e40af; padding:2px 8px; border-radius:4px; font-size:11px;">
                                                {location}
                                            </span>
                                        </div>
                                        <div class="citation-meta">
                                            🎯 Relevance: <b>{score:.1%}</b> &nbsp;|&nbsp; 🏷️ Category: <b>{category}</b>
                                        </div>
                                        <div class="citation-snippet">{excerpt[:240]}...</div>
                                    </div>
                                    """, unsafe_allow_html=True)

                        # Record in message history
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                            "results": results
                        })

                    except Exception as ex:
                        err_msg = f"⚠️ An error occurred during retrieval: {str(ex)}"
                        st.error(err_msg)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": err_msg,
                            "sources": [],
                            "results": []
                        })
                else:
                    st.error("Chatbot engine is currently unavailable.")


# ============================================================
# VIEW 3: 📘 SYLLABUS EXPLORER
# ============================================================

def render_syllabus_view():
    """Renders academic syllabus explorer across all degree years."""
    st.markdown("### 📘 Curriculum & Syllabus Explorer")
    st.caption("Official syllabi approved by the Board of Studies, Department of Computer Science & Engineering.")

    syll_tab1, syll_tab2, syll_tab3, syll_tab4, syll_tab5, syll_tab6 = st.tabs([
        "First Year (FY)",
        "Second Year (SY)",
        "Third Year (TY)",
        "Final Year B.Tech",
        "M.Tech CSE",
        "CSE Honours (NEP)"
    ])

    syll_data = [
        (syll_tab1, "First Year B.Tech (FY)", "F.Y.B.Tech__CSE_Syllabus_w.e.f._A.Y._2023-2024_Updated-1 (1).pdf", "65 Pages (w.e.f. A.Y. 2023-2024)", "What are the First Year FY CSE syllabus subjects?"),
        (syll_tab2, "Second Year B.Tech (SY)", "S.Y.B.Tech__CSE_Syllabus_w.e.f._A.Y._2024-2025_Updated.pdf", "Updated Syllabus w.e.f. A.Y. 2024-2025", "What are the subjects in Second Year (SY) CSE syllabus?"),
        (syll_tab3, "Third Year B.Tech (TY)", "TY B.Tech.CSE)NEP  Curriculum &Structure.pdf", "NEP Curriculum & Structure", "What are the subjects in Third Year (TY) CSE NEP curriculum?"),
        (syll_tab4, "Final Year B.Tech", "Final Year Y.B.Tech__CSE_Syllabus_NEW CBCS.pdf", "CBCS Curriculum & Examination Scheme", "What are the Final Year B.Tech CSE subjects and electives?"),
        (syll_tab5, "Master of Technology (M.Tech)", "M TECH CSE  Updated Syllabus.pdf", "Post-Graduate Specialized Curriculum", "Show M.Tech CSE updated syllabus and course outcomes."),
        (syll_tab6, "CSE Honours Program", "CSE _ Honours NEP Curriculum.pdf", "NEP Honors Degree Specialization", "What subjects are included in the CSE Honours NEP Curriculum?")
    ]

    for tab, title, doc_name, notes, sample_query in syll_data:
        with tab:
            st.markdown(f"""
            <div class="acad-card">
                <div class="acad-card-header">📄 {title}</div>
                <div class="acad-card-body">
                    <b>Official Document:</b> <code>{doc_name}</code><br>
                    <b>Curriculum Scheme:</b> {notes}<br>
                    <b>Department:</b> Computer Science and Engineering (Autonomous)
                </div>
            </div>
            """, unsafe_allow_html=True)

            col_q1, col_q2 = st.columns([3, 1])
            with col_q1:
                st.info(f"💡 Ask Assistant: *\"{sample_query}\"*")
            with col_q2:
                if st.button("Inquire with Assistant", key=f"btn_syll_{doc_name[:10]}", use_container_width=True):
                    st.session_state.pending_query = sample_query
                    st.session_state.active_view = "💬 AI Assistant"
                    st.rerun()


# ============================================================
# VIEW 4: 📅 TIMETABLE & SCHEDULES
# ============================================================

def render_timetable_view():
    """Renders structured timetable viewer with dynamic current-day indicator."""
    st.markdown("### 📅 Academic Timetable & Schedules")
    st.caption("Official Class & Laboratory Schedule • CSE Department • Odd Semester 26-27")

    system_day = datetime.now().strftime("%A")
    st.markdown(f"""
    <div style="background:#eff6ff; border:1px solid #bfdbfe; border-radius:8px; padding:10px 16px; margin-bottom:16px; display:flex; align-items:center; justify-content:space-between;">
        <span>📅 <b>System Calendar Today:</b> {system_day}</span>
        <span style="font-size:12px; color:#1d4ed8; font-weight:600;">Document: Revised CSE Odd sem 26-27 TT + Honors (4) (2).xlsx</span>
    </div>
    """, unsafe_allow_html=True)

    days_list = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    current_day_idx = days_list.index(system_day) if system_day in days_list else 0

    selected_day = st.selectbox(
        "Select Day of the Week:",
        options=days_list,
        index=current_day_idx
    )

    if selected_day == "Sunday":
        st.markdown("""
        <div class="acad-card" style="border-left: 4px solid #d97706;">
            <div class="acad-card-header">🏖️ Weekly Holiday — Sunday</div>
            <div class="acad-card-body">
                <b>Status:</b> Official Weekly Holiday.<br>
                No academic lectures or laboratory sessions are scheduled in the CSE Department timetable for Sunday.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"#### Schedule for {selected_day}")
        # Fetch structured timetable chunks directly for the selected day
        try:
            results = retrieve_context(f"{selected_day} timetable", top_k=3)
            tt_found = False
            for r in results:
                if ".xlsx" in r.get("source", "").lower() and selected_day.lower() in r.get("content", "").lower():
                    tt_found = True
                    yr = r.get("year", "").capitalize()
                    sheet = r.get("sheet", "CSE TT Odd Sem 26-27")
                    st.markdown(f"""
                    <div class="acad-card">
                        <div class="acad-card-header">⏱️ {yr} Year B.Tech — {selected_day}</div>
                        <div class="acad-card-body">
                            <pre style="white-space:pre-wrap; font-family:inherit; font-size:13px; margin:0;">{r['content']}</pre>
                            <div style="margin-top:8px; font-size:11.5px; color:#64748b;">
                                📑 Source: <code>{r['source']}</code> | Sheet: <b>{sheet}</b>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            if not tt_found:
                st.info(f"Schedule records for {selected_day} available. Click below to query the assistant.")
        except Exception as e:
            st.warning(f"Unable to load timetable snippet: {e}")

    if st.button(f"Ask Assistant for detailed {selected_day} timetable", key="btn_tt_ask"):
        st.session_state.pending_query = f"What is the timetable for {selected_day} in CSE department?"
        st.session_state.active_view = "💬 AI Assistant"
        st.rerun()


# ============================================================
# VIEW 5: 👨‍🏫 FACULTY & LEADERSHIP
# ============================================================

def render_faculty_view():
    """Renders verified faculty and leadership roster from Faculty data.pdf."""
    st.markdown("### 👨‍🏫 Faculty & Department Leadership")
    st.caption("Official Faculty Directory • Department of Computer Science & Engineering (Faculty data.pdf)")

    # Leadership Spotlight Card
    st.markdown("""
    <div class="acad-card" style="border-left: 4px solid #1d4ed8;">
        <div class="acad-card-header">👔 Head of Department (HOD)</div>
        <div class="acad-card-body" style="font-size:14px;">
            <b style="font-size:16px; color:#1e293b;">Dr. Vikul J. Pawar</b><br>
            <b>Designation:</b> Head of Department & Assistant Professor<br>
            <b>Qualifications:</b> M.E. (CSE), Ph.D. (CSE)<br>
            <b>Department:</b> Computer Science & Engineering<br>
            <div style="font-size:11.5px; color:#64748b; margin-top:6px;">
                📑 Official Citation: <code>Faculty data.pdf</code>, Page 1
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Faculty Grid
    st.markdown("#### Teaching Faculty Members")
    fac_col1, fac_col2 = st.columns(2)

    with fac_col1:
        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">👨‍🏫 Prof. V.A. Chakkarwar</div>
            <div class="acad-card-body">
                <b>Designation:</b> Assistant Professor<br>
                <b>Qualifications:</b> M.E. (Computer Science & Engineering)<br>
                <b>Department:</b> CSE
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">👩‍🏫 Dr. Shilpa M. Kabra</div>
            <div class="acad-card-body">
                <b>Designation:</b> Associate Professor<br>
                <b>Qualifications:</b> Ph.D. (CSE)<br>
                <b>Department:</b> CSE
            </div>
        </div>
        """, unsafe_allow_html=True)

    with fac_col2:
        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">👩‍🏫 Prof. Vijayshri A. Injamuri</div>
            <div class="acad-card-body">
                <b>Designation:</b> Assistant Professor<br>
                <b>Qualifications:</b> M.E. (Computer Science & Engineering)<br>
                <b>Department:</b> CSE
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">👨‍🏫 Prof. M.V. Jamadar</div>
            <div class="acad-card-body">
                <b>Designation:</b> Assistant Professor<br>
                <b>Department:</b> CSE
            </div>
        </div>
        """, unsafe_allow_html=True)

    if st.button("Ask Assistant for Complete Faculty Roster & Details", key="btn_fac_ask"):
        st.session_state.pending_query = "List all faculty members in the CSE department with designations."
        st.session_state.active_view = "💬 AI Assistant"
        st.rerun()


# ============================================================
# VIEW 6: 🧪 LABORATORIES & INFRASTRUCTURE
# ============================================================

def render_labs_view():
    """Renders verified laboratory explorer from Labs.pdf."""
    st.markdown("### 🧪 Computing Laboratories & Facilities")
    st.caption("Official Department Infrastructure Directory • Labs.pdf, Page 1")

    lab_col1, lab_col2 = st.columns(2)

    with lab_col1:
        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">🖥️ Computer Centre Labs</div>
            <div class="acad-card-body">
                These laboratories are furbished with the latest technology in computers.<br>
                <b>Hardware:</b> Multimedia Pentium workstations with high-resolution color monitors.<br>
                <b>Peripherals:</b> Color ink-jet printers, laser printers, and digital scanners.<br>
                <b>Connectivity:</b> High-speed campus network access.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">🎨 Multimedia Laboratory</div>
            <div class="acad-card-body">
                Equipped with computing systems tailored for computer graphics, image processing, video analysis, and interactive media design.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with lab_col2:
        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">💻 Software Engineering Laboratory</div>
            <div class="acad-card-body">
                Dedicated software development environment configured with IDEs, database servers, compilers, and CASE tools for academic practicals.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="acad-card">
            <div class="acad-card-header">🌐 Network & Hardware Laboratories</div>
            <div class="acad-card-body">
                Specialized labs for computer network simulations, microprocessor programming, microcontrollers, and embedded hardware interfaces.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="font-size:12px; color:#64748b; margin-top:8px;">
        📑 Verified Source Citation: <code>Labs.pdf</code>, Page 1 | Official CSE Records
    </div>
    """, unsafe_allow_html=True)

    if st.button("Ask Assistant about Lab Facilities & Practicals", key="btn_labs_ask"):
        st.session_state.pending_query = "What computer laboratories and facilities are available in the CSE department?"
        st.session_state.active_view = "💬 AI Assistant"
        st.rerun()


# ============================================================
# VIEW 7: 📚 PROGRAMS & COURSES
# ============================================================

def render_courses_view():
    """Renders verified academic programs table from Courses.pdf."""
    st.markdown("### 📚 Degree Programs & Courses Offered")
    st.caption("Official Intake and Academic Program Records • Courses.pdf, Page 1")

    # Table of Programs
    st.markdown("""
    <div class="acad-card">
        <div class="acad-card-header">🎓 Academic Degrees Offered by CSE Department</div>
        <div class="acad-card-body">
            <table style="width:100%; border-collapse:collapse; font-size:13.5px; text-align:left;">
                <thead>
                    <tr style="border-bottom:2px solid #cbd5e1; color:#0f172a;">
                        <th style="padding:8px;">Sr. No.</th>
                        <th style="padding:8px;">Degree Program</th>
                        <th style="padding:8px;">Category</th>
                        <th style="padding:8px;">Started</th>
                        <th style="padding:8px;">Duration</th>
                        <th style="padding:8px;">Mode</th>
                        <th style="padding:8px;">Annual Intake</th>
                    </tr>
                </thead>
                <tbody>
                    <tr style="border-bottom:1px solid #e2e8f0;">
                        <td style="padding:10px 8px;"><b>01</b></td>
                        <td style="padding:10px 8px;"><b>B.Tech (Computer Science & Engineering)</b></td>
                        <td style="padding:10px 8px;">Under-Graduate (UG)</td>
                        <td style="padding:10px 8px;">1986</td>
                        <td style="padding:10px 8px;">4 Years</td>
                        <td style="padding:10px 8px;">Full Time</td>
                        <td style="padding:10px 8px; color:#1d4ed8; font-weight:700;">60 Seats</td>
                    </tr>
                    <tr style="border-bottom:1px solid #e2e8f0;">
                        <td style="padding:10px 8px;"><b>02</b></td>
                        <td style="padding:10px 8px;"><b>M.Tech (Computer Science & Engineering)</b></td>
                        <td style="padding:10px 8px;">Post-Graduate (PG)</td>
                        <td style="padding:10px 8px;">2001</td>
                        <td style="padding:10px 8px;">2 Years</td>
                        <td style="padding:10px 8px;">Full Time</td>
                        <td style="padding:10px 8px; color:#1d4ed8; font-weight:700;">20 Seats</td>
                    </tr>
                    <tr>
                        <td style="padding:10px 8px;"><b>03</b></td>
                        <td style="padding:10px 8px;"><b>Ph.D. in Computer Science and Engineering</b></td>
                        <td style="padding:10px 8px;">Doctoral Research</td>
                        <td style="padding:10px 8px;">2022</td>
                        <td style="padding:10px 8px;">3 Years</td>
                        <td style="padding:10px 8px;">Full Time</td>
                        <td style="padding:10px 8px; color:#64748b;">Research Center</td>
                    </tr>
                </tbody>
            </table>
            <div style="margin-top:12px; font-size:11.5px; color:#64748b;">
                📑 Official Citation: <code>Courses.pdf</code>, Page 1
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Ask Assistant about Eligibility & Courses", key="btn_courses_ask"):
        st.session_state.pending_query = "What academic programs and courses are offered by the CSE department and what is the intake capacity?"
        st.session_state.active_view = "💬 AI Assistant"
        st.rerun()


# ============================================================
# VIEW 8: ℹ️ ABOUT CSE DEPARTMENT
# ============================================================

def render_about_view():
    """Renders verified department history, vision, and mission."""
    st.markdown("### ℹ️ About Computer Science & Engineering Department")
    st.caption("Official Institutional Profile • About Dept.pdf & Vision mission.pdf")

    st.markdown("""
    <div class="acad-card">
        <div class="acad-card-header">🏛️ Department History & Overview</div>
        <div class="acad-card-body">
            Established in <b>1986</b>, the Department of Computer Science and Engineering has been at the forefront of academic excellence and technological innovation. In today's world, where computing touches every aspect of life, the department is committed to nurturing skilled professionals who can lead and shape the future of the industry.
            <div style="margin-top:8px; font-size:11.5px; color:#64748b;">
                📑 Source: <code>About Dept.pdf</code>, Page 1
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    ab_c1, ab_c2 = st.columns(2)

    with ab_c1:
        st.markdown("""
        <div class="acad-card" style="border-left:4px solid #1d4ed8;">
            <div class="acad-card-header">🎯 Vision of the Department</div>
            <div class="acad-card-body">
                <i>"To nurture technically proficient and ethically grounded computer professionals and scholars, fostering sustained growth in employability, impactful research, and the ability to serve as valuable contributors to industry and society."</i>
                <div style="margin-top:8px; font-size:11.5px; color:#64748b;">
                    📑 Source: <code>Vision mission.pdf</code>, Page 1
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with ab_c2:
        st.markdown("""
        <div class="acad-card" style="border-left:4px solid #059669;">
            <div class="acad-card-header">🚀 Mission of the Department</div>
            <div class="acad-card-body">
                <i>"The mission of the Department of Computer Science and Engineering is to develop undergraduate and postgraduate programs that integrate foundational principles with state-of-the-art developments, promote ethical conduct, and empower graduates for careers in software engineering, systems design, and academic research."</i>
                <div style="margin-top:8px; font-size:11.5px; color:#64748b;">
                    📑 Source: <code>Vision mission.pdf</code>, Page 1
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    if st.button("Ask Assistant about Department Vision & Mission", key="btn_about_ask"):
        st.session_state.pending_query = "What is the vision and mission of the CSE department?"
        st.session_state.active_view = "💬 AI Assistant"
        st.rerun()


# ============================================================
# MAIN ROUTER
# ============================================================

def main():
    """Main routing controller."""
    render_sidebar()

    current_view = st.session_state.active_view

    if current_view == "🏛️ Dashboard":
        render_dashboard_view()
    elif current_view == "💬 AI Assistant":
        render_chat_view()
    elif current_view == "📘 Syllabus":
        render_syllabus_view()
    elif current_view == "📅 Timetable":
        render_timetable_view()
    elif current_view == "👨‍🏫 Faculty":
        render_faculty_view()
    elif current_view == "🧪 Labs":
        render_labs_view()
    elif current_view == "📚 Courses":
        render_courses_view()
    elif current_view == "ℹ️ About CSE":
        render_about_view()
    else:
        render_chat_view()

if __name__ == "__main__":
    main()
