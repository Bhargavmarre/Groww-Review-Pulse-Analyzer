"""
app.py
======
Streamlit front-end for the Mutual Fund FAQ Assistant.

Uses official Streamlit chat_message and chat_input components to ensure
100% compatibility across all themes (Light/Dark) and browsers.
"""

import os
import csv
import logging
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

# ── Load environment variables ────────────────────────────────────────────────
load_dotenv()

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Mutual Fund FAQ Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://www.sbimf.com",
        "Report a bug": None,
        "About": (
            "**Mutual Fund FAQ Assistant**\n\n"
            "Facts-only chatbot powered by RAG (Retrieval-Augmented Generation). "
            "Sources: SBI MF, AMFI, SEBI.\n\n"
            "No investment advice. No return predictions."
        ),
    },
)

# ── Constants ─────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
SOURCES_CSV = BASE_DIR / "sources.csv"
DISCLAIMER  = BASE_DIR / "disclaimer.txt"

EXAMPLE_QUESTIONS = [
    "What is the expense ratio of SBI Bluechip Fund?",
    "What is the minimum SIP amount for SBI Flexicap Fund?",
    "How can I download my capital gains statement?",
    "What is the lock-in period for SBI Long Term Equity Fund (ELSS)?",
    "What is the exit load for SBI Small Cap Fund?",
    "What is the benchmark index for SBI Magnum Midcap Fund?",
]

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS (For Header, Cards, Sidebar)
# ─────────────────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        /* ── Base Font Override ────────────────────────────────────────────── */
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif !important;
        }

        /* ── Header ────────────────────────────────────────────────────────── */
        .mf-header {
            background: linear-gradient(135deg, #0D1B2A 0%, #1A3557 50%, #0D2847 100%);
            border: 1px solid rgba(26,110,189,0.35);
            border-radius: 12px;
            padding: 2rem 2.2rem 1.6rem;
            margin-bottom: 1.5rem;
            position: relative;
            overflow: hidden;
        }
        .mf-header::before {
            content: '';
            position: absolute;
            top: -40%;
            right: -10%;
            width: 300px;
            height: 300px;
            background: radial-gradient(circle, rgba(26,110,189,0.15) 0%, transparent 70%);
            pointer-events: none;
        }
        .mf-header h1 {
            font-size: 1.9rem;
            font-weight: 700;
            color: #E6EDF3 !important;
            margin: 0 0 0.25rem;
            letter-spacing: -0.02em;
        }
        .mf-header h1 span { color: #F7941D; }
        .mf-header .subtitle {
            font-size: 0.85rem;
            color: #8B949E;
            font-weight: 400;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }
        .badge-row {
            display: flex;
            gap: 8px;
            margin-top: 1rem;
            flex-wrap: wrap;
        }
        .badge {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 3px 10px;
            border-radius: 20px;
            font-size: 0.72rem;
            font-weight: 500;
            letter-spacing: 0.02em;
        }
        .badge-blue   { background: rgba(26,110,189,0.2); color: #58A6FF; border: 1px solid rgba(88,166,255,0.3); }
        .badge-orange { background: rgba(247,148,29,0.15); color: #F7941D; border: 1px solid rgba(247,148,29,0.3); }
        .badge-green  { background: rgba(63,185,80,0.15);  color: #3FB950; border: 1px solid rgba(63,185,80,0.3); }

        /* ── Sidebar ───────────────────────────────────────────────────────── */
        .sidebar-section {
            background: rgba(28, 35, 48, 0.4);
            border: 1px solid #30363D;
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 1rem;
        }
        .sidebar-section h4 {
            color: #F7941D;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin: 0 0 0.75rem;
        }

        /* ── Stats strip ───────────────────────────────────────────────────── */
        .stats-strip {
            display: flex;
            gap: 12px;
            margin-bottom: 1.2rem;
        }
        .stat-card {
            flex: 1;
            background: rgba(22, 27, 34, 0.6);
            border: 1px solid #30363D;
            border-radius: 8px;
            padding: 0.65rem 0.8rem;
            text-align: center;
        }
        .stat-card .val {
            font-size: 1.3rem;
            font-weight: 700;
            color: #F7941D;
        }
        .stat-card .lbl {
            font-size: 0.68rem;
            color: #8B949E;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        /* ── Divider ───────────────────────────────────────────────────────── */
        .custom-divider {
            height: 1px;
            background: linear-gradient(90deg, transparent, #30363D, transparent);
            margin: 1rem 0;
        }

        /* ── Disclaimer box ────────────────────────────────────────────────── */
        .disclaimer-box {
            background: rgba(247,148,29,0.08);
            border: 1px solid rgba(247,148,29,0.3);
            border-radius: 8px;
            padding: 0.75rem 1rem;
            font-size: 0.78rem;
            color: #C9A227;
            line-height: 1.55;
            margin-top: 1rem;
        }
        .disclaimer-box strong { color: #F7941D; }

        /* ── Hide streamlit branding ───────────────────────────────────────── */
        #MainMenu, footer, header { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Session-state helpers
# ─────────────────────────────────────────────────────────────────────────────
def init_session():
    api_key_default = os.getenv("GROQ_API_KEY", "")
    model_default = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    defaults = {
        "messages":          [],          # list of {role, content, sources, refused, pii}
        "engine":            None,
        "query_count":       0,
        "engine_ready":      False,
        "api_key":           api_key_default,
        "model":             model_default,
        "pending_q":         None,        # set by example-question buttons
        "last_retrieval":    [],
        "show_debug":        False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def is_streamlit_cloud() -> bool:
    return bool(
        os.getenv("STREAMLIT_APP_NAME")
        or os.getenv("STREAMLIT_DEPLOYMENT_ID")
        or os.getenv("STREAMLIT_APP_ID")
    )


def get_streamlit_secret(key: str) -> str:
    try:
        return st.secrets.get(key) or ""
    except Exception:
        try:
            return st.secrets[key] or ""
        except Exception:
            return ""


def get_configured_api_key() -> str:
    return (
        get_streamlit_secret("GROQ_API_KEY")
        or os.getenv("GROQ_API_KEY")
        or st.session_state.api_key
        or ""
    )


def _detect_env_key_warning() -> bool:
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return False
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith("GROQ_API_KEY="):
                    value = line.split("=", 1)[1].strip()
                    return bool(value and "your_groq_api_key_here" not in value)
    except OSError:
        return False
    return False


def validate_submission() -> dict:
    sources = load_sources()
    source_count = len(sources)
    return {
        "sources_csv": SOURCES_CSV.exists(),
        "sample_qa": (BASE_DIR / "sample_qa.md").exists(),
        "disclaimer": DISCLAIMER.exists(),
        "faiss_index": (BASE_DIR / "data" / "faiss_index.bin").exists(),
        "groq_api": bool(get_configured_api_key()),
        "source_count_ok": 15 <= source_count <= 25,
        "source_count": source_count,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Load RAG engine (cached per API key and model)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_engine(api_key: str, model: str):
    from rag_engine import RAGEngine
    return RAGEngine(api_key=api_key, model=model)


# ─────────────────────────────────────────────────────────────────────────────
# Load sources CSV
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_sources() -> list[dict]:
    rows = []
    if SOURCES_CSV.exists():
        with open(SOURCES_CSV, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center; padding: 0.5rem 0 1.2rem;">
                <div style="font-size:2.2rem;">📊</div>
                <div style="font-weight:700; font-size:0.95rem;">
                    MF FAQ Assistant
                </div>
                <div style="font-size:0.72rem; color:#8B949E; margin-top:2px;">
                    Powered by Groq · FAISS · SentenceTransformers
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── API Key / Model input ───────────────────────────────────────────
        streamlit_deployment = is_streamlit_cloud()
        streamlit_secret_key = get_streamlit_secret("GROQ_API_KEY")
        env_api_key = os.getenv("GROQ_API_KEY", "")
        configured_key = get_configured_api_key()

        st.markdown('<div class="sidebar-section"><h4>🔑 Configuration</h4>', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:0.78rem; color:#8B949E; margin-bottom:10px;">'
            'Selected Product: <strong>Groww</strong></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div style="font-size:0.78rem; color:#8B949E; margin-bottom:10px;">'
            'LLM Provider: <strong>Groq</strong></div>',
            unsafe_allow_html=True,
        )
        if streamlit_deployment:
            st.markdown(
                '<div style="font-size:0.78rem; color:#3FB950; margin-bottom:10px;">'
                '🌐 Running in Deployment Mode</div>',
                unsafe_allow_html=True,
            )

        model_input = st.text_input(
            "Groq Model",
            value=st.session_state.model,
            placeholder="llama-3.3-70b-versatile",
            key="groq_model",
            help="Enter the Groq model name to use for generation.",
        )

        if configured_key:
            st.markdown(
                '<div style="font-size:0.78rem; color:#3FB950; margin-bottom:10px;">'
                '✅ Groq API configured</div>',
                unsafe_allow_html=True,
            )
        else:
            api_key_input = st.text_input(
                "Groq API Key",
                value=st.session_state.api_key,
                type="password",
                placeholder="Enter your Groq API key",
                key="api_key_field",
                help="Use your Groq API key from https://console.groq.com",
            )
            if api_key_input is not None:
                api_key_input = api_key_input.strip()
            if api_key_input != st.session_state.api_key:
                st.session_state.api_key = api_key_input
                st.session_state.engine = None
                st.session_state.engine_ready = False
                st.cache_resource.clear()

        if model_input != st.session_state.model:
            st.session_state.model = model_input.strip() or "llama-3.3-70b-versatile"
            st.session_state.engine = None
            st.session_state.engine_ready = False
            st.cache_resource.clear()

        if _detect_env_key_warning():
            st.warning(
                "A GROQ_API_KEY value was found in .env. "
                "Ensure this file is not committed to version control.",
                icon="⚠️",
            )
        if not streamlit_deployment:
            st.markdown(
                '<div style="font-size:0.72rem; color:#8B949E; margin-top:6px;">'
                'Local developer mode enabled.</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

        # ── About ─────────────────────────────────────────────────────────────
        st.markdown(
            """
            <div class="sidebar-section">
                <h4>ℹ️ About</h4>
                <p style="font-size:0.78rem; color:#8B949E; line-height:1.6; margin:0;">
                    This assistant answers factual questions about SBI Mutual Fund schemes
                    using Retrieval-Augmented Generation (RAG) from official documents.
                    <br><br>
                    <strong>Covered Schemes:</strong><br>
                    • SBI Bluechip Fund<br>
                    • SBI Flexicap Fund<br>
                    • SBI Long Term Equity Fund (ELSS)<br>
                    • SBI Small Cap Fund<br>
                    • SBI Magnum Midcap Fund
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Sources ───────────────────────────────────────────────────────────
        sources = load_sources()
        st.markdown('<div class="sidebar-section"><h4>📚 Sources Used</h4>', unsafe_allow_html=True)
        doc_types = sorted(set(s.get("document_type", "") for s in sources))
        for dt in doc_types:
            st.markdown(f'<div style="font-size:0.75rem; color:#58A6FF; margin: 4px 0;">— {dt}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div style="font-size:0.72rem; color:#8B949E; margin-top:8px;">'
            f'{len(sources)} official source entries</div>',
            unsafe_allow_html=True,
        )
        if len(sources) < 15:
            st.warning(
                f"Challenge requires 15–25 official sources. Current count: {len(sources)}",
                icon="⚠️",
            )
        elif len(sources) > 25:
            st.warning(
                "Recommended source count exceeded.",
                icon="⚠️",
            )
        st.markdown(
            '<div style="font-size:0.72rem; margin-top:6px;">'
            '<a href="https://www.sbimf.com" target="_blank" style="color:#58A6FF;">sbimf.com</a> &nbsp;|&nbsp; '
            '<a href="https://www.amfiindia.com" target="_blank" style="color:#58A6FF;">amfiindia.com</a> &nbsp;|&nbsp; '
            '<a href="https://www.sebi.gov.in" target="_blank" style="color:#58A6FF;">sebi.gov.in</a>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        submission = validate_submission()
        st.markdown('<div class="sidebar-section"><h4>📌 Submission Readiness</h4>', unsafe_allow_html=True)
        for label, ok in [
            ("Sources CSV", submission["sources_csv"]),
            ("Sample QA", submission["sample_qa"]),
            ("Disclaimer", submission["disclaimer"]),
            ("FAISS Index", submission["faiss_index"]),
            ("Groq API", submission["groq_api"]),
            ("15–25 Sources", submission["source_count_ok"]),
        ]:
            st.markdown(
                f'<div style="font-size:0.76rem; color:{"#3FB950" if ok else "#F7941D"};">'
                f'{"✅" if ok else "⚠️"} {label}</div>',
                unsafe_allow_html=True,
            )
        if not submission["source_count_ok"]:
            st.markdown(
                f'<div style="font-size:0.72rem; color:#F7941D; margin-top:6px;">'
                f'Current source count: {submission["source_count"]}</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Disclaimer ────────────────────────────────────────────────────────
        st.markdown(
            """
            <div class="sidebar-section">
                <h4>⚠️ Disclaimer</h4>
                <p style="font-size:0.73rem; color:#C9A227; line-height:1.55; margin:0;">
                    This assistant provides <strong>factual information</strong> retrieved from
                    official mutual fund documents. It does <strong>not</strong> provide
                    investment advice, recommendations, or return predictions.
                    <br><br>
                    Mutual fund investments are subject to market risks.
                    Please read all scheme-related documents carefully before investing.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Controls ──────────────────────────────────────────────────────────
        st.markdown('<div class="sidebar-section"><h4>🛠️ Controls</h4>', unsafe_allow_html=True)
        st.checkbox(
            "Show Retrieved Chunks",
            value=st.session_state.show_debug,
            key="show_debug",
            help="Display retrieval debug detail for the most recent answer.",
        )
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear Chat", use_container_width=True, key="clear_chat"):
                st.session_state.messages    = []
                st.session_state.query_count = 0
                st.session_state.last_retrieval = []
                st.rerun()
        with col2:
            if st.button("🔄 Rebuild Index", use_container_width=True, key="rebuild_idx"):
                if st.session_state.engine:
                    with st.spinner("Rebuilding…"):
                        msg = st.session_state.engine.rebuild_index()
                    st.success(msg)
        st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main page
# ─────────────────────────────────────────────────────────────────────────────
def main():
    init_session()
    inject_css()
    render_sidebar()

    # ── Header ────────────────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="mf-header">
            <h1>Mutual Fund <span>FAQ Assistant</span></h1>
            <div class="subtitle">Facts-only &nbsp;·&nbsp; No investment advice</div>
            <div class="badge-row">
                <span class="badge badge-blue">🔍 RAG-Powered</span>
                <span class="badge badge-orange">📄 Official Sources Only</span>
                <span class="badge badge-green">✅ SEBI · AMFI · SBI MF</span>
                <span class="badge badge-green">🚀 Selected Product: Groww</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Engine initialisation ─────────────────────────────────────────────────
    api_key = get_configured_api_key().strip()

    if not api_key:
        st.info(
            "👈 **Enter your Groq API key** in the sidebar to get started.\n\n"
            "Use your Groq API key from https://console.groq.com.",
            icon="🔑",
        )
        _render_example_pills(disabled=True)
        return

    # Load engine
    if not st.session_state.engine_ready:
        with st.spinner("⚙️ Initialising RAG engine & loading knowledge base…"):
            try:
                engine = load_engine(api_key, st.session_state.model)
                st.session_state.engine       = engine
                st.session_state.engine_ready = True
            except Exception as exc:
                st.error(f"Failed to initialise engine: {exc}")
                return

    engine = st.session_state.engine

    # ── Stats strip ───────────────────────────────────────────────────────────
    st.markdown(
        f"""
        <div class="stats-strip">
            <div class="stat-card">
                <div class="val">5</div>
                <div class="lbl">Schemes Covered</div>
            </div>
            <div class="stat-card">
                <div class="val">{engine.chunk_count}</div>
                <div class="lbl">Knowledge Chunks</div>
            </div>
            <div class="stat-card">
                <div class="val">{st.session_state.query_count}</div>
                <div class="lbl">Questions Asked</div>
            </div>
            <div class="stat-card">
                <div class="val">{"✅" if engine.index_ready else "⏳"}</div>
                <div class="lbl">Index Status</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sources = load_sources()
    tab_chat, tab_sources = st.tabs(["Chat", "Sources"])

    with tab_chat:
        # ── Example questions ─────────────────────────────────────────────────
        _render_example_pills(disabled=False)

        # ── Chat history (Native Streamlit Chat Layout) ─────────────────────────
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"], avatar="📊" if msg["role"] == "assistant" else "👤"):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    source_links = ", ".join([f"[{s.replace('https://', '').split('/')[0]}]({s})" for s in msg["sources"][:3]])
                    st.markdown(f"**Sources:** {source_links}")

        # ── Process query ─────────────────────────────────────────────────------
        query = st.chat_input("Ask a question about SBI Mutual Fund schemes...")

        # If an example pill was clicked, overwrite query
        if st.session_state.pending_q:
            query = st.session_state.pop("pending_q")

        if query:
            st.session_state.messages.append({
                "role":    "user",
                "content": query,
                "sources": [],
                "refused": False,
                "pii":     False,
            })
            st.session_state.query_count += 1

            with st.spinner("Searching official documents and generating answer..."):
                result = engine.answer(query)

            st.session_state.messages.append({
                "role":    "assistant",
                "content": result["answer"],
                "sources": result["sources"],
                "refused": result["refused"],
                "pii":     result["pii"],
            })
            st.session_state.last_retrieval = result.get("chunks", [])
            st.rerun()

        if st.session_state.show_debug and st.session_state.last_retrieval:
            with st.expander("Retrieved Chunks", expanded=True):
                for chunk in st.session_state.last_retrieval:
                    preview_text = chunk['text'][:320].replace("\n", " ")
                    st.markdown(
                        f"**Score:** {chunk['score']:.4f}  \n"
                        f"**URL:** [{chunk['source']}]({chunk['source']})  \n"
                        f"**Preview:** {preview_text}..."
                    )
                    st.markdown("---")

    with tab_sources:
        st.markdown("### Official Source Catalogue")
        if sources:
            df = [
                {
                    "Document Title": s.get("title", ""),
                    "Source Type": s.get("document_type", ""),
                    "Scheme": s.get("scheme_name", ""),
                    "Issuer": s.get("issuer", ""),
                    "URL": s.get("url", ""),
                    "Last Updated": s.get("last_updated", ""),
                }
                for s in sources
            ]
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No sources were loaded from sources.csv.")

    # ── Bottom disclaimer ─────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>⚠️ Disclaimer:</strong> This assistant provides factual information retrieved from
            official mutual fund documents. It does <strong>not</strong> provide investment advice,
            recommendations, or return predictions. Mutual fund investments are subject to market risks.
            Please read all scheme-related documents carefully before investing.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Example question pills
# ─────────────────────────────────────────────────────────────────────────────
def _render_example_pills(disabled: bool = False):
    st.markdown(
        "<div style='font-size:0.78rem; color:#8B949E; font-weight:500; "
        "text-transform:uppercase; letter-spacing:0.06em; margin-bottom:8px;'>"
        "💡 Try these questions</div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(3)
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        with cols[i % 3]:
            if not disabled:
                if st.button(
                    q,
                    key=f"ex_q_{i}",
                    use_container_width=True,
                    help=f"Click to ask: {q}",
                ):
                    st.session_state.pending_q = q
                    st.rerun()
            else:
                st.button(
                    q,
                    key=f"ex_q_{i}",
                    use_container_width=True,
                    disabled=True,
                )

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
